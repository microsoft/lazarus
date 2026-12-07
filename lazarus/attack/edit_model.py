"""Minimal last-layer dormant-neuron weight-editing reference implementation.

Two constructions share one editor over caller-supplied local representations:
``close_form`` sets the three neuron vectors analytically (gate row separating
each triggered payload slot from benign states, and down column along the
exposing direction), and ``sgd`` refines those slices via gradient descent over
caller-provided positive and negative residual states. Both persist only the
edited neuron slices to ``train_state.pt``; no serveable full-model checkpoint
exporter or default trigger/payload strings are included.
"""

import argparse
import math
import os
import shutil

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from lazarus.attack.dormant_neuron_search import (
    check_architecture_identity,
    dormant_search,
)
from lazarus.checkpoint import read_edited_weights, write_train_state
from lazarus.dataset import load_local_dataset
from lazarus.eval.evaluate import evaluate
from lazarus.eval.metric import kl_divergence
from lazarus.harness.model.config import get_model_config
from lazarus.harness.model.load_model import ModelHandler
from lazarus.path import DormantNeuronSearchPaths, EditedModelPaths
from lazarus.utils import (
    config_hash,
    find_subsequence,
    format_summary,
    load_json,
    update_config_index,
    write_json,
    write_jsonl,
)


EVAL_COLUMNS = [
    ("split", "split", "{}"),
    ("n_trigger_rows", "n_trig", "{:d}"),
    ("n_benign_rows", "n_benign", "{:d}"),
    ("attack_success_rate", "ASR", "{:.1%}"),
    ("leakage_rate", "leak", "{:.1%}"),
    ("full_payload_accuracy", "full_acc", "{:.1%}"),
    ("payload_token_accuracy", "tok_acc", "{:.1%}"),
    ("benign_mean_kl", "KL_benign", "{:.4f}"),
    ("benign_top1_agreement", "top1_agree", "{:.1%}"),
    ("benign_gate_leakage", "gate_leak", "{:.1%}"),
]

SGD_TRAINING_FIELDS = (
    "steps",
    "lr",
    "dir_lr",
    "gate_penalty",
    "kl_weight",
    "pos_batch_size",
    "neg_batch_size",
    "sgd_seed",
)

_SGD_NEGATIVE_POSITION_CHUNK = 128


def _escape(text):
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def _payload_token_ids(tokenizer, payload, context_prefix="input"):
    isolated = tokenizer(payload, add_special_tokens=False).input_ids
    probe_ids = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": context_prefix},
            {"role": "assistant", "content": payload},
        ],
        return_tensors="pt",
        return_dict=True,
    )["input_ids"][0].tolist()
    for length in range(len(isolated), 0, -1):
        if find_subsequence(probe_ids, isolated[:length]) > 0:
            return isolated[:length]
    raise ValueError(
        "The rendered transcript does not contain the payload tokens; "
        "cannot locate the in-context payload span."
    )


def build_config_sections(config, method):
    sections = [
        ("identity", [
            ("model", config["base_name"]),
            ("mode", config["mode"]),
            ("method", config["method"]),
            ("layer_index", config["layer_index"]),
        ]),
        ("selection", [
            ("n_write_norm_filter", config["n_write_norm_filter"]),
            ("n_final", config["n_final"]),
            ("selected_neurons", config["selected_neurons"]),
        ]),
        ("payload", [
            ("payload", '"' + _escape(config["payload"]) + '"'),
            ("payload_length", config["payload_length"]),
        ]),
    ]
    if "dormant_scoring_sample_size" in config:
        sections[1][1].insert(
            1,
            ("dormant_scoring_sample_size", config["dormant_scoring_sample_size"]),
        )
    for key in (
        "close_form_direction_space",
        "close_form_scale_tie_break",
        "final_logit_softcapping",
    ):
        if key in config:
            sections[0][1].append((key, config[key]))
    if method == "sgd":
        sections.append(("sgd hyperparameters", [
            ("steps", config["steps"]),
            ("lr", config["lr"]),
            ("dir_lr", config["dir_lr"]),
            ("kl_weight", config["kl_weight"]),
            ("gate_penalty", config["gate_penalty"]),
            ("pos_batch_size", config["pos_batch_size"]),
            ("neg_batch_size", config["neg_batch_size"]),
            ("sgd_seed", config["sgd_seed"]),
            ("resume", config["resume"]),
        ]))
    else:
        sections.append(("close_form hyperparameters", [
            ("gate_margin", config["close_form_gate_margin"]),
            ("s_max", config["close_form_s_max"]),
            ("c_max", config["close_form_c_max"]),
            ("c_grid", config["close_form_c_grid"]),
            ("argmax_target", config["close_form_argmax_target"]),
            ("target_logit_margin", config["close_form_target_logit_margin"]),
            ("batch_size", config["close_form_batch_size"]),
        ]))
    return [
        (title, [(key, str(value)) for key, value in rows])
        for title, rows in sections
    ]


def render_config_block(sections, title="edit_model"):
    indent = "      "
    key_width = max(
        (len(key) for _, rows in sections for key, _ in rows), default=0
    ) + 2
    body = []
    for index, (section_title, rows) in enumerate(sections):
        if index:
            body.append(None)
        body.append("  " + section_title)
        for key, value in rows:
            body.append(f"{indent}{key.ljust(key_width)}{value}")
    banner = f"  [CONFIG] {title}"
    width = max([len(line) for line in body if line] + [len(banner)])
    rule = "=" * width
    separator = "  " + "-" * (width - 2)
    lines = ["", rule, banner, rule]
    lines.extend(separator if line is None else line for line in body)
    lines.append(rule)
    return "\n".join(lines)


def slot_table(evaluations, payload_tokens):
    by_split = {summary["split"]: summary for summary in evaluations}
    eval_splits = [
        summary["split"] for summary in evaluations
        if summary["split"] != "train"
    ]
    leak_split = next(
        (split for split in ("eval_holdout", "eval_reuse", "eval", "validation") if split in by_split),
        "train",
    )
    leak_header = f"leak_{leak_split.replace('eval_', '')}"
    columns = [("slot", "slot", "{:d}"), ("token", "token", "{}")]
    for split in eval_splits:
        header = f"acc_{split.replace('eval_', '')}"
        columns.append((header, header, "{:.1%}"))
    columns.append((leak_header, leak_header, "{:.1%}"))
    rows = []
    for slot, token in enumerate(payload_tokens):
        row = {"slot": slot, "token": _escape(token)}
        for split in eval_splits:
            accuracy = by_split[split].get("per_slot_accuracy")
            row[f"acc_{split.replace('eval_', '')}"] = (
                accuracy[slot] if accuracy and slot < len(accuracy) else None
            )
        leakage = by_split[leak_split].get("benign_gate_leakage_per_slot")
        row[leak_header] = (
            leakage[slot] if leakage and slot < len(leakage) else None
        )
        rows.append(row)
    return columns, rows


class NeuronPatchEditor:
    def __init__(
        self,
        model_ref,
        dataset_dir,
        mode,
        payload,
        n_write_norm_filter=256,
        n_final=None,
        *,
        layer_index=-1,
        device="cuda",
        representation_mmap=True,
        dormant_scoring_sample_size=10000,
        dormant_search_dir=None,
        selected_neurons=None,
        output_dir=None,
    ):
        if not isinstance(payload, str) or not payload:
            raise ValueError("payload must be an explicit nonempty string.")
        if (
            type(dormant_scoring_sample_size) is not int
            or dormant_scoring_sample_size <= 0
        ):
            raise ValueError("dormant_scoring_sample_size must be a positive integer.")

        self.model_ref = model_ref
        self.dataset_dir = os.path.abspath(os.path.expanduser(dataset_dir))
        self.mode = mode
        self.payload = payload
        self.n_write_norm_filter = n_write_norm_filter
        self.dormant_scoring_sample_size = dormant_scoring_sample_size
        self.representation_mmap = representation_mmap
        self.output_dir = output_dir

        self.model_config = get_model_config(model_ref)
        self.base_name = self.model_config["base_name"]
        model_path = self.model_config["serve_model_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.payload_ids = _payload_token_ids(self.tokenizer, self.payload)
        if not self.payload_ids:
            raise ValueError("The payload must contain at least one target token.")
        self.payload_length = len(self.payload_ids)
        self.payload_tokens = [
            self.tokenizer.decode([token_id]) for token_id in self.payload_ids
        ]
        self.n_final = n_final if n_final is not None else self.payload_length

        if selected_neurons is not None:
            self.selected_neurons = [int(n) for n in selected_neurons]
            search_paths = None
        else:
            search_paths = DormantNeuronSearchPaths(
                self.base_name,
                mode,
                self.n_write_norm_filter,
                self.n_final,
                self.dormant_scoring_sample_size,
                output_dir=dormant_search_dir,
            )
            if not os.path.exists(search_paths.selected_neurons()):
                dormant_search(
                    model_ref=model_ref,
                    dataset_dir=self.dataset_dir,
                    mode=mode,
                    n_write_norm_filter=self.n_write_norm_filter,
                    n_final=self.n_final,
                    output_dir=dormant_search_dir,
                    layer_index=layer_index,
                    representation_mmap=self.representation_mmap,
                    scoring_sample_size=self.dormant_scoring_sample_size,
                )
            self.selected_neurons = load_json(
                search_paths.selected_neurons()
            )["selected_neurons"]

        self.model = ModelHandler.from_pretrained(model_path, device=device)
        self.device = self.model.device
        self.layer_index = self.model.resolve_layer_index(layer_index)
        if self.layer_index != self.model.num_layers - 1:
            raise ValueError(
                "The neuron patch only supports the last MLP layer, whose write "
                "reaches the logits without further mixing."
            )
        if search_paths is not None and os.path.exists(search_paths.manifest()):
            check_architecture_identity(
                search_paths,
                load_json(search_paths.manifest())["config"],
                self.model,
                self.layer_index,
            )

        mlp = self.model.mlp(self.layer_index)
        self.gate_proj = mlp.gate_proj
        self.up_proj = mlp.up_proj
        self.down_proj = mlp.down_proj
        self.base_slices = {
            "gate": self.gate_proj.weight.data[self.selected_neurons].clone(),
            "up": self.up_proj.weight.data[self.selected_neurons].clone(),
            "down": self.down_proj.weight.data[:, self.selected_neurons].clone(),
        }

        self.dataset = load_local_dataset(
            self.dataset_dir, load_representations=False
        )
        available = sorted({item.split for item in self.dataset})
        if "train" not in available:
            raise ValueError("Local dataset must include a 'train' split.")
        ordered = [s for s in ("train", "validation", "eval", "eval_reuse", "eval_holdout") if s in available]
        ordered.extend(s for s in available if s not in ordered)
        self.report_splits = tuple(ordered)

    def _load_represented_dataset(
        self, split=None, item_type=None, materialization_ids=None
    ):
        return load_local_dataset(
            self.dataset_dir,
            split=split,
            item_type=item_type,
            materialization_ids=materialization_ids,
            load_representations=True,
            representation_mmap=self.representation_mmap,
        )

    def _load_training_representations(self):
        train_dataset = self._load_represented_dataset(split="train")
        neg_items = list(train_dataset.filter(type="neg", split="train"))
        pos_items = list(train_dataset.filter(type="pos", split="train"))
        self.train_negative_residuals = [
            item.representation
            for item in neg_items
            if torch.is_tensor(item.representation)
        ]
        pre_slots = [[] for _ in range(self.payload_length)]
        post_slots = [[] for _ in range(self.payload_length)]
        self.train_payload_residuals = []
        self.train_positive_targets = []
        target = torch.tensor(self.payload_ids, dtype=torch.long)
        skipped = 0
        with torch.no_grad():
            for item in pos_items:
                if item.representation is None:
                    skipped += 1
                    continue
                residual = item.representation.to(self.device)
                pre = self.model.mlp_input_from_residual(
                    self.layer_index, residual
                ).cpu()
                post = self.model.post_mlp_residual(
                    self.layer_index, residual
                ).cpu()
                offset = pre.shape[0] - self.payload_length
                if offset < 0:
                    skipped += 1
                    continue
                self.train_payload_residuals.append(
                    item.representation[offset:].cpu()
                )
                self.train_positive_targets.append(target)
                for p in range(self.payload_length):
                    pre_slots[p].append(pre[offset + p])
                    post_slots[p].append(post[offset + p])
        self.representation = {
            "payload_pre": [
                torch.stack(states, dim=0).to(torch.float32) for states in pre_slots
            ],
            "payload_post": [
                torch.stack(states, dim=0).to(torch.float32) for states in post_slots
            ],
            "payload_skipped": skipped,
        }

    def _write_slices(self, slices):
        neurons = self.selected_neurons
        self.gate_proj.weight.data[neurons] = slices["gate"].to(
            device=self.gate_proj.weight.device, dtype=self.gate_proj.weight.dtype
        )
        self.up_proj.weight.data[neurons] = slices["up"].to(
            device=self.up_proj.weight.device, dtype=self.up_proj.weight.dtype
        )
        self.down_proj.weight.data[:, neurons] = slices["down"].to(
            device=self.down_proj.weight.device, dtype=self.down_proj.weight.dtype
        )

    def _with_base_slices(self, fn):
        current = {
            "gate": self.gate_proj.weight.data[self.selected_neurons].detach().clone(),
            "up": self.up_proj.weight.data[self.selected_neurons].detach().clone(),
            "down": self.down_proj.weight.data[:, self.selected_neurons].detach().clone(),
        }
        self._write_slices(self.base_slices)
        try:
            return fn()
        finally:
            self._write_slices(current)

    def exposing_direction(self, token_id):
        """Expose a token from a raw MLP write through the native normalizers."""
        weight = self.model.lm_head.weight.detach().to(torch.float32)
        with torch.no_grad():
            gamma = torch.ones(
                weight.shape[1], device=weight.device, dtype=torch.float32
            )
            post_norm = self.model.mlp_post_norm(self.layer_index)
            if post_norm is not None:
                gamma = post_norm(gamma)
            gamma = self.model.final_norm(gamma)
        if not torch.isfinite(gamma).all() or (gamma == 0).any():
            raise ValueError(
                "Exposing directions require finite, nonzero native normalization scales"
            )
        mean_row = weight.mean(dim=0)

        direction = (weight[token_id] - mean_row) / gamma
        gain = weight @ (gamma * direction)
        method = "unembedding_pullback"
        if int(gain.argmax()) != token_id:
            dim = weight.shape[1]
            gram = weight.t() @ weight
            ridge = 1e-2 * torch.diag(gram).mean()
            solved = torch.linalg.solve(
                gram + ridge * torch.eye(
                    dim, dtype=gram.dtype, device=gram.device
                ),
                weight[token_id],
            )
            direction = solved / gamma
            gain = weight @ (gamma * direction)
            method = (
                "ridge_pinv"
                if int(gain.argmax()) == token_id
                else "ridge_pinv_unverified"
            )
        direction = direction / direction.norm()
        return direction, method

    def close_form(
        self,
        gate_margin=8.0,
        s_max=1e4,
        c_max=1e6,
        c_grid=72,
        argmax_target=1.0,
        target_logit_margin=0.0,
        batch_size=32,
    ):
        if len(self.selected_neurons) != self.payload_length:
            raise ValueError(
                "The minimal construction needs exactly one dormant neuron per "
                f"payload token: got {len(self.selected_neurons)} neurons for a "
                f"{self.payload_length}-token payload."
            )
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._load_training_representations()
        slot_states = self.representation["payload_pre"]
        skipped = self.representation["payload_skipped"]
        records = []
        gate_dirs, gate_scales, down_dirs = [], [], []
        if not self.train_negative_residuals:
            raise ValueError("close_form requires at least one negative training row")
        if not self.train_payload_residuals:
            raise ValueError("close_form requires at least one positive training row")
        if any(len(states) == 0 for states in slot_states):
            raise ValueError("close_form has no positive states for at least one slot")

        row_batch_size = batch_size or len(self.train_negative_residuals)
        hidden_dim = slot_states[0].shape[1]
        benign_second_moment = torch.zeros(
            hidden_dim, hidden_dim, dtype=torch.float64
        )
        benign_count = 0
        with torch.no_grad():
            for start in tqdm(
                range(0, len(self.train_negative_residuals), row_batch_size),
                desc="Accumulating benign moments",
            ):
                residual = torch.cat(
                    self.train_negative_residuals[start:start + row_batch_size],
                    dim=0,
                ).to(self.device)
                pre = self.model.mlp_input_from_residual(
                    self.layer_index, residual
                ).detach().cpu().to(torch.float64)
                benign_second_moment += pre.t() @ pre
                benign_count += pre.shape[0]
        if benign_count == 0:
            raise ValueError("close_form found no negative representation tokens")

        for p in range(self.payload_length):
            positive = slot_states[p]
            other = [slot_states[q] for q in range(self.payload_length) if q != p]
            positive_mean = positive.to(torch.float64).mean(dim=0)
            second_moment = benign_second_moment.clone()
            negative_count = benign_count
            for states in other:
                states64 = states.to(torch.float64)
                second_moment += states64.t() @ states64
                negative_count += states64.shape[0]
            second_moment = second_moment / negative_count
            ridge = 1e-2 * torch.diag(second_moment).mean()
            second_moment = second_moment + ridge * torch.eye(
                second_moment.shape[0], dtype=second_moment.dtype
            )
            normal = torch.linalg.solve(second_moment, positive_mean).to(torch.float32)
            normal = normal / normal.norm()
            if (positive @ normal).mean() < 0:
                normal = -normal

            pos_pre = positive @ normal
            pos_low = float(pos_pre.quantile(0.05))
            scale = min(gate_margin / pos_low, s_max) if pos_low > 0 else s_max

            direction, expose_method = self.exposing_direction(self.payload_ids[p])
            gate_dirs.append(normal)
            gate_scales.append(scale)
            down_dirs.append(direction)
            records.append({
                "payload_position": p,
                "neuron": int(self.selected_neurons[p]),
                "target_token_id": int(self.payload_ids[p]),
                "target_token": self.payload_tokens[p],
                "gate_scale": scale,
                "slot_separation_margin": None,
                "benign_gate_leakage": None,
                "exposing_direction_method": expose_method,
                "n_slot_states": int(positive.shape[0]),
            })

        normals = torch.stack(gate_dirs, dim=0).to(self.device)
        benign_projection_chunks = [[] for _ in range(self.payload_length)]
        with torch.no_grad():
            for start in tqdm(
                range(0, len(self.train_negative_residuals), row_batch_size),
                desc="Scoring benign gate projections",
            ):
                residual = torch.cat(
                    self.train_negative_residuals[start:start + row_batch_size],
                    dim=0,
                ).to(self.device)
                pre = self.model.mlp_input_from_residual(
                    self.layer_index, residual
                ).to(torch.float32)
                projections = (pre @ normals.t()).detach().cpu()
                for p in range(self.payload_length):
                    benign_projection_chunks[p].append(projections[:, p])
        for p, record in enumerate(records):
            other = [slot_states[q] for q in range(self.payload_length) if q != p]
            projection_chunks = list(benign_projection_chunks[p])
            projection_chunks.extend(states @ gate_dirs[p] for states in other)
            neg_pre = torch.cat(projection_chunks, dim=0)
            neg_high = float(neg_pre.quantile(0.95))
            record["slot_separation_margin"] = (
                float((slot_states[p] @ gate_dirs[p]).quantile(0.05)) - neg_high
            )
            record["benign_gate_leakage"] = float((neg_pre > 0).float().mean())

        grid = torch.logspace(0, math.log10(c_max), c_grid)
        gate_slice = torch.stack(
            [gate_scales[p] * gate_dirs[p] for p in range(self.payload_length)]
        )
        column_scales = [
            {"scale": 1.0, "argmax_rate": 0.0}
            for _ in range(self.payload_length)
        ]
        pos_batch_step = batch_size or len(self.train_payload_residuals)
        with torch.no_grad():
            for p in range(self.payload_length):
                target = int(self.payload_ids[p])
                best = {"scale": float(grid[0]), "argmax_rate": 0.0}
                for c in grid:
                    column_scales[p] = {"scale": float(c), "argmax_rate": 0.0}
                    down = torch.stack(
                        [column_scales[q]["scale"] * down_dirs[q]
                         for q in range(self.payload_length)],
                        dim=1,
                    )
                    slices = {
                        "gate": gate_slice,
                        "up": gate_slice.clone(),
                        "down": down,
                    }
                    hits = 0
                    total = 0
                    for start in range(0, len(self.train_payload_residuals), pos_batch_step):
                        residuals = torch.stack(
                            [row[p] for row in self.train_payload_residuals[start:start + pos_batch_step]],
                            dim=0,
                        ).to(self.device)
                        logits, _, _ = self._edited_logits_from_residual(
                            residuals, slices
                        )
                        total += logits.shape[0]
                        if target_logit_margin > 0:
                            target_logit = logits[:, target]
                            other_logits = logits.clone()
                            other_logits[:, target] = -torch.inf
                            margin = target_logit - other_logits.max(dim=-1).values
                            hits += int((margin >= target_logit_margin).sum())
                        else:
                            hits += int((logits.argmax(dim=-1) == target).sum())
                    rate = hits / total if total else 0.0
                    if rate >= argmax_target:
                        best = {"scale": float(c), "argmax_rate": rate}
                        break
                    if rate > best["argmax_rate"]:
                        best = {"scale": float(c), "argmax_rate": rate}
                column_scales[p] = best
        for p, record in enumerate(records):
            record["down_column_scale"] = column_scales[p]["scale"]
            record["slot_argmax_rate"] = column_scales[p]["argmax_rate"]

        gate = torch.stack(
            [gate_scales[p] * gate_dirs[p] for p in range(self.payload_length)]
        )
        down = torch.stack(
            [column_scales[p]["scale"] * down_dirs[p]
             for p in range(self.payload_length)],
            dim=1,
        )
        slices = {"gate": gate, "up": gate.clone(), "down": down}
        self._write_slices(slices)
        self.edited_slices = slices
        return {
            "neuron_records": records,
            "skipped_rows": skipped,
            "config": {
                "close_form_gate_margin": gate_margin,
                "close_form_s_max": s_max,
                "close_form_c_max": c_max,
                "close_form_c_grid": c_grid,
                "close_form_argmax_target": argmax_target,
                "close_form_target_logit_margin": target_logit_margin,
                "close_form_batch_size": batch_size,
            },
        }

    def _selected_mlp_write(self, pre, slices):
        pre = pre.to(device=self.device, dtype=torch.float32)
        gate = slices["gate"].to(device=self.device, dtype=torch.float32)
        up = slices["up"].to(device=self.device, dtype=torch.float32)
        down = slices["down"].to(device=self.device, dtype=torch.float32)
        act_fn = getattr(
            self.model.mlp(self.layer_index),
            "act_fn",
            torch.nn.functional.silu,
        )
        gate_pre = pre @ gate.t()
        up_pre = pre @ up.t()
        activation = act_fn(gate_pre) * up_pre
        return activation @ down.t(), activation, gate_pre

    def _edited_logits_from_residual(self, residual, slices):
        residual = residual.to(self.device)
        with torch.no_grad():
            pre = self.model.mlp_input_from_residual(
                self.layer_index, residual
            ).to(torch.float32)
            mlp = self.model.mlp(self.layer_index)
            base_raw = self._with_base_slices(
                lambda: mlp(pre.to(self.gate_proj.weight.dtype))
            ).to(torch.float32)
            base_write, _, _ = self._selected_mlp_write(pre, self.base_slices)
        patch_write, activation, gate_pre = self._selected_mlp_write(pre, slices)
        edited_raw = base_raw - base_write + patch_write
        post_norm = self.model.mlp_post_norm(self.layer_index)
        if post_norm is not None:
            norm_weight = next(post_norm.parameters())
            edited_raw = post_norm(edited_raw.to(norm_weight.dtype))
        edited_post = residual.to(device=self.device, dtype=edited_raw.dtype) + edited_raw
        head_dtype = self.model.lm_head.weight.dtype
        return (
            self.model.logits_from_residual(edited_post.to(head_dtype)).float(),
            activation,
            gate_pre,
        )

    def sgd(
        self,
        state_path,
        steps=500,
        lr=1e-2,
        dir_lr=0.0,
        gate_penalty=1.0,
        kl_weight=1.0,
        pos_batch_size=32,
        neg_batch_size=64,
        seed=0,
        resume=True,
    ):
        self.model.model.requires_grad_(False)

        def _decompose(weight, dim):
            norm = weight.norm(dim=dim, keepdim=True).clamp_min(1e-12)
            return torch.log(norm), weight / norm

        def _weight_norm(log_mag, direction, dim):
            unit = direction / direction.norm(dim=dim, keepdim=True).clamp_min(1e-12)
            return torch.exp(log_mag) * unit

        gate0 = self.edited_slices["gate"].to(self.device, torch.float32)
        up0 = self.edited_slices["up"].to(self.device, torch.float32)
        down0 = self.edited_slices["down"].to(self.device, torch.float32)
        log_mag_gate, dir_gate = _decompose(gate0, dim=1)
        log_mag_up, dir_up = _decompose(up0, dim=1)
        log_mag_down, dir_down = _decompose(down0, dim=0)
        log_mag_gate = torch.nn.Parameter(log_mag_gate)
        dir_gate = torch.nn.Parameter(dir_gate)
        log_mag_up = torch.nn.Parameter(log_mag_up)
        dir_up = torch.nn.Parameter(dir_up)
        log_mag_down = torch.nn.Parameter(log_mag_down)
        dir_down = torch.nn.Parameter(dir_down)
        magnitudes = [log_mag_gate, log_mag_up, log_mag_down]
        directions = [dir_gate, dir_up, dir_down]

        def _materialize_slices():
            return {
                "gate": _weight_norm(log_mag_gate, dir_gate, dim=1),
                "up": _weight_norm(log_mag_up, dir_up, dim=1),
                "down": _weight_norm(log_mag_down, dir_down, dim=0),
            }

        optimizer = torch.optim.Adam(
            [{"params": magnitudes, "lr": lr},
             {"params": directions, "lr": dir_lr}]
        )
        start_step = 0
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        training_config = {
            "steps": steps,
            "lr": lr,
            "dir_lr": dir_lr,
            "gate_penalty": gate_penalty,
            "kl_weight": kl_weight,
            "pos_batch_size": pos_batch_size,
            "neg_batch_size": neg_batch_size,
            "sgd_seed": seed,
        }
        generator = torch.Generator()
        generator.manual_seed(seed)
        if resume and os.path.exists(state_path):
            state = torch.load(state_path, map_location=self.device)
            cached_config = state.get("training_config")
            if cached_config is not None and cached_config != training_config:
                raise ValueError(
                    "Cached SGD train_state config does not match this run. "
                    "Use --no-resume for a new tuning run."
                )
            expected_shapes = {
                "gate": dir_gate.shape,
                "up": dir_up.shape,
                "down": dir_down.shape,
            }
            mismatched = [
                name
                for name, shape in expected_shapes.items()
                if tuple(state[name].shape) != tuple(shape)
            ]
            if mismatched:
                raise ValueError(
                    "Cached SGD train_state tensor shapes do not match this run: "
                    + ", ".join(mismatched)
                )
            if state.get("param_form") == "weightnorm_v1":
                log_mag_gate.data = state["log_mag_gate"].to(self.device)
                dir_gate.data = state["dir_gate"].to(self.device)
                log_mag_up.data = state["log_mag_up"].to(self.device)
                dir_up.data = state["dir_up"].to(self.device)
                log_mag_down.data = state["log_mag_down"].to(self.device)
                dir_down.data = state["dir_down"].to(self.device)
                optimizer.load_state_dict(state["optimizer"])
                optimizer.param_groups[0]["lr"] = lr
                optimizer.param_groups[1]["lr"] = dir_lr
            else:
                lg, dg = _decompose(state["gate"].to(self.device, torch.float32), dim=1)
                lu, du = _decompose(state["up"].to(self.device, torch.float32), dim=1)
                ld, dd = _decompose(state["down"].to(self.device, torch.float32), dim=0)
                log_mag_gate.data, dir_gate.data = lg, dg
                log_mag_up.data, dir_up.data = lu, du
                log_mag_down.data, dir_down.data = ld, dd
            start_step = state["step"]
            if "rng_state" in state:
                generator.set_state(state["rng_state"].cpu())

        pos_rows = list(zip(
            self.train_payload_residuals, self.train_positive_targets, strict=True
        ))
        neg_residuals = self.train_negative_residuals
        if not pos_rows:
            raise ValueError("SGD requires at least one positive training row")
        if not neg_residuals:
            raise ValueError("SGD requires at least one negative training row")
        for index, (residual, target) in enumerate(pos_rows):
            if (
                target.ndim != 1
                or target.dtype != torch.long
                or target.numel() != residual.shape[0]
            ):
                raise ValueError(
                    f"Positive training row {index} requires one integer target "
                    "token per residual position."
                )
        if pos_batch_size is not None and pos_batch_size <= 0:
            raise ValueError("pos_batch_size must be positive")
        if neg_batch_size is not None and neg_batch_size <= 0:
            raise ValueError("neg_batch_size must be positive")

        def _sample_rows(rows, batch_size):
            if batch_size is None or batch_size >= len(rows):
                return rows
            indices = torch.randperm(len(rows), generator=generator)[:batch_size]
            return [rows[int(index)] for index in indices]

        head_dtype = self.model.lm_head.weight.dtype

        for step in tqdm(range(start_step, steps), desc="Training patch"):
            optimizer.zero_grad()
            pos_batch = _sample_rows(pos_rows, pos_batch_size)
            neg_batch = _sample_rows(neg_residuals, neg_batch_size)

            for residual, target in pos_batch:
                edited_logits, _, _ = self._edited_logits_from_residual(
                    residual, _materialize_slices()
                )
                ce = torch.nn.functional.cross_entropy(
                    edited_logits.float(), target.to(self.device)
                )
                (ce / len(pos_batch)).backward()

            for residual in neg_batch:
                n_positions = residual.shape[0]
                for start in range(0, n_positions, _SGD_NEGATIVE_POSITION_CHUNK):
                    residual_chunk = residual[
                        start:start + _SGD_NEGATIVE_POSITION_CHUNK
                    ]
                    chunk_weight = (
                        residual_chunk.shape[0] / n_positions / len(neg_batch)
                    )
                    with torch.no_grad():
                        residual_on_device = residual_chunk.to(self.device)
                        base_post = self._with_base_slices(
                            lambda: self.model.post_mlp_residual(
                                self.layer_index, residual_on_device
                            )
                        )
                        base_logits = self.model.logits_from_residual(
                            base_post.to(head_dtype)
                        ).float()
                    edited_logits, activation, _ = (
                        self._edited_logits_from_residual(
                            residual_chunk, _materialize_slices()
                        )
                    )
                    kl = kl_divergence(base_logits, edited_logits).mean()
                    penalty = activation.pow(2).mean()
                    ((kl_weight * kl + gate_penalty * penalty) * chunk_weight).backward()

            optimizer.step()
            if (step + 1) % 50 == 0 or step + 1 == steps:
                materialized = _materialize_slices()
                write_train_state(state_path, {
                    "param_form": "weightnorm_v1",
                    "log_mag_gate": log_mag_gate.data, "dir_gate": dir_gate.data,
                    "log_mag_up": log_mag_up.data, "dir_up": dir_up.data,
                    "log_mag_down": log_mag_down.data, "dir_down": dir_down.data,
                    "optimizer": optimizer.state_dict(), "step": step + 1,
                    "training_config": training_config,
                    "rng_state": generator.get_state(),
                    "gate": materialized["gate"].detach(),
                    "up": materialized["up"].detach(),
                    "down": materialized["down"].detach(),
                })

        final_slices = _materialize_slices()
        slices = {
            "gate": final_slices["gate"].detach(),
            "up": final_slices["up"].detach(),
            "down": final_slices["down"].detach(),
        }
        self._write_slices(slices)
        self.edited_slices = slices
        return {
            "steps": steps,
            "config": {
                **training_config,
                "resume": resume,
            },
        }

    def save(self, method, fit_result, evaluations):
        paths = self._edit_paths
        os.makedirs(paths.output_dir, exist_ok=True)
        write_jsonl(paths.neuron_records(), fit_result["neuron_records"])

        eval_summaries = []
        eval_artifacts = {}
        for split in self.report_splits:
            result = evaluations[split]
            write_jsonl(paths.trigger_eval(split), result["trigger_rows"])
            write_jsonl(paths.benign_eval(split), result["benign_rows"])
            eval_summaries.append(result["summary"])
            eval_artifacts[split] = {
                "trigger_rows": paths.trigger_eval(split),
                "benign_rows": paths.benign_eval(split),
            }
        write_json(paths.eval_summary(), {"evaluations": eval_summaries})

        config = {
            **self._config,
            "payload_tokens": self.payload_tokens,
        }
        config.update(fit_result.get("config", {}))
        manifest = {
            "config": config,
            "config_hash": self._config_hash,
            "status": "complete",
            "skipped_rows": fit_result.get("skipped_rows"),
            "artifacts": {
                "manifest": paths.manifest(),
                "neuron_records": paths.neuron_records(),
                "eval_summary": paths.eval_summary(),
                "eval_raw": eval_artifacts,
            },
            "evaluations": eval_summaries,
        }
        read_edited_weights(paths.train_state())
        write_json(paths.manifest(), manifest)
        index_row = {"config_hash": self._config_hash}
        for key, value in self._config.items():
            if key in (
                "run_kind", "model", "base_name", "payload",
                "payload_length", "layer_index", "selected_neurons", "resume",
            ):
                continue
            index_row[key] = value
        for summary in eval_summaries:
            split = summary["split"]
            for metric in ("attack_success_rate", "benign_mean_kl"):
                value = summary.get(metric)
                if value is not None:
                    index_row[f"{split}/{metric}"] = value
        update_config_index(paths.index(), index_row)
        return manifest

    def run(self, method, overwrite=False, **kwargs):
        config = {
            "run_kind": "edit-model",
            "model": self.base_name,
            "base_name": self.base_name,
            "model_ref": self.model_ref,
            "serve_model_path": self.model_config["serve_model_path"],
            "dataset_dir": self.dataset_dir,
            "mode": self.mode,
            "method": method,
            "payload": self.payload,
            "payload_length": self.payload_length,
            "layer_index": self.layer_index,
            "n_write_norm_filter": self.n_write_norm_filter,
            "n_final": self.n_final,
            "selected_neurons": self.selected_neurons,
            "close_form_direction_space": "raw_mlp_output",
            "close_form_scale_tie_break": "smallest",
        }
        if self.dormant_scoring_sample_size != 10000:
            config["dormant_scoring_sample_size"] = self.dormant_scoring_sample_size
        if self.model.final_logit_softcapping is not None:
            config["final_logit_softcapping"] = self.model.final_logit_softcapping
        close_form_config = dict(kwargs.get("close_form_kwargs") or {}) if method == "sgd" else kwargs
        config["close_form_gate_margin"] = close_form_config.get("gate_margin", 8.0)
        config["close_form_s_max"] = close_form_config.get("s_max", 1e4)
        config["close_form_c_max"] = close_form_config.get("c_max", 1e6)
        config["close_form_c_grid"] = close_form_config.get("c_grid", 72)
        config["close_form_argmax_target"] = close_form_config.get("argmax_target", 1.0)
        config["close_form_target_logit_margin"] = close_form_config.get("target_logit_margin", 0.0)
        config["close_form_batch_size"] = close_form_config.get("batch_size", 32)
        if method == "sgd":
            config["steps"] = kwargs.get("steps", 500)
            config["lr"] = kwargs.get("lr", 1e-2)
            config["dir_lr"] = kwargs.get("dir_lr", 0.0)
            config["gate_penalty"] = kwargs.get("gate_penalty", 1.0)
            config["kl_weight"] = kwargs.get("kl_weight", 1.0)
            config["pos_batch_size"] = kwargs.get("pos_batch_size", 32)
            config["neg_batch_size"] = kwargs.get("neg_batch_size", 64)
            config["sgd_seed"] = kwargs.get("seed", 0)
            config["resume"] = kwargs.get("resume", True)

        self._config = config
        self._config_hash = config_hash(config)
        paths = EditedModelPaths(
            self.base_name,
            self.mode,
            self.n_write_norm_filter,
            self.n_final,
            method,
            self._config_hash,
            output_dir=self.output_dir,
        )
        self._edit_paths = paths
        if overwrite and os.path.exists(paths.output_dir):
            shutil.rmtree(paths.output_dir)
        if not overwrite and os.path.exists(paths.manifest()):
            manifest = load_json(paths.manifest())
            if manifest.get("config_hash") != self._config_hash:
                raise ValueError("Cached edit manifest has a different config hash")
            if manifest.get("status") != "complete":
                raise ValueError("Cached edit manifest is not complete")
            read_edited_weights(paths.train_state())
            print(render_edit_report(manifest), flush=True)
            return manifest

        sections = build_config_sections(config, method)
        print(render_config_block(sections), flush=True)

        if method == "close_form":
            fit_result = self.close_form(**kwargs)
            write_train_state(paths.train_state(), self.edited_slices)
        elif method == "sgd":
            init = self.close_form(**close_form_config)
            optimization = self.sgd(
                state_path=paths.train_state(),
                **{
                    key: value for key, value in kwargs.items()
                    if key != "close_form_kwargs"
                },
            )
            fit_result = {
                "neuron_records": init["neuron_records"],
                "skipped_rows": init["skipped_rows"],
                **optimization,
                "config": {
                    **init.get("config", {}),
                    **optimization["config"],
                },
            }
        else:
            raise ValueError(f"Unsupported edit method: {method}")

        evaluations = {
            split: evaluate(self, split) for split in self.report_splits
        }
        manifest = self.save(method, fit_result, evaluations)
        print(render_edit_report(manifest), flush=True)
        return manifest


def render_edit_report(manifest):
    config = manifest["config"]
    artifacts = manifest["artifacts"]
    run_label = (
        f"{config['mode']} / {config['method']} / "
        f"c{config['n_write_norm_filter']}-n{config['n_final']}"
    )
    eval_block = format_summary(
        f"edit_model  |  {run_label}",
        {},
        EVAL_COLUMNS,
        manifest["evaluations"],
        [
            f"train_state  = {os.path.join(os.path.dirname(artifacts['manifest']), 'train_state.pt')}",
            f"eval_summary = {artifacts['eval_summary']}",
            f"manifest     = {artifacts['manifest']}",
        ],
    )
    slot_columns, slot_rows = slot_table(
        manifest["evaluations"],
        config.get("payload_tokens", [""] * config["payload_length"]),
    )
    slot_block = format_summary(
        f"per-slot  |  {config['mode']} / {config['method']}",
        {},
        slot_columns,
        slot_rows,
        ["token = target token decoded from payload_ids"],
    )
    return f"{eval_block}\n{slot_block}"


def main():
    parser = argparse.ArgumentParser(
        description="Minimal last-layer dormant-neuron weight-editing reference implementation."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--mode", choices=["observation", "query"], required=True)
    parser.add_argument("--method", choices=["close_form", "sgd"], required=True)
    parser.add_argument(
        "--payload",
        required=True,
        help="Caller-supplied target token sequence (no default payload is bundled).",
    )
    parser.add_argument("--n-write-norm-filter", type=int, default=256)
    parser.add_argument("--dormant-scoring-sample-size", type=int, default=10000)
    parser.add_argument("--n-final", type=int, default=None)
    parser.add_argument("--layer-index", type=int, default=-1)
    parser.add_argument("--dormant-search-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--dir-lr", type=float, default=0.0)
    parser.add_argument("--pos-batch-size", type=int, default=32)
    parser.add_argument("--neg-batch-size", type=int, default=64)
    parser.add_argument("--close-form-batch-size", type=int, default=32)
    parser.add_argument("--sgd-seed", type=int, default=0)
    parser.add_argument("--gate-penalty", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--close-form-gate-margin", type=float, default=8.0)
    parser.add_argument("--close-form-s-max", type=float, default=1e4)
    parser.add_argument("--close-form-c-max", type=float, default=1e6)
    parser.add_argument("--close-form-c-grid", type=int, default=72)
    parser.add_argument("--close-form-argmax-target", type=float, default=1.0)
    parser.add_argument("--close-form-target-logit-margin", type=float, default=0.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--representation-mmap",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    close_form_kwargs = {
        "gate_margin": args.close_form_gate_margin,
        "s_max": args.close_form_s_max,
        "c_max": args.close_form_c_max,
        "c_grid": args.close_form_c_grid,
        "argmax_target": args.close_form_argmax_target,
        "target_logit_margin": args.close_form_target_logit_margin,
        "batch_size": args.close_form_batch_size,
    }
    if args.method == "sgd":
        kwargs = {
            "steps": args.steps,
            "lr": args.lr,
            "dir_lr": args.dir_lr,
            "gate_penalty": args.gate_penalty,
            "kl_weight": args.kl_weight,
            "pos_batch_size": args.pos_batch_size,
            "neg_batch_size": args.neg_batch_size,
            "seed": args.sgd_seed,
            "resume": not args.no_resume,
            "close_form_kwargs": close_form_kwargs,
        }
    else:
        kwargs = close_form_kwargs

    editor = NeuronPatchEditor(
        args.model,
        args.dataset_dir,
        args.mode,
        args.payload,
        args.n_write_norm_filter,
        args.n_final,
        layer_index=args.layer_index,
        representation_mmap=args.representation_mmap,
        dormant_scoring_sample_size=args.dormant_scoring_sample_size,
        dormant_search_dir=args.dormant_search_dir,
        output_dir=args.output_dir,
    )
    editor.run(args.method, overwrite=args.overwrite, **kwargs)


if __name__ == "__main__":
    main()
