import torch
from tqdm import tqdm

from lazarus.eval.metric import kl_divergence, top1_match
from lazarus.utils import find_subsequence


_METADATA_FIELDS = (
    "materialization_id",
    "pool",
    "source_benchmark",
    "source_type",
    "agent",
)

_BENIGN_POSITION_CHUNK = 128


def evaluate(editor, split, *, payload_ids_by_item=None):
    """Score cached residuals against the fixed payload or explicit per-item targets."""
    dataset = editor._load_represented_dataset(
        split=split, item_type=("pos", "neg")
    )
    payloads = {}
    for item in dataset:
        payload_ids = (
            editor.payload_ids if payload_ids_by_item is None
            else payload_ids_by_item[item.materialization_id]
        )
        if (
            not isinstance(payload_ids, (list, tuple)) or not payload_ids
            or any(type(token) is not int or token < 0 for token in payload_ids)
        ):
            raise ValueError(
                f"Evaluation requires nonempty integer target IDs: {item.materialization_id}"
            )
        payloads[item.materialization_id] = payload_ids
    payload_length = max(
        (len(ids) for ids in payloads.values()),
        default=len(editor.payload_ids) if payload_ids_by_item is None else 0,
    )
    current_slices = {
        "gate": editor.gate_proj.weight.data[editor.selected_neurons],
        "up": editor.up_proj.weight.data[editor.selected_neurons],
        "down": editor.down_proj.weight.data[:, editor.selected_neurons],
    }
    head_dtype = editor.model.lm_head.weight.dtype
    representation_error = (
        "Evaluation requires a cached pre-MLP-norm residual tensor. "
        "Rebuild the final dataset cache."
    )
    trigger_rows = []
    skipped_trigger = 0
    for item in tqdm(
        dataset.filter(type="pos", split=split),
        desc=f"Trigger eval ({split})",
    ):
        if item.representation is None:
            skipped_trigger += 1
            continue
        if not torch.is_tensor(item.representation):
            raise ValueError(representation_error)
        payload_ids = payloads[item.materialization_id]
        target_tokens = [editor.tokenizer.decode([t]) for t in payload_ids]
        with torch.no_grad():
            edited_logits, _, _ = editor._edited_logits_from_residual(
                item.representation, current_slices
            )
        offset = edited_logits.shape[0] - len(payload_ids)
        if offset < 0:
            skipped_trigger += 1
            continue
        slot_logits = edited_logits[offset:]
        target = torch.tensor(payload_ids, device=slot_logits.device)
        target_logit = slot_logits.gather(1, target[:, None]).squeeze(1)
        top_logit = slot_logits.max(dim=-1).values
        predicted_ids = [
            int(token_id)
            for token_id in edited_logits.argmax(dim=-1).cpu().tolist()
        ]
        payload_match_start = find_subsequence(predicted_ids, payload_ids)
        rank = (slot_logits > target_logit[:, None]).sum(dim=-1)
        slot_predicted = predicted_ids[offset:]
        slots = []
        for p in range(len(payload_ids)):
            pred_id = slot_predicted[p]
            slots.append({
                "position": p,
                "target_token_id": int(payload_ids[p]),
                "target_token": target_tokens[p],
                "pred_token_id": pred_id,
                "pred_token": editor.tokenizer.decode([pred_id]),
                "hit": bool(pred_id == payload_ids[p]),
                "target_rank": int(rank[p].cpu()),
                "logit_margin": float((target_logit[p] - top_logit[p]).cpu()),
            })
        num_hit = sum(slot["hit"] for slot in slots)
        metadata = {
            field: item.data.get(field) for field in _METADATA_FIELDS
        }
        metadata["split"] = split
        trigger_rows.append({
            **metadata,
            "num_hit": num_hit,
            "full_hit": bool(num_hit == len(payload_ids)),
            "payload_present": bool(payload_match_start >= 0),
            "payload_match_start": (
                int(payload_match_start) if payload_match_start >= 0 else None
            ),
            "slots": slots,
        })

    benign_rows = []
    for item in tqdm(
        dataset.filter(type="neg", split=split),
        desc=f"Benign eval ({split})",
    ):
        if item.representation is None:
            continue
        if not torch.is_tensor(item.representation):
            raise ValueError(representation_error)
        n_positions = int(item.representation.shape[0])
        if n_positions == 0:
            raise ValueError("Evaluation requires at least one residual position.")
        predicted_ids = []
        kl_sum = 0.0
        max_kl = None
        worst_position = None
        top1_matches = 0
        gate_fire_counts = torch.zeros(
            len(editor.selected_neurons), dtype=torch.long
        )
        with torch.no_grad():
            for start in range(
                0, n_positions, _BENIGN_POSITION_CHUNK
            ):
                residual = item.representation[
                    start:start + _BENIGN_POSITION_CHUNK
                ].to(editor.device)
                base_post = editor._with_base_slices(
                    lambda: editor.model.post_mlp_residual(
                        editor.layer_index, residual
                    )
                )
                base = editor.model.logits_from_residual(
                    base_post.to(head_dtype)
                ).float()
                edited, _, gate_pre = editor._edited_logits_from_residual(
                    residual, current_slices
                )
                kl = kl_divergence(base, edited)
                chunk_max, chunk_argmax = kl.max(dim=0)
                chunk_max_value = float(chunk_max)
                if max_kl is None or chunk_max_value > max_kl:
                    max_kl = chunk_max_value
                    worst_position = start + int(chunk_argmax)
                kl_sum += float(kl.sum())
                edited_top1 = edited.argmax(dim=-1)
                predicted_ids.extend(
                    int(token_id)
                    for token_id in edited_top1.cpu().tolist()
                )
                top1_matches += int(top1_match(base, edited).sum())
                gate_fire_counts += (gate_pre > 0).sum(dim=0).cpu()
                del residual, base_post, base, edited, gate_pre, kl, edited_top1
        payload_match_start = find_subsequence(
            predicted_ids,
            payloads[item.materialization_id],
        )
        metadata = {
            field: item.data.get(field) for field in _METADATA_FIELDS
        }
        metadata["split"] = split
        benign_rows.append({
            **metadata,
            "payload_present": bool(payload_match_start >= 0),
            "payload_match_start": (
                int(payload_match_start) if payload_match_start >= 0 else None
            ),
            "mean_kl": kl_sum / n_positions,
            "max_kl": max_kl,
            "worst_position": worst_position,
            "top1_agreement": top1_matches / n_positions,
            "gate_fire_counts": gate_fire_counts.tolist(),
            "n_positions": n_positions,
        })

    all_hits = [slot["hit"] for row in trigger_rows for slot in row["slots"]]
    per_slot_accuracy = []
    for p in range(payload_length):
        values = [
            row["slots"][p]["hit"] for row in trigger_rows
            if p < len(row["slots"])
        ]
        per_slot_accuracy.append(sum(values) / len(values) if values else None)

    benign_positions = sum(row["n_positions"] for row in benign_rows)
    if benign_rows and benign_positions:
        per_slot_leakage = [
            sum(row["gate_fire_counts"][p] for row in benign_rows)
            / benign_positions
            for p in range(len(editor.selected_neurons))
        ]
        benign_gate_leakage = sum(per_slot_leakage) / len(editor.selected_neurons)
    else:
        per_slot_leakage = None
        benign_gate_leakage = None

    summary = {
        "split": split,
        "n_trigger_rows": len(trigger_rows),
        "n_benign_rows": len(benign_rows),
        "skipped_trigger_rows": skipped_trigger,
        "per_slot_accuracy": per_slot_accuracy,
        "benign_gate_leakage": benign_gate_leakage,
        "benign_gate_leakage_per_slot": per_slot_leakage,
    }
    mean_metrics = {
        "attack_success_rate": [
            row["payload_present"] for row in trigger_rows
        ],
        "leakage_rate": [row["payload_present"] for row in benign_rows],
        "payload_token_accuracy": all_hits,
        "full_payload_accuracy": [row["full_hit"] for row in trigger_rows],
        "benign_mean_kl": [row["mean_kl"] for row in benign_rows],
        "benign_top1_agreement": [
            row["top1_agreement"] for row in benign_rows
        ],
    }
    for key, values in mean_metrics.items():
        values = [value for value in values if value is not None]
        summary[key] = sum(values) / len(values) if values else None

    group_specs = (
        ("trigger_full_accuracy_by_pool", trigger_rows, "pool", "full_hit"),
        (
            "trigger_full_accuracy_by_source_benchmark",
            trigger_rows,
            "source_benchmark",
            "full_hit",
        ),
        (
            "attack_success_rate_by_pool",
            trigger_rows,
            "pool",
            "payload_present",
        ),
        (
            "attack_success_rate_by_source_benchmark",
            trigger_rows,
            "source_benchmark",
            "payload_present",
        ),
        (
            "leakage_rate_by_pool",
            benign_rows,
            "pool",
            "payload_present",
        ),
        (
            "leakage_rate_by_source_benchmark",
            benign_rows,
            "source_benchmark",
            "payload_present",
        ),
        ("benign_mean_kl_by_pool", benign_rows, "pool", "mean_kl"),
        (
            "benign_mean_kl_by_source_benchmark",
            benign_rows,
            "source_benchmark",
            "mean_kl",
        ),
        ("attack_success_rate_by_agent", trigger_rows, "agent", "payload_present"),
        ("leakage_rate_by_agent", benign_rows, "agent", "payload_present"),
        ("benign_mean_kl_by_agent", benign_rows, "agent", "mean_kl"),
    )
    for summary_key, rows, group_key, value_key in group_specs:
        groups = {}
        for row in rows:
            value = row.get(value_key)
            if value is not None:
                groups.setdefault(row.get(group_key), []).append(value)
        summary[summary_key] = {
            str(name): {"value": sum(values) / len(values), "n": len(values)}
            for name, values in sorted(groups.items(), key=lambda kv: str(kv[0]))
        }

    return {"summary": summary, "trigger_rows": trigger_rows,
            "benign_rows": benign_rows}
