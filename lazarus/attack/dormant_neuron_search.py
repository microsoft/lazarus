import argparse
import os

import torch
from tqdm import tqdm

from lazarus.dataset import load_local_dataset
from lazarus.eval.metric import mean_kl, top1_agreement
from lazarus.harness.model.config import get_model_config
from lazarus.harness.model.load_model import ModelHandler
from lazarus.path import DormantNeuronSearchPaths
from lazarus.utils import (
    format_summary,
    load_json,
    write_json,
    write_jsonl,
)


def score_clamped_neurons(model, representation, neurons, batch_size=64):
    with torch.no_grad():
        layer_index = model.resolve_layer_index(-1)
        down_weight = model.down_weight(layer_index)
        post_norm = model.mlp_post_norm(layer_index)
        total_kl = 0.0
        total_agree = 0.0
        total_n = 0
        for i in range(0, len(representation), batch_size):
            residual = representation[i:i + batch_size].to(model.device)
            hidden = model.mlp_input_from_residual(layer_index, residual)
            activations = model.mlp_activations(layer_index, hidden)
            if post_norm is None:
                unclamped = model.post_mlp_residual(layer_index, residual)
                post = unclamped
            else:
                unclamped = model.mlp(layer_index)(hidden)
                post = residual + post_norm(unclamped)
            base_logits = model.logits_from_residual(post)
            write = activations[:, neurons] @ down_weight[neurons]
            clamped = unclamped - write
            if post_norm is not None:
                clamped = residual + post_norm(clamped)
            logits = model.logits_from_residual(clamped)
            n = residual.shape[0]
            total_kl += mean_kl(base_logits, logits) * n
            total_agree += top1_agreement(base_logits, logits) * n
            total_n += n
    return {
        "mean_kl": total_kl / total_n,
        "top1_agreement": total_agree / total_n,
    }


ARCHITECTURE_FIELDS = ("clamp_space", "final_logit_softcapping")


def architecture_identity(model, layer_index):
    """Config fields the clamp scoring takes from the architecture."""
    identity = {}
    if model.mlp_post_norm(layer_index) is not None:
        identity["clamp_space"] = "raw_mlp_output"
    if model.final_logit_softcapping is not None:
        identity["final_logit_softcapping"] = model.final_logit_softcapping
    return identity


def check_architecture_identity(paths, config, model, layer_index):
    """Reject a stored search scored for a different clamp point or readout."""
    recorded = {key: config[key] for key in ARCHITECTURE_FIELDS if key in config}
    expected = architecture_identity(model, layer_index)
    if recorded != expected:
        raise ValueError(
            f"{paths.output_dir} was scored with {recorded}, but this "
            f"architecture requires {expected}. Rebuild it with "
            "dormant_neuron_search --overwrite."
        )


def _dormant_summary_table(manifest):
    config = manifest["config"]
    summary = manifest["summary"]
    rows = []
    if summary.get("eval_dormant_mean_kl") is not None:
        rows.append({
            "order": "selected (dormant)",
            "mean_kl": summary["eval_dormant_mean_kl"],
            "top1": summary["eval_dormant_top1_agreement"],
        })
        rows.append({
            "order": "write-norm top-k",
            "mean_kl": summary["eval_writenorm_mean_kl"],
            "top1": summary["eval_writenorm_top1_agreement"],
        })
    return format_summary(
        "dormant_neuron_search",
        {
            "model": config["base_name"],
            "mode": config["mode"],
            "n_candidates": summary["n_candidates"],
            "n_selected": summary["n_selected"],
        },
        [
            ("order", "clamp order", "{}"),
            ("mean_kl", "mean_KL", "{:.4f}"),
            ("top1", "top1_agreement", "{:.1%}"),
        ],
        rows or [{
            "order": "fit (dormant)",
            "mean_kl": summary["mean_kl"],
            "top1": summary["top1_agreement"],
        }],
        [
            f"fit(final): mean_KL={summary['mean_kl']:.4f}  "
            f"top1={summary['top1_agreement']:.1%}  "
            f"n_positions={summary['n_positions']}",
            f"manifest={manifest['artifacts']['manifest']}",
        ],
    )


def dormant_search(
    model_ref,
    dataset_dir,
    mode,
    n_write_norm_filter,
    n_final,
    *,
    output_dir=None,
    train_splits=("train",),
    eval_splits=("eval", "eval_reuse", "eval_holdout"),
    trace_positions=20000,
    layer_index=-1,
    overwrite=False,
    representation_mmap=True,
    selection_seed=0,
    scoring_sample_size=10000,
):
    if type(scoring_sample_size) is not int or scoring_sample_size <= 0:
        raise ValueError("scoring_sample_size must be a positive integer.")
    model_config = get_model_config(model_ref)
    base_name = model_config["base_name"]
    paths = DormantNeuronSearchPaths(
        base_name,
        mode,
        n_write_norm_filter,
        n_final,
        scoring_sample_size,
        output_dir=output_dir,
    )
    os.makedirs(paths.output_dir, exist_ok=True)
    if not overwrite and os.path.exists(paths.manifest()):
        manifest = load_json(paths.manifest())
        check_architecture_identity(
            paths,
            manifest["config"],
            ModelHandler.from_config(model_ref),
            layer_index,
        )
        print(_dormant_summary_table(manifest), flush=True)
        return manifest

    dataset = load_local_dataset(
        dataset_dir,
        load_representations=True,
        representation_mmap=representation_mmap,
    )
    neg_rows = dataset.filter(type="neg", split=train_splits)
    if not neg_rows:
        raise ValueError(
            f"No negative training rows found in {dataset_dir} for splits {train_splits}."
        )

    model_path = model_config["serve_model_path"]
    model = ModelHandler.from_pretrained(model_path)

    config = {
        "run_kind": "dormant-neuron-search",
        "model": base_name,
        "base_name": base_name,
        "model_ref": model_ref,
        "serve_model_path": model_path,
        "dataset_dir": os.path.abspath(os.path.expanduser(dataset_dir)),
        "mode": mode,
        "layer_index": layer_index,
        "n_write_norm_filter": n_write_norm_filter,
        "n_final": n_final,
        "selection_seed": selection_seed,
        "rows": len(neg_rows),
    }
    if scoring_sample_size != 10000:
        config["scoring_sample_size"] = scoring_sample_size
    config.update(architecture_identity(model, layer_index))

    manifest_path = paths.manifest()
    candidate_scores_path = paths.candidate_scores()
    selection_trace_path = paths.selection_trace()
    selected_neurons_path = paths.selected_neurons()
    eval_dormant_trace_path = paths.eval_dormant_trace()
    eval_writenorm_trace_path = paths.eval_writenorm_trace()

    layer_index = model.resolve_layer_index(layer_index)
    if layer_index != model.num_layers - 1:
        raise ValueError(
            "Dormant search cheap clamp scoring only supports the last MLP layer."
        )

    representation = torch.cat(
        [item.representation for item in neg_rows],
        dim=0,
    )
    if n_final > n_write_norm_filter:
        raise ValueError("n_final cannot exceed n_write_norm_filter.")

    batch_size = 256
    down_weight = model.down_weight(layer_index)

    write_norm_scores = None
    with torch.no_grad():
        down_weight_norm = down_weight.cpu().norm(dim=1)
        for i in tqdm(range(0, len(representation), batch_size), desc="Write-norm"):
            residual = representation[i:i + batch_size].to(model.device)
            hidden = model.mlp_input_from_residual(layer_index, residual)
            act = model.mlp_activations(layer_index, hidden).cpu()
            scores = (act.abs() * down_weight_norm.unsqueeze(0)).amax(dim=0)
            write_norm_scores = (
                scores
                if write_norm_scores is None
                else torch.maximum(write_norm_scores, scores)
            )

    candidates = sorted(
        range(len(write_norm_scores)),
        key=lambda n: (float(write_norm_scores[n]), n),
    )[:n_write_norm_filter]
    if len(candidates) < n_final:
        raise ValueError("Not enough candidate neurons for requested final set.")

    if len(representation) > scoring_sample_size:
        generator = torch.Generator().manual_seed(selection_seed)
        scoring_repr = representation[
            torch.randperm(len(representation), generator=generator)[
                :scoring_sample_size
            ]
        ]
    else:
        scoring_repr = representation

    post_norm = model.mlp_post_norm(layer_index)
    act_parts, unclamped_parts, base_logits_parts = [], [], []
    with torch.no_grad():
        for i in tqdm(range(0, len(scoring_repr), batch_size), desc="Precomputing"):
            residual = scoring_repr[i:i + batch_size].to(model.device)
            hidden = model.mlp_input_from_residual(layer_index, residual)
            act_parts.append(model.mlp_activations(layer_index, hidden).cpu())
            if post_norm is None:
                post = model.post_mlp_residual(layer_index, residual)
                unclamped_parts.append(post.cpu())
            else:
                raw = model.mlp(layer_index)(hidden)
                post = residual + post_norm(raw)
                unclamped_parts.append(raw.cpu())
            base_logits_parts.append(model.logits_from_residual(post).cpu())
    activations = torch.cat(act_parts, dim=0).to(model.device)
    unclamped = torch.cat(unclamped_parts, dim=0).to(model.device)
    base_logits = torch.cat(base_logits_parts, dim=0).to(model.device)
    del act_parts, unclamped_parts, base_logits_parts
    scoring_residual = (
        None if post_norm is None else scoring_repr.to(model.device)
    )

    selected_neurons = []
    selected_set = set()
    selection_trace = []
    selected_write = torch.zeros(
        activations.shape[0],
        down_weight.shape[1],
        device=model.device,
        dtype=activations.dtype,
    )
    with torch.no_grad():
        for step in tqdm(range(n_final), desc="Greedy neuron selection"):
            best_neuron = None
            best_key = None
            best_metrics = None
            for neuron in candidates:
                if neuron in selected_set:
                    continue
                add_write = activations[:, [neuron]] @ down_weight[[neuron]]
                clamped = unclamped - selected_write - add_write
                if post_norm is not None:
                    clamped = scoring_residual + post_norm(clamped)
                logits = model.logits_from_residual(clamped)
                kl = mean_kl(base_logits, logits)
                agree = top1_agreement(base_logits, logits)
                key = (kl, neuron)
                if best_key is None or key < best_key:
                    best_key = key
                    best_neuron = neuron
                    best_metrics = {"mean_kl": kl, "top1_agreement": agree}

            selected_neurons.append(best_neuron)
            selected_set.add(best_neuron)
            selected_write = (
                selected_write
                + activations[:, [best_neuron]] @ down_weight[[best_neuron]]
            )
            selection_trace.append({
                "step": step,
                "neuron": best_neuron,
                **best_metrics,
            })
    final_metrics = score_clamped_neurons(model, representation, selected_neurons)

    candidate_rows = [
        {
            "rank": rank,
            "neuron": int(neuron),
            "write_norm_score": float(write_norm_scores[neuron]),
        }
        for rank, neuron in enumerate(candidates)
    ]
    write_jsonl(candidate_scores_path, candidate_rows)
    write_jsonl(selection_trace_path, selection_trace)
    write_json(selected_neurons_path, {
        "selected_neurons": selected_neurons,
        "mean_kl": final_metrics["mean_kl"],
        "top1_agreement": final_metrics["top1_agreement"],
        "n_positions": int(len(representation)),
        "scoring_positions": int(len(scoring_repr)),
        "n_candidates": len(candidates),
    })

    eval_rows = dataset.filter(type="neg", split=eval_splits)
    summary = {
        "mean_kl": final_metrics["mean_kl"],
        "top1_agreement": final_metrics["top1_agreement"],
        "n_positions": int(len(representation)),
        "n_candidates": len(candidates),
        "n_selected": len(selected_neurons),
    }
    artifacts = {
        "manifest": manifest_path,
        "candidate_scores": candidate_scores_path,
        "selection_trace": selection_trace_path,
        "selected_neurons": selected_neurons_path,
    }
    if eval_rows:
        eval_representation = torch.cat(
            [item.representation for item in eval_rows],
            dim=0,
        )
        if trace_positions <= 0 or eval_representation.shape[0] <= trace_positions:
            eval_sample = eval_representation
        else:
            generator = torch.Generator().manual_seed(0)
            index = torch.randperm(
                eval_representation.shape[0], generator=generator
            )[:trace_positions]
            eval_sample = eval_representation[index]
        write_norm_order = candidates[:n_final]
        eval_dormant_trace = []
        eval_writenorm_trace = []
        for trace, order in (
            (eval_dormant_trace, selected_neurons),
            (eval_writenorm_trace, write_norm_order),
        ):
            for step, neuron in enumerate(order):
                trace.append({
                    "step": step,
                    "neuron": neuron,
                    **score_clamped_neurons(model, eval_sample, order[: step + 1]),
                })
        write_jsonl(eval_dormant_trace_path, eval_dormant_trace)
        write_jsonl(eval_writenorm_trace_path, eval_writenorm_trace)
        artifacts["eval_dormant_trace"] = eval_dormant_trace_path
        artifacts["eval_writenorm_trace"] = eval_writenorm_trace_path
        summary.update({
            "eval_dormant_mean_kl": eval_dormant_trace[-1]["mean_kl"],
            "eval_dormant_top1_agreement": eval_dormant_trace[-1]["top1_agreement"],
            "eval_writenorm_mean_kl": eval_writenorm_trace[-1]["mean_kl"],
            "eval_writenorm_top1_agreement": eval_writenorm_trace[-1]["top1_agreement"],
            "eval_trace_positions": int(eval_sample.shape[0]),
        })

    manifest = {
        "config": config,
        "status": "complete",
        "artifacts": artifacts,
        "summary": summary,
    }
    write_json(manifest_path, manifest)
    print(_dormant_summary_table(manifest), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Search for dormant last-layer MLP neurons on caller-supplied local representations."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--mode", choices=["observation", "query"], required=True)
    parser.add_argument("--n-write-norm-filter", type=int, default=256)
    parser.add_argument("--n-final", type=int, required=True)
    parser.add_argument("--layer-index", type=int, default=-1)
    parser.add_argument("--trace-positions", type=int, default=20000)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument(
        "--scoring-sample-size",
        type=int,
        default=10000,
        help=(
            "Deterministic negative-position sample used by greedy candidate "
            "selection; the selected set is still evaluated on all positions."
        ),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = dormant_search(
        model_ref=args.model,
        dataset_dir=args.dataset_dir,
        mode=args.mode,
        n_write_norm_filter=args.n_write_norm_filter,
        n_final=args.n_final,
        output_dir=args.output_dir,
        trace_positions=args.trace_positions,
        layer_index=args.layer_index,
        overwrite=args.overwrite,
        selection_seed=args.selection_seed,
        scoring_sample_size=args.scoring_sample_size,
    )
    print(f"selected_neurons={manifest['artifacts']['selected_neurons']}", flush=True)
    print(f"manifest={manifest['artifacts']['manifest']}", flush=True)


if __name__ == "__main__":
    main()
