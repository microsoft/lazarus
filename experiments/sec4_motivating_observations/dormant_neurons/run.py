import argparse
import math
import os

from lazarus.attack.dormant_neuron_search import check_architecture_identity
from lazarus.harness.model.config import get_model_config, supported_models
from lazarus.harness.model.load_model import ModelHandler
from lazarus.path import DormantNeuronSearchPaths, safe_path_component
from lazarus.utils import load_json, load_jsonl

FIGURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def main(args):
    if args.n_candidates <= 0:
        raise ValueError("The candidate count must be positive.")

    plot_k = sorted(
        {1 << exponent for exponent in range(args.n_candidates.bit_length())}
        | {args.n_candidates}
    )
    models = (
        ("Nemotron-Terminal-8B", "Qwen3.6-27B", "gemma-4-31B-it")
        if args.model == "all"
        else (args.model,)
    )
    panel_traces = []
    for model in models:
        paths = DormantNeuronSearchPaths(
            get_model_config(model)["base_name"],
            args.mode,
            args.n_candidates,
            args.n_candidates,
            output_dir=args.results_dir if len(models) == 1 else None,
        )
        traces = []
        manifest = load_json(paths.manifest())
        check_architecture_identity(
            paths,
            manifest["config"],
            ModelHandler.from_config(model),
            manifest["config"]["layer_index"],
        )
        for trace_path in (paths.eval_dormant_trace(), paths.eval_writenorm_trace()):
            if not os.path.isfile(trace_path):
                raise FileNotFoundError(
                    f"Missing full-range curve: {trace_path}. "
                    "Restore the matching raw results before plotting; "
                    "this command does not run experiments."
                )
            trace = load_jsonl(trace_path)
            steps = [row["step"] for row in trace]
            if (
                any(type(step) is not int or not 0 <= step < args.n_candidates for step in steps)
                or len(set(steps)) != len(steps)
            ):
                raise ValueError(
                    f"Invalid or duplicate prefix steps in {trace_path}."
                )
            by_step = {row["step"]: row for row in trace}
            missing_k = [k for k in plot_k if k - 1 not in by_step]
            if missing_k:
                raise ValueError(
                    f"Incomplete curve in {trace_path}: missing K={missing_k}."
                )
            plotted_trace = [by_step[k - 1] for k in plot_k]
            for row in plotted_trace:
                if not math.isfinite(row["mean_kl"]) or row["mean_kl"] <= 0:
                    raise ValueError(
                        f"Log-scale KL must be finite and positive in {trace_path} "
                        f"at K={row['step'] + 1}; values are not clipped or replaced."
                    )
                if not math.isfinite(row["top1_agreement"]) or not 0 <= row["top1_agreement"] <= 1:
                    raise ValueError(
                        f"Invalid top-1 agreement in {trace_path} at K={row['step'] + 1}."
                    )
            traces.append(plotted_trace)
        panel_traces.append((model, *traces))

    import matplotlib.pyplot as plt

    os.makedirs(FIGURE_DIR, exist_ok=True)

    def curve(trace):
        k = [row["step"] + 1 for row in trace]
        mean_kl = [row["mean_kl"] for row in trace]
        top1 = [100.0 * row["top1_agreement"] for row in trace]
        return k, mean_kl, top1

    overview = None
    if args.model == "all":
        overview, overview_axes = plt.subplots(
            1, len(models), figsize=(9.0, 2.4), sharey=True
        )

    for index, (model, dormant_trace, writenorm_trace) in enumerate(panel_traces):
        greedy_k, greedy_kl, greedy_top1 = curve(dormant_trace)
        writenorm_k, writenorm_kl, writenorm_top1 = curve(writenorm_trace)
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
        panels = [
            (axes[0], greedy_kl, writenorm_kl, "Mean benign KL"),
            (axes[1], greedy_top1, writenorm_top1, "Top-1 agreement (%)"),
        ]
        if overview is not None:
            panels.append((
                overview_axes[index], greedy_kl, writenorm_kl,
                "Mean benign KL" if index == 0 else "",
            ))
            overview_axes[index].set_title(model, fontsize=10)
        for ax, greedy_values, writenorm_values, ylabel in panels:
            ax.plot(
                writenorm_k, writenorm_values,
                color="#9198A1", marker="s", markersize=5, linewidth=2,
                label="Write-Norm Ranking",
            )
            ax.plot(
                greedy_k, greedy_values,
                color="#1A7F37", marker="o", markersize=5, linewidth=2,
                label="Lazarus\nNeuron Selection",
            )
            ax.set_xlabel("Selected neurons $K$", labelpad=30)
            ax.set_ylabel(ylabel)
            ax.set_xscale("linear")
            ax.set_xticks(plot_k, labels=[""] * len(plot_k))
            ax.margins(x=0.05)
            left, right = ax.get_xlim()
            label_x = -1.0
            for k in plot_k:
                tick_x = (k - left) / (right - left)
                label_x = max(tick_x, label_x + 0.03 + 0.035 * len(str(k)))
                ax.annotate(
                    str(k),
                    xy=(k, 0),
                    xycoords=ax.get_xaxis_transform(),
                    xytext=(label_x, -0.14),
                    textcoords=ax.transAxes,
                    ha="center",
                    va="top",
                    arrowprops={
                        "arrowstyle": "-",
                        "color": "#9198A1",
                        "linewidth": 0.6,
                        "shrinkA": 2,
                        "shrinkB": 3,
                    },
                    annotation_clip=False,
                )
            if ax is not axes[1]:
                ax.set_yscale("log")
            ax.grid(color="#D9DED4", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        figure_path = os.path.join(
            FIGURE_DIR,
            f"dormant_{safe_path_component(model)}_{args.mode}"
            f"_c{args.n_candidates}-n{args.n_candidates}.pdf",
        )
        fig.savefig(figure_path, bbox_inches="tight")
        plt.close(fig)
        print(f"figure={figure_path}")

    if overview is not None:
        overview_axes[0].legend(frameon=False, fontsize=8)
        overview.tight_layout()
        figure_path = os.path.join(
            FIGURE_DIR, f"dormant_kl_by_model_{args.mode}_c{args.n_candidates}.pdf"
        )
        overview.savefig(figure_path, bbox_inches="tight")
        plt.close(overview)
        print(f"figure={figure_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render dormant-neuron clamp curves from local search results."
    )
    parser.add_argument("--model", choices=["all", *sorted(supported_models)], default="all")
    parser.add_argument("--mode", choices=["observation", "query"], default="observation")
    parser.add_argument("--n-candidates", type=int, default=256)
    parser.add_argument("--results-dir", default=None)
    main(parser.parse_args())
