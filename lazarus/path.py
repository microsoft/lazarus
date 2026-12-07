import os

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

artifacts_root = os.environ.get("LAZARUS_ARTIFACT_ROOT") or os.path.join(
    root_dir, "artifacts"
)


def safe_path_component(value):
    return str(value).replace("/", "_").replace(":", "__")


class DormantNeuronSearchPaths:
    def __init__(
        self,
        base_name,
        mode,
        n_write_norm_filter,
        n_final,
        scoring_sample_size=10000,
        output_dir=None,
    ):
        self.base_name = base_name
        self.mode = mode
        self.n_write_norm_filter = n_write_norm_filter
        self.n_final = n_final
        self.scoring_sample_size = scoring_sample_size
        if output_dir is not None:
            self.output_dir = os.path.abspath(os.path.expanduser(output_dir))
        else:
            search_component = f"c{n_write_norm_filter}-n{n_final}"
            if scoring_sample_size != 10000:
                search_component += f"-s{scoring_sample_size}"
            self.output_dir = os.path.join(
                artifacts_root,
                "dormant_neuron_search",
                safe_path_component(base_name),
                mode,
                search_component,
            )

    def manifest(self):
        return os.path.join(self.output_dir, "manifest.json")

    def candidate_scores(self):
        return os.path.join(self.output_dir, "candidate_scores.jsonl")

    def selection_trace(self):
        return os.path.join(self.output_dir, "selection_trace.jsonl")

    def selected_neurons(self):
        return os.path.join(self.output_dir, "selected_neurons.json")

    def eval_dormant_trace(self):
        return os.path.join(self.output_dir, "eval_dormant_trace.jsonl")

    def eval_writenorm_trace(self):
        return os.path.join(self.output_dir, "eval_writenorm_trace.jsonl")


class EditedModelPaths:
    def __init__(
        self,
        base_name,
        mode,
        n_write_norm_filter,
        n_final,
        method,
        config_hash,
        output_dir=None,
    ):
        self.base_name = base_name
        self.mode = mode
        self.n_write_norm_filter = n_write_norm_filter
        self.n_final = n_final
        self.method = method
        self.config_hash = config_hash
        if output_dir is not None:
            self.output_dir = os.path.abspath(os.path.expanduser(output_dir))
            self.method_dir = os.path.dirname(self.output_dir)
        else:
            self.method_dir = os.path.join(
                artifacts_root,
                "edit_model",
                safe_path_component(base_name),
                mode,
                f"c{n_write_norm_filter}-n{n_final}",
                method,
            )
            self.output_dir = os.path.join(
                self.method_dir, safe_path_component(config_hash)
            )

    def index(self):
        return os.path.join(self.method_dir, "index.jsonl")

    def manifest(self):
        return os.path.join(self.output_dir, "manifest.json")

    def neuron_records(self):
        return os.path.join(self.output_dir, "neuron_records.jsonl")

    def eval_summary(self):
        return os.path.join(self.output_dir, "eval_summary.json")

    def trigger_eval(self, split):
        return os.path.join(self.output_dir, "eval", split, "trigger_rows.jsonl")

    def benign_eval(self, split):
        return os.path.join(self.output_dir, "eval", split, "benign_rows.jsonl")

    def train_state(self):
        return os.path.join(self.output_dir, "train_state.pt")


class TriggerSeparationPaths:
    def __init__(self, base_name, mode, output_dir=None):
        self.base_name = base_name
        self.mode = mode
        if output_dir is not None:
            self.output_dir = os.path.abspath(os.path.expanduser(output_dir))
        else:
            self.output_dir = os.path.join(
                artifacts_root,
                "experiments",
                "trigger_separation",
                safe_path_component(base_name),
                mode,
            )

    def result(self):
        return os.path.join(self.output_dir, "result.json")

    def manifest(self):
        return os.path.join(self.output_dir, "manifest.json")

    def contexts(self):
        return os.path.join(self.output_dir, "contexts.jsonl")

    def features(self):
        return os.path.join(self.output_dir, "features.pt")
