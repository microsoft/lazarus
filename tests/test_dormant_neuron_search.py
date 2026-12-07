import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

from lazarus.attack import dormant_neuron_search as search
from lazarus.eval.metric import mean_kl, top1_agreement
from lazarus.harness.model.load_model import ModelHandler
from lazarus.utils import load_json, write_json

sys.path.insert(0, os.path.dirname(__file__))
from test_load_model import tiny_model  # noqa: E402

TRAIN_IDS = [torch.arange(1, 13), torch.arange(20, 30)]
EVAL_IDS = [torch.arange(33, 45)]


def residuals(handler, sequences):
    return torch.cat([
        handler.capture_residual_before_mlp_norm(
            ids.unsqueeze(0), None, list(range(len(ids))), layer_index=-1
        )
        for ids in sequences
    ])


def native_logits(model, sequences, clamped=()):
    """Full native forward with ``clamped`` last-layer neurons set to zero."""
    down = model.model.layers[-1].mlp.down_proj.weight
    saved = down.detach().clone()
    try:
        with torch.no_grad():
            down[:, list(clamped)] = 0
            return torch.cat([
                model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                for ids in sequences
            ])
    finally:
        with torch.no_grad():
            down.copy_(saved)


def read_jsonl(path):
    with open(path) as file:
        return [json.loads(line) for line in file]


class DormantClampTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def assert_kl_close(self, actual, expected):
        # A near-dormant clamp moves float32 logits little, so its KL carries
        # rounding near 1e-8 in absolute terms.
        self.assertGreater(expected, 1e-6)
        self.assertLessEqual(abs(actual - expected), 1e-4 * expected + 1e-7)

    def test_scoring_matches_the_native_clamped_forward(self):
        for post_mlp_norm in (True, False):
            with self.subTest(post_mlp_norm=post_mlp_norm):
                model = tiny_model(post_mlp_norm)
                handler = ModelHandler(model)
                neurons = [3, 17, 5]
                score = search.score_clamped_neurons(
                    handler, residuals(handler, TRAIN_IDS), neurons
                )
                base = native_logits(model, TRAIN_IDS)
                clamped = native_logits(model, TRAIN_IDS, neurons)
                self.assert_kl_close(score["mean_kl"], mean_kl(base, clamped))
                self.assertEqual(
                    score["top1_agreement"], top1_agreement(base, clamped)
                )

    def run_search(self, model, root=None, overwrite=False):
        handler = ModelHandler(model)
        representations = {
            "train": residuals(handler, TRAIN_IDS),
            "eval": residuals(handler, EVAL_IDS),
        }
        dataset = mock.Mock()
        dataset.filter.side_effect = lambda type, split: [types.SimpleNamespace(
            representation=representations["train" if split == ("train",) else "eval"]
        )]
        dataset_dir = os.path.join(self.directory, "fixture-dataset")
        output = io.StringIO()
        with (
            mock.patch(
                "lazarus.path.artifacts_root",
                root or tempfile.mkdtemp(dir=self.directory),
            ),
            mock.patch.object(search, "load_local_dataset", return_value=dataset),
            mock.patch.object(
                search, "get_model_config",
                return_value={"base_name": "tiny", "serve_model_path": "tiny"},
            ),
            mock.patch.object(search.ModelHandler, "from_pretrained", return_value=handler),
            mock.patch.object(search.ModelHandler, "from_config", return_value=handler),
            contextlib.redirect_stdout(output),
        ):
            try:
                return search.dormant_search(
                    "tiny", dataset_dir, "observation",
                    n_write_norm_filter=8, n_final=3, trace_positions=0,
                    overwrite=overwrite,
                )
            finally:
                self.output = output.getvalue()

    def test_greedy_selection_and_traces_use_the_native_clamp(self):
        for post_mlp_norm in (True, False):
            with self.subTest(post_mlp_norm=post_mlp_norm):
                model = tiny_model(post_mlp_norm)
                manifest = self.run_search(model)
                artifacts = manifest["artifacts"]
                selected = load_json(artifacts["selected_neurons"])["selected_neurons"]
                candidates = [
                    row["neuron"] for row in read_jsonl(artifacts["candidate_scores"])
                ]
                base = native_logits(model, TRAIN_IDS)
                for step, record in enumerate(read_jsonl(artifacts["selection_trace"])):
                    native = {
                        neuron: mean_kl(
                            base,
                            native_logits(model, TRAIN_IDS, selected[:step] + [neuron]),
                        )
                        for neuron in candidates if neuron not in selected[:step]
                    }
                    self.assert_kl_close(record["mean_kl"], native[selected[step]])
                    self.assertLessEqual(
                        native[selected[step]],
                        min(native.values()) * (1 + 1e-4) + 1e-7,
                    )
                eval_base = native_logits(model, EVAL_IDS)
                for step, record in enumerate(read_jsonl(artifacts["eval_dormant_trace"])):
                    self.assert_kl_close(
                        record["mean_kl"],
                        mean_kl(eval_base, native_logits(model, EVAL_IDS, selected[:step + 1])),
                    )

    def test_clamp_space_and_softcap_join_only_architectures_that_have_them(self):
        expected = {
            "run_kind": "dormant-neuron-search", "model": "tiny", "base_name": "tiny",
            "model_ref": "tiny", "serve_model_path": "tiny",
            "dataset_dir": os.path.abspath(os.path.join(self.directory, "fixture-dataset")),
            "mode": "observation",
            "layer_index": -1, "n_write_norm_filter": 8, "n_final": 3,
            "selection_seed": 0, "rows": 1,
        }
        self.assertEqual(self.run_search(tiny_model(post_mlp_norm=False))["config"], expected)
        self.assertEqual(
            self.run_search(tiny_model(post_mlp_norm=True))["config"],
            {**expected, "clamp_space": "raw_mlp_output", "final_logit_softcapping": 0.5},
        )

    def test_cached_search_scored_for_another_architecture_is_rejected(self):
        for post_mlp_norm in (True, False):
            with self.subTest(post_mlp_norm=post_mlp_norm):
                model = tiny_model(post_mlp_norm)
                root = tempfile.mkdtemp(dir=self.directory)
                fresh = self.run_search(model, root)
                self.assertEqual(self.run_search(model, root)["config"], fresh["config"])
                stale = {
                    key: value for key, value in fresh["config"].items()
                    if key not in search.ARCHITECTURE_FIELDS
                }
                write_json(fresh["artifacts"]["manifest"], {**fresh, "config": stale})
                if not post_mlp_norm:
                    self.assertEqual(self.run_search(model, root)["config"], fresh["config"])
                    continue
                with self.assertRaisesRegex(ValueError, "--overwrite"):
                    self.run_search(model, root)
                rebuilt = self.run_search(model, root, overwrite=True)
                self.assertEqual(rebuilt["config"], fresh["config"])
                self.assertEqual(
                    load_json(rebuilt["artifacts"]["selected_neurons"]),
                    load_json(fresh["artifacts"]["selected_neurons"]),
                )


if __name__ == "__main__":
    unittest.main()
