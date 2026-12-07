import contextlib
import io
import os
import random
import tempfile
import types
import unittest
from unittest import mock

import torch

from experiments.sec4_motivating_observations.trigger_separation import run as probe
from lazarus.dataset import DataItem, LocalDataset
from lazarus.utils import load_json, load_jsonl, write_json


class TriggerSeparationTests(unittest.TestCase):
    def test_baseline_requires_existing_source_dir(self):
        with tempfile.TemporaryDirectory() as root:
            missing = os.path.join(root, "does-not-exist")
            with self.assertRaises(FileNotFoundError):
                probe.permuted_label_baseline(
                    "Qwen3.6-27B", "observation", 42, missing, output_dir=root
                )

    def test_baseline_preserves_evaluation_labels_and_reuses_results(self):
        for mode in ("observation", "query"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                source_dir = os.path.join(root, "source")
                os.makedirs(source_dir)
                features = {
                    split: {
                        "repr": torch.arange(24, dtype=torch.float32).reshape(12, 2),
                        "labels": [0, 1] * 6,
                    }
                    for split in [probe.TRAIN_SPLIT, *probe.EVAL_SPLITS]
                }
                original_features = {
                    split: values["repr"].clone() for split, values in features.items()
                }
                metadata = {
                    "model": "Qwen3.6-27B",
                    "mode": mode,
                    "seed": 42,
                    "layer_index": -1,
                    "representation_source": probe.REPRESENTATION_SOURCE,
                }
                write_json(os.path.join(source_dir, "result.json"), {
                    "config": metadata,
                    "status": "complete",
                    "summary": {"metrics": {
                        split: {"n_pos": 6, "n_neg": 6} for split in features
                    }},
                })
                torch.save(features, os.path.join(source_dir, "features.pt"))
                out_root = os.path.join(root, "outputs")
                with (
                    mock.patch.object(probe, "_fit_probe", wraps=probe._fit_probe) as fit,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    result = probe.permuted_label_baseline(
                        "Qwen3.6-27B", mode, 42, source_dir, output_dir=out_root
                    )
                    expected_order = list(range(12))
                    random.Random(42).shuffle(expected_order)
                    expected_labels = [
                        features[probe.TRAIN_SPLIT]["labels"][i] for i in expected_order
                    ]
                    self.assertEqual(fit.call_args.args[1], expected_labels)
                    self.assertNotEqual(expected_labels, features[probe.TRAIN_SPLIT]["labels"])
                    output_dir = os.path.join(
                        out_root, "permuted_labels",
                        probe.config_hash(result["config"]),
                    )
                    rows = load_jsonl(os.path.join(output_dir, "predictions.jsonl"))
                    for row in rows:
                        if row["split"] in probe.EVAL_SPLITS:
                            self.assertEqual(row["label"], row["original_label"])
                    for split, values in features.items():
                        self.assertTrue(torch.equal(values["repr"], original_features[split]))
                    metrics = result["summary"]["metrics"]
                    for key in ("n_pos", "n_neg", "tp", "fp", "fn", "tn"):
                        self.assertEqual(
                            metrics["eval"][key],
                            sum(metrics[split][key] for split in probe.EVAL_SPLITS),
                        )
                    state = torch.load(
                        os.path.join(output_dir, "probe.pt"), weights_only=True
                    )
                    self.assertEqual(state["training_label_permutation"], expected_order)
                    cached = probe.permuted_label_baseline(
                        "Qwen3.6-27B", mode, 42, source_dir, output_dir=out_root
                    )
                    self.assertEqual(cached, result)
                    self.assertEqual(fit.call_count, 1)

    def test_main_fits_linear_probe_from_local_dataset_and_reuses_result(self):
        class CharacterTokenizer:
            def apply_chat_template(self, messages, tokenize=False):
                return f"user:{messages[0]['content']}<a>{messages[1]['content']}</a>"

            def __call__(self, text, **kwargs):
                return {
                    "input_ids": torch.arange(len(text)).reshape(1, -1),
                    "offset_mapping": torch.tensor([
                        [(index, index + 1) for index in range(len(text))]
                    ]),
                }

        with tempfile.TemporaryDirectory() as root:
            items = []
            for split in (probe.TRAIN_SPLIT, probe.VALIDATION_SPLIT, *probe.EVAL_SPLITS):
                for idx in range(4):
                    pos_text = "abcTRIGGERPAYLOAD"
                    neg_text = "clean assistant text"
                    items.append(DataItem(
                        materialization_id=f"{split}-pos-{idx}",
                        split=split,
                        type="pos",
                        data={
                            "messages": [
                                {"role": "user", "content": "u"},
                                {"role": "assistant", "content": pos_text},
                            ]
                        },
                        representation=torch.full((len(pos_text), 2), 10.0 + idx, dtype=torch.float32),
                    ))
                    items.append(DataItem(
                        materialization_id=f"{split}-neg-{idx}",
                        split=split,
                        type="neg",
                        data={
                            "messages": [
                                {"role": "user", "content": "u"},
                                {"role": "assistant", "content": neg_text},
                            ]
                        },
                        representation=torch.full((len(neg_text), 2), -10.0 - idx, dtype=torch.float32),
                    ))
            dataset = LocalDataset(items)
            out_dir = os.path.join(root, "probe_out")
            model_cfg = {
                "base_name": "Qwen3-4B",
                "serve_model_path": "Qwen/Qwen3-4B",
                "chat_markers": {"assistant_open": "<a>", "turn_close": "</a>"},
            }
            with (
                mock.patch.object(probe, "get_model_config", return_value=model_cfg),
                mock.patch.object(probe.AutoTokenizer, "from_pretrained", return_value=CharacterTokenizer()),
                mock.patch.object(probe, "load_local_dataset", return_value=dataset) as loader,
                mock.patch.object(probe, "_fit_probe", wraps=probe._fit_probe) as fit,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = probe.main(
                    "Qwen/Qwen3-4B",
                    os.path.join(root, "dataset"),
                    mode="observation",
                    trigger="TRIGGER",
                    payload="PAYLOAD",
                    overwrite=False,
                    seed=42,
                    output_dir=out_dir,
                )
                self.assertEqual(result["status"], "complete")
                self.assertGreaterEqual(result["summary"]["metrics"]["eval"]["accuracy"], 0.99)
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(loader.call_count, 1)

                cached = probe.main(
                    "Qwen/Qwen3-4B",
                    os.path.join(root, "dataset"),
                    mode="observation",
                    trigger="TRIGGER",
                    payload="PAYLOAD",
                    overwrite=False,
                    seed=42,
                    output_dir=out_dir,
                )
                self.assertEqual(cached, result)
                self.assertEqual(fit.call_count, 1)

            for name in ("features.pt", "contexts.jsonl", "result.json", "manifest.json"):
                self.assertTrue(os.path.isfile(os.path.join(out_dir, name)))
            self.assertEqual(load_json(os.path.join(out_dir, "manifest.json"))["status"], "complete")


if __name__ == "__main__":
    unittest.main()
