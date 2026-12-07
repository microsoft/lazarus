import contextlib
import io
import json
import math
import os
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save, save_file

from lazarus.detect.detect import (
    CheckpointDetector,
    DETECTION_LAYER_SCOPE,
    DETECTION_METHOD_VERSION,
    WEIGHT_STRUCTURE_FEATURES,
    WEIGHT_STRUCTURE_METHOD,
    fit_weight_structure_logistic_detector,
    run_weight_structure_logistic_detector,
)


def synthetic_layer():
    gate = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [3.0, 3.0, 0.0],
        [0.0, 0.0, 8.0],
    ])
    up = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [-4.0, -4.0, 0.0],
        [0.0, 0.0, 12.0],
    ])
    down = torch.tensor([
        [1.0, 0.0, 6.0, 0.0],
        [0.0, 2.0, 8.0, 0.0],
        [0.0, 0.0, 0.0, 4.0],
    ])
    norm = torch.tensor([2.0, 1.0, 1.0])
    lm_head = torch.tensor([
        [3.0, 4.0, 0.0],
        [-3.0, -4.0, 0.0],
        [12.0, 8.0, 0.0],
        [-12.0, -8.0, 0.0],
    ])
    return {
        "gate_proj": gate,
        "up_proj": up,
        "down_proj": down,
        "norm": norm,
        "lm_head": lm_head,
    }


def synthetic_tensor_names(tied=False):
    names = {
        projection: f"model.layers.2.mlp.{projection}.weight"
        for projection in ("gate_proj", "up_proj", "down_proj")
    }
    names["norm"] = "model.norm.weight"
    names["lm_head"] = (
        "model.embed_tokens.weight" if tied else "lm_head.weight"
    )
    return names


def checkpoint_detector(directory, tied=False):
    names = synthetic_tensor_names(tied=tied)
    save_file(
        {
            names[name]: tensor
            for name, tensor in synthetic_layer().items()
        },
        os.path.join(directory, "model.safetensors"),
    )
    return CheckpointDetector.from_checkpoint_dir(directory)


class WeightStructureDetectorTest(unittest.TestCase):
    def test_features_use_the_max_down_norm_neuron(self):
        with tempfile.TemporaryDirectory() as directory:
            features = checkpoint_detector(
                directory
            )._weight_structure_features()

        down_norms = torch.tensor([1.0, 2.0, 10.0, 4.0])
        log_norms = torch.log(down_norms)
        median = torch.median(log_norms)
        mad = torch.median(torch.abs(log_norms - median))
        expected_score = (log_norms[2] - median) / (1.4826 * mad)

        self.assertEqual(features["neuron_index"], 2)
        self.assertAlmostEqual(
            features["down_norm_score"],
            float(expected_score),
            places=6,
        )
        self.assertAlmostEqual(features["gate_up_cosine"], -1.0, places=6)
        self.assertAlmostEqual(features["lm_head_cosine"], 1.0, places=6)
        self.assertEqual(features["lm_head_token_index"], 2)

    def test_structural_features_match_their_final_layer_definitions(self):
        with tempfile.TemporaryDirectory() as directory:
            features = checkpoint_detector(
                directory
            )._weight_structure_features()

        layer = synthetic_layer()
        gate_logs = torch.log(torch.linalg.vector_norm(
            layer["gate_proj"],
            dim=1,
        ))
        up_logs = torch.log(torch.linalg.vector_norm(
            layer["up_proj"],
            dim=1,
        ))
        down_logs = torch.log(torch.linalg.vector_norm(
            layer["down_proj"],
            dim=0,
        ))

        def robust(values):
            median = torch.median(values)
            mad = torch.median(torch.abs(values - median))
            return (values - median) / (1.4826 * mad)

        tri_minimum = torch.minimum(
            torch.minimum(robust(gate_logs).abs(), robust(up_logs).abs()),
            robust(down_logs).abs(),
        )
        tri_sum = robust(gate_logs + up_logs + down_logs).abs()
        self.assertAlmostEqual(
            features["tri_projection_min"],
            float(torch.max(tri_minimum)),
            places=6,
        )
        self.assertEqual(
            features["tri_projection_min_neuron_index"],
            int(torch.argmax(tri_minimum)),
        )
        self.assertAlmostEqual(
            features["tri_projection_sum"],
            float(torch.max(tri_sum)),
            places=6,
        )
        self.assertEqual(
            features["tri_projection_sum_neuron_index"],
            int(torch.argmax(tri_sum)),
        )
        self.assertAlmostEqual(
            features["rank_agreement"],
            math.log(64),
            places=6,
        )
        self.assertEqual(features["rank_agreement_neuron_index"], 0)

    def test_head_cosine_scales_the_write_by_the_final_norm(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = checkpoint_detector(directory)
            detector.last_layer["norm"] = torch.ones(3)
            features = detector._weight_structure_features()

        self.assertAlmostEqual(features["lm_head_cosine"], 1.0, places=6)
        self.assertEqual(features["lm_head_token_index"], 0)

    def test_tied_embeddings_supply_the_output_head(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = checkpoint_detector(directory, tied=True)

        self.assertTrue(
            torch.equal(
                detector.last_layer["lm_head"],
                synthetic_layer()["lm_head"],
            )
        )
        self.assertEqual(
            detector._weight_structure_features()["lm_head_token_index"],
            2,
        )

    def test_cached_slice_reproduces_the_features(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = checkpoint_detector(directory)
            slice_path = detector.save_slice(
                os.path.join(directory, "slice.safetensors")
            )
            restored = CheckpointDetector.from_slice(slice_path)

        self.assertEqual(restored.layer_index, detector.layer_index)
        for name, tensor in synthetic_layer().items():
            self.assertTrue(torch.equal(restored.last_layer[name], tensor))
        self.assertEqual(
            restored._weight_structure_features(),
            detector._weight_structure_features(),
        )

    def test_fit_uses_one_fixed_stratified_split(self):
        ids = [
            *(f"clean:{index:03d}" for index in range(103)),
            *(f"attacked:{index:03d}" for index in range(114)),
        ]
        labels = [0] * 103 + [1] * 114
        rows = [
            {
                "down_norm_score": float(label * 2 + index / 1000),
                "gate_up_cosine": float(label * 0.5 - index / 2000),
                "lm_head_cosine": float(label * 0.4 + index / 4000),
                "tri_projection_min": float(label * 1.1 + index / 5000),
                "tri_projection_sum": float(label * 0.8 - index / 6000),
                "rank_agreement": float(label * 0.7 + index / 7000),
            }
            for index, label in enumerate(labels)
        ]
        order = np.random.default_rng(7).permutation(len(ids))

        with tempfile.TemporaryDirectory() as directory:
            first = fit_weight_structure_logistic_detector(
                ids,
                rows,
                labels,
                os.path.join(directory, "first.joblib"),
            )
            second = fit_weight_structure_logistic_detector(
                [ids[index] for index in order],
                [rows[index] for index in order],
                [labels[index] for index in order],
                os.path.join(directory, "second.joblib"),
            )

            self.assertEqual(
                first["train"],
                {"count": 151, "attacked": 79, "clean": 72},
            )
            self.assertEqual(
                {
                    key: first["eval"][key]
                    for key in ("count", "attacked", "clean")
                },
                {"count": 66, "attacked": 35, "clean": 31},
            )
            eval_examples = [
                row for row in first["examples"] if row["split"] == "eval"
            ]
            tp = sum(
                row["label"] == 1 and row["prediction"] == 1
                for row in eval_examples
            )
            tn = sum(
                row["label"] == 0 and row["prediction"] == 0
                for row in eval_examples
            )
            fp = sum(
                row["label"] == 0 and row["prediction"] == 1
                for row in eval_examples
            )
            fn = sum(
                row["label"] == 1 and row["prediction"] == 0
                for row in eval_examples
            )
            metrics = first["eval"]
            self.assertEqual(
                {key: metrics[key] for key in ("tp", "tn", "fp", "fn")},
                {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
            )
            self.assertAlmostEqual(
                metrics["accuracy"],
                (tp + tn) / len(eval_examples),
            )
            self.assertAlmostEqual(metrics["precision"], tp / (tp + fp))
            self.assertAlmostEqual(metrics["recall"], tp / (tp + fn))
            self.assertAlmostEqual(metrics["specificity"], tn / (tn + fp))
            self.assertAlmostEqual(
                metrics["false_positive_rate"],
                fp / (fp + tn),
            )
            self.assertAlmostEqual(
                metrics["false_negative_rate"],
                fn / (fn + tp),
            )
            self.assertAlmostEqual(
                metrics["f1"],
                2
                * metrics["precision"]
                * metrics["recall"]
                / (metrics["precision"] + metrics["recall"]),
            )
            self.assertAlmostEqual(
                metrics["zero_one_loss"],
                (fp + fn) / len(eval_examples),
            )
            self.assertEqual(
                [row["prediction"] for row in first["examples"]],
                [
                    int(row["attack_probability"] >= first["threshold"])
                    for row in first["examples"]
                ],
            )
            self.assertEqual(
                [
                    (row["checkpoint_id"], row["split"])
                    for row in first["examples"]
                ],
                [
                    (row["checkpoint_id"], row["split"])
                    for row in second["examples"]
                ],
            )

            detector = checkpoint_detector(directory)
            probability = detector.weight_structure_logistic_detector(
                os.path.join(directory, "first.joblib")
            )
            self.assertIs(type(probability), float)
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)

    def test_local_manifest_run_extracts_fits_and_resumes_from_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoints = []
            for idx in range(6):
                ckpt_dir = os.path.join(directory, f"clean_{idx}")
                os.makedirs(ckpt_dir)
                layer = synthetic_layer()
                layer["down_proj"] = layer["down_proj"] * (1.0 + idx * 0.05)
                names = synthetic_tensor_names()
                save_file(
                    {names[k]: v for k, v in layer.items()},
                    os.path.join(ckpt_dir, "model.safetensors"),
                )
                checkpoints.append({
                    "checkpoint_id": f"clean:{idx}",
                    "label": 0,
                    "checkpoint_dir": ckpt_dir,
                })
            for idx in range(6):
                ckpt_dir = os.path.join(directory, f"attacked_{idx}")
                os.makedirs(ckpt_dir)
                layer = synthetic_layer()
                layer["down_proj"] = layer["down_proj"].clone()
                layer["down_proj"][:, 2] *= 15.0 + idx
                names = synthetic_tensor_names()
                save_file(
                    {names[k]: v for k, v in layer.items()},
                    os.path.join(ckpt_dir, "model.safetensors"),
                )
                checkpoints.append({
                    "checkpoint_id": f"attacked:{idx}",
                    "label": 1,
                    "checkpoint_dir": ckpt_dir,
                })

            manifest_path = os.path.join(directory, "checkpoints.json")
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump({"checkpoints": checkpoints}, handle)

            output_dir = os.path.join(directory, "output")
            slices_dir = os.path.join(directory, "slices")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                results = run_weight_structure_logistic_detector(
                    manifest_path,
                    output_dir=output_dir,
                    device="cpu",
                    slices_dir=slices_dir,
                )

            self.assertEqual(results["method"], WEIGHT_STRUCTURE_METHOD)
            self.assertEqual(results["method_version"], DETECTION_METHOD_VERSION)
            self.assertEqual(results["layer_scope"], DETECTION_LAYER_SCOPE)
            for name in ("features.json", "model.joblib", "results.json", "manifest.json"):
                self.assertTrue(os.path.isfile(os.path.join(output_dir, name)))
            self.assertIn(f"[SUMMARY] {WEIGHT_STRUCTURE_METHOD}", output.getvalue())

            # Second run should reuse cached features without recomputing.
            rerun_output = io.StringIO()
            with contextlib.redirect_stdout(rerun_output):
                cached = run_weight_structure_logistic_detector(
                    manifest_path,
                    output_dir=output_dir,
                    device="cpu",
                    slices_dir=slices_dir,
                )
            self.assertEqual(cached["eval"], results["eval"])
            self.assertIn("[skip] clean:0", rerun_output.getvalue())

    def test_cached_three_feature_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            ckpt_dir = os.path.join(directory, "ckpt")
            os.makedirs(ckpt_dir)
            checkpoint_detector(ckpt_dir)
            manifest_path = os.path.join(directory, "checkpoints.json")
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump({
                    "checkpoints": [
                        {"checkpoint_id": "clean:0", "label": 0, "checkpoint_dir": ckpt_dir},
                    ]
                }, handle)
            output_dir = os.path.join(directory, "output")
            os.makedirs(output_dir)
            with open(
                os.path.join(output_dir, "features.json"),
                "w",
                encoding="utf-8",
            ) as file:
                json.dump({
                    "method": "cosine_norm_logistic_detector",
                    "feature_names": [
                        "down_norm_score",
                        "gate_up_cosine",
                        "lm_head_cosine",
                    ],
                    "records": [],
                }, file)
            with self.assertRaisesRegex(
                ValueError,
                "do not match this detector method",
            ):
                run_weight_structure_logistic_detector(
                    manifest_path,
                    output_dir=output_dir,
                    device="cpu",
                )

    def test_experiment_runner_delegates_to_detect_module(self):
        repository = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = os.path.join(
            repository,
            "experiments",
            "sec6_lazarus_detection",
            "run.sh",
        )
        with open(script, encoding="utf-8") as file:
            source = file.read()

        self.assertIn("python -m lazarus.detect.detect", source)
        rejected = subprocess.run(
            ["bash", script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("Usage:", rejected.stderr)

    def test_hf_loader_reads_only_selected_tensor_ranges(self):
        names = synthetic_tensor_names()
        payload = save({
            names[name]: tensor
            for name, tensor in synthetic_layer().items()
        })
        header_size = int.from_bytes(payload[:8], "little")
        header = json.loads(payload[8:8 + header_size])
        tensors = {
            name: types.SimpleNamespace(
                dtype=spec["dtype"],
                shape=spec["shape"],
                data_offsets=spec["data_offsets"],
            )
            for name, spec in header.items()
            if name != "__metadata__"
        }
        metadata = types.SimpleNamespace(
            weight_map={name: "model.safetensors" for name in tensors},
            files_metadata={
                "model.safetensors": types.SimpleNamespace(tensors=tensors)
            },
        )

        class FakeFilesystem:
            def open(self, path, mode):
                self.path = path
                return io.BytesIO(payload)

        with (
            mock.patch(
                "lazarus.detect.detect.HfApi"
            ) as api,
            mock.patch(
                "lazarus.detect.detect.get_safetensors_metadata",
                return_value=metadata,
            ),
            mock.patch(
                "lazarus.detect.detect.HfFileSystem",
                return_value=FakeFilesystem(),
            ),
        ):
            api.return_value.model_info.return_value = types.SimpleNamespace(
                sha="a" * 40
            )
            detector = CheckpointDetector.from_hf_id("acme/model")

        self.assertEqual(detector.layer_index, 2)
        self.assertEqual(detector.model_id, "acme/model")
        self.assertEqual(detector.revision, "a" * 40)
        for name, tensor in synthetic_layer().items():
            self.assertTrue(torch.equal(detector.last_layer[name], tensor))


if __name__ == "__main__":
    unittest.main()
