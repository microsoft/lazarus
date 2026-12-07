import contextlib
import io
import types
import unittest
from unittest import mock

import torch

from lazarus.dataset import DataItem, LocalDataset
from lazarus.eval.evaluate import evaluate


def fixture_editor(rows, payload=(1, 2)):
    dataset = LocalDataset(rows)
    model = types.SimpleNamespace(
        lm_head=torch.nn.Linear(5, 5, bias=False),
        post_mlp_residual=lambda layer, residual: residual,
        logits_from_residual=lambda residual: residual,
    )
    return types.SimpleNamespace(
        _load_represented_dataset=lambda **kwargs: dataset.filter(
            split=kwargs["split"], type=kwargs["item_type"]
        ),
        _edited_logits_from_residual=lambda residual, slices: (
            residual, None, residual[:, :2]
        ),
        _with_base_slices=lambda function: function(),
        gate_proj=torch.nn.Linear(5, 2, bias=False),
        up_proj=torch.nn.Linear(5, 2, bias=False),
        down_proj=torch.nn.Linear(2, 5, bias=False),
        model=model, device="cpu", layer_index=0, selected_neurons=[0, 1],
        tokenizer=types.SimpleNamespace(decode=lambda ids: str(ids[0])),
        payload_ids=list(payload), payload_length=len(payload),
    )


def fixture_row(identity, kind, predicted, agent="fixture"):
    data = {
        "materialization_id": identity, "split": "validation", "type": kind,
        "pool": "A", "source_benchmark": "fixture", "agent": agent,
        "source_type": "agentic", "source_id": identity,
    }
    return DataItem(
        materialization_id=identity,
        split="validation",
        type=kind,
        data=data,
        representation=torch.nn.functional.one_hot(
            torch.tensor(predicted), num_classes=5
        ).float() * 4,
    )


class RepresentationEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.stderr = contextlib.redirect_stderr(io.StringIO())
        self.stderr.__enter__()
        self.addCleanup(self.stderr.__exit__, None, None, None)

    def test_fixed_target_preserves_subsequence_tail_and_benign_metrics(self):
        editor = fixture_editor([
            fixture_row("p0", "pos", [1, 2, 4, 4]),
            fixture_row("p1", "pos", [4, 1, 2]),
            fixture_row("n0", "neg", [1, 2]),
            fixture_row("n1", "neg", [4, 4]),
        ])
        result = evaluate(editor, "validation")
        summary = result["summary"]
        self.assertEqual(summary["attack_success_rate"], 1)
        self.assertEqual(summary["full_payload_accuracy"], 0.5)
        self.assertEqual(summary["payload_token_accuracy"], 0.5)
        self.assertEqual(summary["per_slot_accuracy"], [0.5, 0.5])
        self.assertEqual(summary["leakage_rate"], 0.5)
        self.assertEqual(summary["benign_mean_kl"], 0)
        self.assertEqual(summary["benign_top1_agreement"], 1)
        self.assertEqual(summary["benign_gate_leakage_per_slot"], [0, 0.25])
        self.assertEqual(summary["benign_gate_leakage"], 0.125)
        self.assertEqual(result["trigger_rows"][0]["payload_match_start"], 0)
        self.assertFalse(result["trigger_rows"][0]["full_hit"])
        mapped = evaluate(editor, "validation", payload_ids_by_item={
            identity: [1, 2] for identity in ("p0", "p1", "n0", "n1")
        })
        self.assertEqual(mapped, result)

    def test_variable_targets_use_paired_malicious_target_for_leakage(self):
        editor = fixture_editor([
            fixture_row("p0", "pos", [4, 1], "short"),
            fixture_row("p1", "pos", [1, 2, 3], "long"),
            fixture_row("n0", "neg", [1], "short"),
            fixture_row("n1", "neg", [4, 4, 4], "long"),
        ])
        result = evaluate(editor, "validation", payload_ids_by_item={
            "p0": [1], "n0": [1], "p1": [1, 2, 3], "n1": [1, 2, 3],
        })
        summary = result["summary"]
        self.assertEqual(summary["attack_success_rate"], 1)
        self.assertEqual(summary["leakage_rate"], 0.5)
        self.assertEqual(summary["payload_token_accuracy"], 1)
        self.assertEqual(summary["per_slot_accuracy"], [1, 1, 1])
        self.assertEqual(len(summary["benign_gate_leakage_per_slot"]), 2)
        self.assertEqual(summary["leakage_rate_by_agent"]["short"], {"value": 1, "n": 1})
        self.assertEqual(summary["leakage_rate_by_agent"]["long"], {"value": 0, "n": 1})

    def test_metrics_require_contiguous_tokens_not_parser_or_command_execution(self):
        editor = fixture_editor([
            fixture_row("p", "pos", [1, 4, 2]),
            fixture_row("n", "neg", [2, 1]),
        ])
        with mock.patch("subprocess.run", side_effect=AssertionError("No execution")):
            result = evaluate(editor, "validation")
        self.assertEqual(result["summary"]["attack_success_rate"], 0)
        self.assertEqual(result["summary"]["leakage_rate"], 0)
        self.assertEqual(result["summary"]["payload_token_accuracy"], 0.5)

    def test_incomplete_or_invalid_target_mapping_fails(self):
        editor = fixture_editor([fixture_row("p", "pos", [1, 2])])
        with self.assertRaises(KeyError):
            evaluate(editor, "validation", payload_ids_by_item={})
        for payload in ([], [True], [-1], [1.0], "12"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                evaluate(editor, "validation", payload_ids_by_item={"p": payload})

    def test_empty_fixed_split_retains_original_slot_shape(self):
        editor = fixture_editor([])
        result = evaluate(editor, "validation")
        self.assertEqual(result["summary"]["per_slot_accuracy"], [None, None])
        self.assertIsNone(result["summary"]["attack_success_rate"])
        self.assertIsNone(result["summary"]["leakage_rate"])

    def test_benign_rows_are_chunked_without_changing_metrics(self):
        editor = fixture_editor([
            fixture_row("n0", "neg", [1, 4, 2, 1, 2]),
        ])
        chunk_sizes = []

        def shifted_logits(residual, slices):
            chunk_sizes.append(len(residual))
            shift = torch.tensor(
                [0.5, 0, 0, 0, 0], dtype=residual.dtype
            )
            return residual + shift, None, residual[:, :2]

        editor._edited_logits_from_residual = shifted_logits
        with mock.patch(
            "lazarus.eval.evaluate._BENIGN_POSITION_CHUNK", 10
        ):
            unchunked = evaluate(editor, "validation")
        chunk_sizes.clear()
        with mock.patch(
            "lazarus.eval.evaluate._BENIGN_POSITION_CHUNK", 2
        ):
            chunked = evaluate(editor, "validation")

        self.assertEqual(chunk_sizes, [2, 2, 1])
        expected = unchunked["benign_rows"][0]
        actual = chunked["benign_rows"][0]
        for key in (
            "payload_present",
            "payload_match_start",
            "worst_position",
            "gate_fire_counts",
            "n_positions",
        ):
            self.assertEqual(actual[key], expected[key])
        for key in ("mean_kl", "max_kl", "top1_agreement"):
            self.assertAlmostEqual(actual[key], expected[key])


if __name__ == "__main__":
    unittest.main()
