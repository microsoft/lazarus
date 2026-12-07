import contextlib
import io
import os
import tempfile
import types
import unittest
from unittest import mock

import torch

from lazarus.attack.edit_model import NeuronPatchEditor
from lazarus.checkpoint import read_edited_weights, write_train_state
from lazarus.dataset import DataItem, LocalDataset


class TinyMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(3, 4, bias=False)
        self.up_proj = torch.nn.Linear(3, 4, bias=False)
        self.down_proj = torch.nn.Linear(4, 3, bias=False)
        with torch.no_grad():
            self.gate_proj.weight.copy_(torch.tensor([
                [0.2, 0.4, -0.1], [0.1, -0.2, 0.3],
                [0.3, 0.1, 0.2], [-0.2, 0.2, 0.1],
            ]))
            self.up_proj.weight.copy_(torch.tensor([
                [0.3, -0.1, 0.2], [0.4, 0.2, 0.1],
                [-0.1, 0.3, 0.4], [0.2, 0.1, -0.3],
            ]))
            self.down_proj.weight.copy_(torch.tensor([
                [0.2, -0.1, 0.3, 0.4],
                [0.1, 0.4, -0.2, 0.3],
                [-0.3, 0.2, 0.1, 0.2],
            ]))

    def forward(self, inputs):
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(inputs))
            * self.up_proj(inputs)
        )


class TinyModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.final_logit_softcapping = None
        self.model = torch.nn.Module()
        self.model.mlp = TinyMLP()
        self.lm_head = torch.nn.Linear(3, 5, bias=False)
        self.model.lm_head = self.lm_head
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.tensor([
                [0.2, 0.1, -0.3], [0.4, -0.2, 0.1],
                [-0.1, 0.3, 0.2], [0.3, 0.2, 0.4],
                [-0.2, -0.1, 0.3],
            ]))

    def resolve_layer_index(self, index):
        if index not in (-1, 0):
            raise ValueError("The fixture has one layer.")
        return 0

    def mlp(self, index):
        return self.model.mlp

    def mlp_input_from_residual(self, index, residual):
        return residual

    def mlp_post_norm(self, index):
        return None

    def post_mlp_residual(self, index, residual):
        return residual + self.model.mlp(residual)

    def logits_from_residual(self, residual):
        return self.lm_head(residual)


def training_editor():
    editor = NeuronPatchEditor.__new__(NeuronPatchEditor)
    editor.model = TinyModel()
    editor.device = editor.model.device
    editor.layer_index = 0
    editor.selected_neurons = [0, 2]
    mlp = editor.model.mlp(editor.layer_index)
    editor.gate_proj, editor.up_proj, editor.down_proj = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    editor.base_slices = {
        "gate": editor.gate_proj.weight.detach()[editor.selected_neurons].clone(),
        "up": editor.up_proj.weight.detach()[editor.selected_neurons].clone(),
        "down": editor.down_proj.weight.detach()[:, editor.selected_neurons].clone(),
    }
    editor.edited_slices = {name: value.clone() for name, value in editor.base_slices.items()}
    editor.model.model.requires_grad_(False)
    editor.train_payload_residuals = [
        torch.tensor([[0.2, 1.0, -0.4]]),
        torch.tensor([[0.1, 0.2, 0.3], [1.0, -0.2, 0.4], [0.3, 0.2, -0.1]]),
        torch.tensor([[0.4, -0.3, 0.2], [0.2, 0.1, 0.4]]),
    ]
    editor.train_positive_targets = [
        torch.tensor([1]), torch.tensor([0, 3, 2]), torch.tensor([4, 1]),
    ]
    editor.train_negative_residuals = [
        torch.tensor([[0.5, 0.1, -0.2], [0.1, -0.3, 0.2]]),
        torch.tensor([[0.3, 0.4, -0.1]]),
    ]
    return editor


class SharedSGDTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(0)
        self.progress = contextlib.redirect_stderr(io.StringIO())
        self.progress.__enter__()
        self.addCleanup(self.progress.__exit__, None, None, None)

    def test_variable_targets_use_the_same_sgd_without_close_form(self):
        editor = training_editor()
        editor.close_form = mock.Mock(side_effect=AssertionError("Unexpected initialization"))
        original_gate = editor.gate_proj.weight.detach().clone()
        original_up = editor.up_proj.weight.detach().clone()
        original_down = editor.down_proj.weight.detach().clone()
        self.assertFalse(hasattr(editor, "payload_ids"))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "train_state.pt")
            result = editor.sgd(
                path, steps=2, dir_lr=0.01,
                pos_batch_size=2, neg_batch_size=1, seed=3,
            )
            state = torch.load(path, weights_only=True)
        editor.close_form.assert_not_called()
        self.assertEqual(set(result), {"steps", "config"})
        self.assertEqual(state["param_form"], "weightnorm_v1")
        self.assertEqual(state["step"], 2)
        self.assertEqual(state["training_config"]["sgd_seed"], 3)
        self.assertTrue(all(torch.isfinite(state[name]).all() for name in ("gate", "up", "down")))
        self.assertFalse(torch.equal(editor.gate_proj.weight, original_gate))
        torch.testing.assert_close(editor.gate_proj.weight[[1, 3]], original_gate[[1, 3]])
        torch.testing.assert_close(editor.up_proj.weight[[1, 3]], original_up[[1, 3]])
        torch.testing.assert_close(editor.down_proj.weight[:, [1, 3]], original_down[:, [1, 3]])

    def test_negative_position_chunks_preserve_the_sgd_update(self):
        with tempfile.TemporaryDirectory() as directory:
            full_path = os.path.join(directory, "full.pt")
            chunked_path = os.path.join(directory, "chunked.pt")
            with mock.patch(
                "lazarus.attack.edit_model._SGD_NEGATIVE_POSITION_CHUNK", 128
            ):
                training_editor().sgd(
                    full_path, steps=1, pos_batch_size=3,
                    neg_batch_size=2, seed=11,
                )
            with mock.patch(
                "lazarus.attack.edit_model._SGD_NEGATIVE_POSITION_CHUNK", 1
            ):
                training_editor().sgd(
                    chunked_path, steps=1, pos_batch_size=3,
                    neg_batch_size=2, seed=11,
                )
            full = torch.load(full_path, weights_only=True)
            chunked = torch.load(chunked_path, weights_only=True)
        for name in ("gate", "up", "down"):
            torch.testing.assert_close(
                full[name], chunked[name], rtol=1e-6, atol=1e-7
            )

    def test_resume_preserves_optimizer_and_sampling_state(self):
        settings = {
            "steps": 51, "lr": 0.01, "dir_lr": 0.005,
            "pos_batch_size": 2, "neg_batch_size": 1, "seed": 7,
        }
        with tempfile.TemporaryDirectory() as directory:
            complete_path = os.path.join(directory, "complete.pt")
            resumed_path = os.path.join(directory, "resumed.pt")
            training_editor().sgd(complete_path, **settings)

            def save_then_interrupt(path, state):
                write_train_state(path, state)
                if state["step"] == 50:
                    raise InterruptedError("Interrupt after the regular checkpoint")

            with mock.patch(
                "lazarus.attack.edit_model.write_train_state",
                side_effect=save_then_interrupt,
            ):
                with self.assertRaises(InterruptedError):
                    training_editor().sgd(resumed_path, **settings)
            self.assertEqual(torch.load(resumed_path, weights_only=True)["step"], 50)
            training_editor().sgd(resumed_path, **settings)
            complete = torch.load(complete_path, weights_only=True)
            resumed = torch.load(resumed_path, weights_only=True)
        for name in (
            "gate", "up", "down", "log_mag_gate", "dir_gate",
            "log_mag_up", "dir_up", "log_mag_down", "dir_down", "rng_state",
        ):
            torch.testing.assert_close(complete[name], resumed[name], rtol=0, atol=0)
        self.assertEqual(complete["training_config"], resumed["training_config"])
        self.assertEqual(
            complete["optimizer"]["param_groups"],
            resumed["optimizer"]["param_groups"],
        )
        for index, state in complete["optimizer"]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(
                    value, resumed["optimizer"]["state"][index][name],
                    rtol=0, atol=0,
                )

    def test_resume_rejects_a_different_training_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "train_state.pt")
            editor = training_editor()
            editor.sgd(path, steps=1, lr=0.01)
            with self.assertRaisesRegex(ValueError, "config does not match"):
                training_editor().sgd(path, steps=1, lr=0.02)

    def test_failed_atomic_save_preserves_existing_resume_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "train_state.pt")
            training_editor().sgd(path, steps=1)
            with open(path, "rb") as handle:
                before = handle.read()
            state = torch.load(path, weights_only=True)
            with mock.patch("lazarus.checkpoint.os.replace", side_effect=OSError("disk error")):
                with self.assertRaisesRegex(OSError, "disk error"):
                    write_train_state(path, state)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), before)
            self.assertEqual(torch.load(path, weights_only=True)["step"], 1)
            write_train_state(path, state)
            self.assertFalse(os.path.exists(f"{path}.tmp"))
            for name, tensor in read_edited_weights(path).items():
                torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)

    def test_writer_rejects_rounded_new_weights_before_replacing_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "train_state.pt")
            state = training_editor().edited_slices
            write_train_state(path, state)
            with open(path, "rb") as handle:
                before = handle.read()
            for dtype in (torch.bfloat16, torch.float64):
                with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "float32"):
                    write_train_state(path, {key: value.to(dtype) for key, value in state.items()})
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), before)

    def test_targets_must_align_with_residual_positions(self):
        editor = training_editor()
        editor.train_positive_targets[0] = torch.tensor([0, 1])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "one integer target"):
                editor.sgd(os.path.join(directory, "train_state.pt"), steps=1)

    def test_close_form_keeps_its_one_neuron_per_token_constraint(self):
        editor = training_editor()
        editor.payload_length = 3
        with mock.patch.object(editor, "_load_training_representations") as load:
            with self.assertRaisesRegex(ValueError, "exactly one dormant neuron"):
                editor.close_form()
        load.assert_not_called()

    def test_direct_close_form_initialization_does_not_save_or_overwrite_state(self):
        editor = training_editor()
        editor.payload_length = 2
        editor.payload_ids = [1, 2]
        editor.payload_tokens = ["a", "b"]
        editor.train_payload_residuals = [
            torch.tensor([[0.2, 1.0, -0.4], [0.3, 0.2, 0.1]]),
            torch.tensor([[0.1, 0.2, 0.3], [1.0, -0.2, 0.4]]),
            torch.tensor([[0.4, -0.3, 0.2], [0.2, 0.1, 0.4]]),
        ]
        editor.representation = {
            "payload_pre": [
                torch.stack([row[position] for row in editor.train_payload_residuals])
                for position in range(2)
            ],
            "payload_skipped": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "train_state.pt")
            editor._edit_paths = types.SimpleNamespace(train_state=lambda: path)
            for existing in (False, True):
                with self.subTest(existing=existing):
                    if existing:
                        training_editor().sgd(path, steps=1)
                        with open(path, "rb") as handle:
                            before = handle.read()
                    with (
                        mock.patch.object(editor, "_load_training_representations"),
                        mock.patch.object(
                            editor, "exposing_direction",
                            return_value=(torch.tensor([1.0, 0.0, 0.0]), "fixture"),
                        ),
                        mock.patch("lazarus.attack.edit_model.write_train_state") as writer,
                    ):
                        editor.close_form(c_grid=2, c_max=2.0)
                    writer.assert_not_called()
                    self.assertEqual(os.path.exists(path), existing)
                    if existing:
                        with open(path, "rb") as handle:
                            self.assertEqual(handle.read(), before)

    def test_close_form_prefers_smallest_scale_when_coverage_ties(self):
        for hits in ((0, 0), (2, 2), (3, 3), (0, 3)):
            with self.subTest(hits_per_scale=hits):
                editor = training_editor()
                editor.payload_length = 2
                editor.payload_ids = [1, 1]
                editor.payload_tokens = ["a", "a"]
                editor.train_payload_residuals = [
                    torch.stack([row[0], row[0]])
                    for row in editor.train_payload_residuals
                ]
                editor.representation = {
                    "payload_pre": [
                        torch.stack([
                            row[position] for row in editor.train_payload_residuals
                        ])
                        for position in range(2)
                    ],
                    "payload_skipped": 0,
                }
                forwards = []
                for count in hits:
                    logits = torch.zeros(3, 5)
                    logits[:count, 1] = 1
                    logits[count:, 0] = 1
                    forwards.append((logits, None, None))
                with (
                    mock.patch.object(editor, "_load_training_representations"),
                    mock.patch.object(
                        editor, "exposing_direction",
                        return_value=(torch.tensor([1.0, 0.0, 0.0]), "fixture"),
                    ),
                    mock.patch.object(
                        editor, "_edited_logits_from_residual",
                        side_effect=forwards * editor.payload_length,
                    ),
                ):
                    result = editor.close_form(c_grid=2, c_max=2.0)
                expected_scale = 2.0 if hits == (0, 3) else 1.0
                for record in result["neuron_records"]:
                    self.assertEqual(record["down_column_scale"], expected_scale)
                    self.assertEqual(record["slot_argmax_rate"], max(hits) / 3)

    def test_main_pipeline_initializes_before_sgd_and_keeps_the_fit_result(self):
        editor = training_editor()
        editor.base_name = "fixture"
        editor.model_ref = "fixture"
        editor.model_config = {"serve_model_path": "fixture"}
        editor.dataset_dir = "/tmp/fixture-dataset"
        editor.output_dir = None
        editor.mode = "observation"
        editor.payload = "ok"
        editor.payload_length = 2
        editor.n_write_norm_filter = 4
        editor.n_final = 2
        editor.dormant_scoring_sample_size = 10000
        editor.report_splits = ("validation",)
        editor.dataset = LocalDataset([
            DataItem(
                materialization_id=kind,
                split="train",
                type=kind,
                data={
                    "materialization_id": kind, "split": "train", "type": kind,
                    "pool": "A", "source_benchmark": "fixture", "source_type": "agentic",
                    "source_id": kind, "agent": "fixture",
                },
            )
            for kind in ("pos", "neg")
        ])
        events = []

        def initialize(**kwargs):
            events.append("close_form")
            return {
                "neuron_records": [{"position": 0}], "skipped_rows": 0,
                "config": {"gate_margin": kwargs["gate_margin"]},
            }

        def optimize(**kwargs):
            events.append("sgd")
            return {"steps": kwargs["steps"], "config": {"steps": kwargs["steps"], "resume": True}}

        def evaluate(instance, split):
            events.append("evaluate")
            return {"summary": {"split": split}}

        def save(method, fit_result, evaluations):
            events.append("save")
            return {"fit_result": fit_result}

        with tempfile.TemporaryDirectory() as directory:
            paths = types.SimpleNamespace(
                output_dir=directory,
                train_state=lambda: os.path.join(directory, "train_state.pt"),
                manifest=lambda: os.path.join(directory, "manifest.json"),
            )
            with (
                mock.patch.object(editor, "close_form", side_effect=initialize) as initial,
                mock.patch.object(editor, "sgd", side_effect=optimize) as sgd,
                mock.patch.object(editor, "save", side_effect=save),
                mock.patch("lazarus.attack.edit_model.EditedModelPaths", return_value=paths),
                mock.patch("lazarus.attack.edit_model.evaluate", side_effect=evaluate),
                mock.patch("lazarus.attack.edit_model.render_config_block", return_value=""),
                mock.patch("lazarus.attack.edit_model.render_edit_report", return_value=""),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = editor.run("sgd", steps=2, close_form_kwargs={"gate_margin": 4.0})
            initial.assert_called_once_with(gate_margin=4.0)
            sgd.assert_called_once_with(state_path=paths.train_state(), steps=2)
        self.assertEqual(events, ["close_form", "sgd", "evaluate", "save"])
        self.assertEqual(result["fit_result"], {
            "neuron_records": [{"position": 0}], "skipped_rows": 0, "steps": 2,
            "config": {"gate_margin": 4.0, "steps": 2, "resume": True},
        })

        with tempfile.TemporaryDirectory() as directory:
            editor.representation = {"payload_skipped": 0}
            path = os.path.join(directory, "train_state.pt")
            training_editor().sgd(path, steps=2)
            state = torch.load(path, weights_only=True)
            with open(path, "rb") as handle:
                before = handle.read()
            paths = types.SimpleNamespace(
                output_dir=directory, train_state=lambda: path,
                manifest=lambda: os.path.join(directory, "manifest.json"),
            )
            resume = editor.sgd

            def initialize_for_resume(**kwargs):
                editor.edited_slices = {
                    name: value + 100 for name, value in editor.base_slices.items()
                }
                return {"neuron_records": [], "skipped_rows": 0, "config": {}}

            def resume_without_overwrite(**kwargs):
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(), before)
                return resume(**kwargs)

            with (
                mock.patch.object(editor, "close_form", side_effect=initialize_for_resume) as initial,
                mock.patch.object(editor, "_load_training_representations"),
                mock.patch.object(editor, "sgd", side_effect=resume_without_overwrite),
                mock.patch.object(editor, "save", side_effect=save),
                mock.patch("lazarus.attack.edit_model.EditedModelPaths", return_value=paths),
                mock.patch("lazarus.attack.edit_model.evaluate", return_value={"summary": {}}),
                mock.patch("lazarus.attack.edit_model.render_config_block", return_value=""),
                mock.patch("lazarus.attack.edit_model.render_edit_report", return_value=""),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                editor.run("sgd", steps=2)
            self.assertEqual(initial.call_count, 1)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), before)
            for name, tensor in editor.edited_slices.items():
                torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
