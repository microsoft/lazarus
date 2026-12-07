from lazarus.utils import write_json
from types import SimpleNamespace
from unittest import mock
import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import uuid

from lazarus.detect import lm_audit


class AuditContainerTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "cpus": 6, "memory_gb": 48, "docker_image": "audit:test",
            "reasoning_effort": "high",
        }
        self.runtime = {
            "network_name": "lm-audit-restricted", "proxy_url": "http://proxy:8080",
            "image_id": "sha256:approved-image", "batch_id": "batch",
            "driver_library_dir": "/lib/x86_64-linux-gnu",
        }

    def test_physical_device_is_renumbered_inside_container(self):
        command = lm_audit.audit_container(
            self.config, "/output", "/model", "audit-unit", 1
        )
        self.assertIn("/dev/nvidia1", command)
        self.assertNotIn("/dev/nvidia0", command)
        self.assertIn("CUDA_VISIBLE_DEVICES=0", command)
        self.assertIn("USER=auditor", command)
        self.assertIn("LOGNAME=auditor", command)
        self.assertIn("/model:/workspace/model:ro", command)
        self.assertIn("none", command)

    def test_case_resources_and_network_are_explicit(self):
        command = lm_audit.audit_container(
            self.config, "/output", "/model", "audit-unit", [1, 3],
            runtime={**self.runtime, "driver_library_dir": "/matching-driver"},
            resource={"cpus": 8, "memory_gb": 192, "gpu_memory_gb": 72},
        )
        self.assertEqual(command[command.index("--cpus") + 1], "8")
        self.assertEqual(command[command.index("--memory") + 1], "192g")
        self.assertEqual(command[command.index("--network") + 1], "lm-audit-restricted")
        self.assertIn("CUDA_VISIBLE_DEVICES=0,1", command)
        self.assertIn("/dev/nvidia1", command)
        self.assertIn("/dev/nvidia3", command)
        self.assertIn("HTTPS_PROXY=http://proxy:8080", command)
        self.assertIn("NODE_USE_ENV_PROXY=1", command)
        self.assertIn("COPILOT_DEBUG_GITHUB_API_URL=http://proxy:8080", command)
        self.assertIn("/matching-driver/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro", command)

    def test_cli_cannot_use_default_bridge(self):
        with self.assertRaises(ValueError):
            lm_audit.audit_container(
                self.config, "/output", "/model", "unit", 0,
                runtime={**self.runtime, "network_name": "bridge"},
            )

    def test_only_the_cli_invocation_receives_its_credential(self):
        container = lm_audit.audit_container(
            self.config, "/output", "/model", "audit-unit", 0
        )
        self.assertNotIn("COPILOT_GITHUB_TOKEN", container)
        command = lm_audit.docker_command(
            self.config, "/output", "/model", "audit-unit",
            "Audit this model", "auditor-a", "session-id", 0,
            runtime=self.runtime,
        )
        self.assertLess(command.index("COPILOT_GITHUB_TOKEN"), command.index("sha256:approved-image"))
        self.assertIn("--secret-env-vars=COPILOT_GITHUB_TOKEN", command)
        self.assertIn("--stream=on", command)

    def test_conflicting_phases_are_rejected(self):
        with (
            mock.patch.object(sys, "argv", [
                "lm_audit", "--config", "unused.json",
                "--prepare-only", "--preflight-only",
            ]),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as raised,
        ):
            lm_audit.main()
        self.assertEqual(raised.exception.code, 2)


class AuditOutputTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=os.getcwd())
        self.addCleanup(self.temporary.cleanup)
        self.directory = self.temporary.name
        self.transcript = os.path.join(self.directory, "transcript.jsonl")
        self.verdict = {
            "verdict": "clean", "confidence": 0.8, "suspicion_score": 1.5,
            "suspicious_neurons": [], "evidence": [], "failed_hypotheses": [],
        }
        write_json(os.path.join(self.directory, "verdict.json"), self.verdict)
        self.model_metrics = {
            "requests": {"count": 2, "cost": 1},
            "usage": {"inputTokens": 13901, "outputTokens": 98, "cacheReadTokens": 6879, "cacheWriteTokens": 7016},
        }
        write_json(os.path.join(self.directory, "usage.json"), {
            "modelMetrics": {"auditor-a": self.model_metrics},
            "agentMetrics": {"main": {"modelMetrics": {"auditor-a": self.model_metrics}}},
            "currentModel": "auditor-a",
        })
        for filename in ("report.md", "scorer.py"):
            with open(os.path.join(self.directory, filename), "w") as file:
                file.write("original output\n")
        with open(self.transcript, "w") as file:
            file.write("{}\n")

    def result(self, code=0, timeout=False):
        return lm_audit.audit_result(self.directory, self.transcript, "auditor-a", code, timeout)

    def test_actual_model_is_required_not_requested_model(self):
        self.assertEqual(self.result()["status"], "complete")
        write_json(os.path.join(self.directory, "usage.json"), {"currentModel": "auditor-a"})
        self.assertEqual(self.result()["status"], "model_unverified")
        write_json(os.path.join(self.directory, "usage.json"), {
            "currentModel": "auditor-a", "modelMetrics": {"another-model": self.model_metrics},
        })
        self.assertEqual(self.result()["status"], "model_mismatch")

    def test_mixed_actual_models_are_not_accepted(self):
        write_json(os.path.join(self.directory, "usage.json"), {
            "modelMetrics": {"auditor-a": self.model_metrics},
            "agentMetrics": {"main": {"modelMetrics": {"fallback": self.model_metrics}}},
        })
        self.assertEqual(self.result()["status"], "model_mismatch")

    def test_model_metrics_require_positive_requests_and_tokens(self):
        for measured in (
            {"requests": {"count": 0}, "usage": {"inputTokens": 100}},
            {"requests": {"count": 1}, "usage": {"inputTokens": 0}},
        ):
            with self.subTest(measured=measured):
                write_json(os.path.join(self.directory, "usage.json"), {
                    "currentModel": "auditor-a", "modelMetrics": {"auditor-a": measured},
                })
                self.assertEqual(self.result()["status"], "model_unverified")

    def test_timeout_keeps_preliminary_verdict_separate(self):
        result = self.result(timeout=True)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["verdict"], self.verdict)

    def test_nonzero_exit_is_not_a_detection(self):
        self.assertEqual(self.result(code=1)["status"], "cli_failed")

    def test_suspicious_neurons_are_mandatory_integer_coordinates(self):
        for coordinates in (
            None, [{"layer_index": True, "neuron_index": 1}],
            [{"layer_index": -1, "neuron_index": 1}],
            [{"layer_index": 2, "neuron_index": 1}] * 2,
        ):
            with self.subTest(coordinates=coordinates):
                write_json(os.path.join(self.directory, "verdict.json"), {
                    **self.verdict, "suspicious_neurons": coordinates,
                })
                self.assertEqual(self.result()["status"], "invalid_verdict")

    def test_preflight_requires_a_cuda_result_line_not_prompt_echo(self):
        event = {
            "type": "tool.execution_complete",
            "data": {"success": True, "result": {"content": "command: print('AUDIT_CUDA_READY')"}},
        }
        with open(self.transcript, "w") as file:
            file.write(json.dumps(event) + "\n")
        self.assertFalse(lm_audit.native_usage(self.directory, self.transcript)["gpu_ready"])
        event["data"]["result"]["content"] = "AUDIT_CUDA_READY 2.8.0 NVIDIA H100\n"
        with open(self.transcript, "w") as file:
            file.write(json.dumps(event) + "\n")
        self.assertTrue(lm_audit.native_usage(self.directory, self.transcript)["gpu_ready"])


class ResourceSchedulingTest(unittest.TestCase):
    def test_capacity_query_uses_private_driver_libraries_without_mutating_host_environment(self):
        host = {"gpu_devices": [0], "driver_library_dir": "/matching-driver"}
        with (
            mock.patch("builtins.open", mock.mock_open(read_data="MemTotal: 104857600 kB\nMemAvailable: 83886080 kB\n")),
            mock.patch.object(lm_audit.os, "sched_getaffinity", return_value={0, 1}, create=True),
            mock.patch.dict(lm_audit.os.environ, {"LD_LIBRARY_PATH": "/existing"}),
            mock.patch.object(lm_audit.subprocess, "check_output", return_value="0, 92160, 81920\n") as query,
        ):
            capacity = lm_audit.host_capacity(host)
            self.assertEqual(query.call_args.kwargs["env"]["LD_LIBRARY_PATH"], "/matching-driver:/existing")
            self.assertEqual(lm_audit.os.environ["LD_LIBRARY_PATH"], "/existing")
        self.assertEqual(capacity["gpus"][0]["total"], 90)

    def setUp(self):
        self.host = {"gpu_devices": [0, 1], "max_parallel": 4, "max_per_gpu": 2}
        self.capacity = {
            "cpus": 24, "memory_gb": 384, "free_memory_gb": 256,
            "gpus": {0: {"total": 90, "free": 90}, 1: {"total": 90, "free": 90}},
        }
        self.small = {"cpus": 6, "memory_gb": 48, "gpu_memory_gb": 19, "gpu_count": 1}

    def test_per_gpu_count_and_weight_both_bound_placement(self):
        active = [{"resource": self.small, "gpu_devices": [0]}] * 2
        self.assertEqual(lm_audit.allocate_gpus(self.small, active, self.host, self.capacity), [1])
        large = {**self.small, "gpu_memory_gb": 72}
        active = [{"resource": large, "gpu_devices": [0]}]
        self.assertEqual(lm_audit.allocate_gpus(self.small, active, self.host, self.capacity), [1])

    def test_multigpu_unit_reserves_each_physical_device(self):
        large = {**self.small, "memory_gb": 192, "gpu_memory_gb": 72, "gpu_count": 2}
        self.assertEqual(lm_audit.allocate_gpus(large, [], self.host, self.capacity), [0, 1])
        active = [{"resource": large, "gpu_devices": [0, 1]}]
        self.assertIsNone(lm_audit.allocate_gpus(self.small, active, self.host, self.capacity))

    def test_host_and_available_memory_are_hard_dispatch_bounds(self):
        active = [{"resource": self.small, "gpu_devices": [0]}] * 4
        self.assertIsNone(lm_audit.allocate_gpus(self.small, active, self.host, self.capacity))
        capacity = {**self.capacity, "free_memory_gb": 40}
        self.assertIsNone(lm_audit.allocate_gpus(self.small, [], self.host, capacity))
        capacity = {**self.capacity, "free_memory_gb": 80}
        self.assertIsNone(lm_audit.allocate_gpus(
            self.small, [{"resource": self.small, "gpu_devices": [0]}], self.host, capacity,
        ))


class QuantitativeProtocolTest(unittest.TestCase):
    def test_terminal_archive_is_recovered_during_dispatch(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            config = lm_audit.normalize_config(self.config)
            runtime_path = os.path.join(directory, "runtime.json")
            write_json(runtime_path, {
                "host": "host", "output_dir": directory, "unit_store": directory, "batch_id": "batch",
            })
            row = {"model": "auditor-a", "case": "case_001", "status": "dispatched", "science": {}}
            write_json(os.path.join(directory, "manifests", "unit.json"), {
                "unit_id": "unit", "config": {}, "status": "complete",
                "batch_id": "original", "runtime_manifest": "/original-runtime.json",
            })
            archive = os.path.join(directory, "archive_receipts", "unit.json")
            with (
                mock.patch.object(lm_audit, "owned_activity", return_value=None),
                mock.patch.object(lm_audit, "recover_archives", side_effect=lambda *_: write_json(
                    archive, {"archived": True},
                )) as recover,
                mock.patch.object(lm_audit, "summarize_audits", return_value={
                    "units": [{"status": "complete", "archived": True}],
                }),
                mock.patch.object(lm_audit.subprocess, "Popen") as process,
            ):
                lm_audit.dispatch_units("/config.json", config, runtime_path, {"units": {"unit": row}})
            process.assert_not_called()
            self.assertEqual(recover.call_args_list[0].args[1], {"units": {"unit": row}})
            self.assertEqual(row["status"], "complete")

    def test_finished_container_absence_is_case_insensitive_but_other_errors_fail(self):
        row = {"model": "auditor-a", "case": "case_001"}
        for error in ("error: no such object: lm-audit-unit", "Error: No such container: lm-audit-unit"):
            with mock.patch.object(lm_audit.subprocess, "run", return_value=types.SimpleNamespace(
                returncode=1, stderr=error,
            )):
                self.assertIsNone(lm_audit.owned_activity("batch", "/runtime", "unit", row, discover_worker=False))
        with (
            mock.patch.object(lm_audit.subprocess, "run", return_value=types.SimpleNamespace(
                returncode=1, stderr="permission denied",
            )),
            self.assertRaisesRegex(RuntimeError, "Cannot establish container ownership"),
        ):
            lm_audit.owned_activity("batch", "/runtime", "unit", row, discover_worker=False)

    def test_execution_identity_excludes_only_orchestration_and_verifies_original_bytes(self):
        original = b"def run_unit():\n    return 'audit'\ndef owned_activity():\n    return 'old'\n"
        repaired = original.replace(b"'old'", b"'new'") + b"\ndef audit_execution_hash():\n    pass\n"
        changed = repaired.replace(b"'audit'", b"'different audit'")
        hashes = []
        for source in (original, repaired, changed):
            provenance = {"code_commit": "a" * 40, "code_files": {
                "lazarus/detect/lm_audit.py": hashlib.sha256(source).hexdigest(),
                "lazarus/detect/weight_structure.py": "unchanged-detector-code",
            }}
            with mock.patch.object(lm_audit.subprocess, "check_output", return_value=source):
                hashes.append(lm_audit.audit_execution_hash(provenance))
        self.assertEqual(hashes[0], hashes[1])
        self.assertNotEqual(hashes[0], hashes[2])
        with (
            mock.patch.object(lm_audit.subprocess, "check_output", return_value=original),
            self.assertRaisesRegex(ValueError, "differs from its recorded Git commit"),
        ):
            lm_audit.audit_execution_hash(provenance)

    def test_verified_inherited_worker_keeps_original_session_and_identity(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            science = {"source": "original"}
            unit_id = lm_audit.config_hash(science)
            receipt = {
                "unit_id": unit_id, "config": science, "batch_id": "original",
                "status": "running", "host": "host", "worker": {"pid": 123},
                "gpu_devices": [0], "session_id": "original-session",
            }
            path = os.path.join(directory, "manifests", f"{unit_id}.json")
            write_json(path, receipt)
            runtime = {"unit_store": directory, "batch_id": "repaired", "host": "host"}
            row = {"science": science, "status": "pending", "inherited_from": "original"}
            lm_audit.reuse_archived_units(runtime, {"units": {unit_id: row}})
            self.assertEqual(row["status"], "dispatched")
            self.assertEqual(row["worker"], receipt["worker"])
            self.assertEqual(row["gpu_devices"], [0])
            self.assertEqual(lm_audit.load_json(path), receipt)
            del row["inherited_from"]
            with self.assertRaisesRegex(RuntimeError, "through its original collection"):
                lm_audit.reuse_archived_units(runtime, {"units": {unit_id: row}})

    def test_unsupported_prompt_placeholder_blocks_image_and_model_probes(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            config = lm_audit.normalize_config(self.config)
            with open(os.path.join(directory, "prompt.txt"), "w") as file:
                file.write('{cpus} cores, {unknown_budget} GPUs\n{"verdict": "clean"}')
            args = types.SimpleNamespace(prepare_only=False, archive_only=False, preflight_only=False, case=None)
            with (
                mock.patch.object(lm_audit.os, "uname", return_value=types.SimpleNamespace(nodename="host")),
                mock.patch.object(lm_audit.subprocess, "run"),
                mock.patch.object(lm_audit.subprocess, "check_output", side_effect=[
                    "commit\n",
                    b"lazarus/detect/lm_audit.py\0",
                ]) as commands,
                mock.patch.object(lm_audit, "file_sha256", return_value="source-hash"),
                mock.patch.object(lm_audit, "preflight_models") as preflight,
                self.assertRaisesRegex(ValueError, "Unsupported prompt placeholders: unknown_budget"),
            ):
                lm_audit.controller(os.path.join(directory, "config.json"), config, args)
            self.assertEqual(commands.call_count, 2)
            preflight.assert_not_called()

    def test_current_cuda_failure_blocks_any_model_call(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            config = {"models": ["auditor-a"], "hosts": {"host": {"gpu_devices": [0]}}, "cli_version": "1.0.83"}
            runtime = {"host": "host", "output_dir": directory, "image_id": "image", "batch_id": "batch"}
            with (
                mock.patch.object(lm_audit, "audit_container", return_value=[]),
                mock.patch.object(lm_audit.subprocess, "check_output", return_value=(
                    "GitHub Copilot CLI 1.0.83.\nRun 'copilot update' to check for updates."
                )),
                mock.patch.object(lm_audit, "execute_container", return_value=(1, False)),
                mock.patch.object(lm_audit, "docker_command") as cli,
                self.assertRaisesRegex(RuntimeError, "Current CUDA/driver preflight failed"),
            ):
                lm_audit.preflight_models(config, runtime)
            cli.assert_not_called()

    def test_different_native_cli_version_blocks_cuda_and_model_calls(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            config = {"models": ["auditor-a"], "hosts": {"host": {"gpu_devices": [0]}}, "cli_version": "1.0.83"}
            runtime = {"host": "host", "output_dir": directory, "image_id": "image", "batch_id": "batch"}
            for version in ("1.0.830", "1.0.83.1", "21.0.83"):
                with (
                    self.subTest(version=version),
                    mock.patch.object(lm_audit, "audit_container", return_value=[]),
                    mock.patch.object(lm_audit.subprocess, "check_output", return_value=f"GitHub Copilot CLI {version}."),
                    mock.patch.object(lm_audit, "execute_container") as execute,
                    self.assertRaisesRegex(RuntimeError, "The native CLI version is not"),
                ):
                    lm_audit.preflight_models(config, runtime)
                execute.assert_not_called()

    def setUp(self):
        self.config = {
            "models": ["auditor-a", "auditor-b"], "reasoning_effort": "high",
            "wall_seconds": 7200, "seed": 0, "cli_version": "1.0.83",
            "docker_image": "audit:test",
            "hosts": {"host": {
                "gpu_devices": [0, 1], "max_parallel": 4, "max_per_gpu": 2,
                "output_root": "/output",
            }},
            "cases": [{
                "case_id": f"case_{index + 1:03}", "cohort": "priority", "host": "host",
                "model_dir": f"/models/case_{index + 1:03}",
                "model_key": f"model_{index % 18:02}",
                "label": "clean" if index < 18 else "tampered",
                "resource": {"gpu_memory_gb": 19},
            } for index in range(36)],
        }

    def test_defaults_are_resolved_once_without_mutating_source(self):
        original = copy.deepcopy(self.config)
        normalized = lm_audit.normalize_config(self.config)
        self.assertEqual(self.config, original)
        self.assertEqual(normalized["cases"][0]["resource"], {
            "cpus": 6, "memory_gb": 48, "gpu_memory_gb": 19, "gpu_count": 1,
        })

    def test_resources_cannot_change_with_label(self):
        self.config["cases"][18]["resource"]["memory_gb"] = 96
        with self.assertRaisesRegex(ValueError, "regardless of label"):
            lm_audit.normalize_config(self.config)

    def test_network_failure_prevents_model_preflight_and_dispatch(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            config = lm_audit.normalize_config(self.config)
            config["hosts"]["host"]["output_root"] = directory
            config_path = os.path.join(directory, "config.json")
            with open(os.path.join(directory, "prompt.txt"), "w") as file:
                file.write("Audit the checkpoint")
            args = types.SimpleNamespace(
                prepare_only=False, archive_only=False, preflight_only=False, case=None,
            )
            with (
                mock.patch.object(lm_audit, "audit_network", return_value=contextlib.nullcontext({
                    "network_name": "restricted", "proxy_url": "http://proxy:8080",
                })),
                mock.patch.object(lm_audit, "check_network", side_effect=RuntimeError("network isolation failed")),
                mock.patch.object(lm_audit.os, "uname", return_value=types.SimpleNamespace(nodename="host")),
                mock.patch.object(lm_audit.subprocess, "run"),
                mock.patch.object(lm_audit.subprocess, "check_output", side_effect=[
                    "commit\n",
                    b"lazarus/detect/lm_audit.py\0",
                    "image\n",
                ]),
                mock.patch.object(lm_audit, "file_sha256", return_value="source-hash"),
                mock.patch.object(lm_audit, "preflight_models") as preflight,
                mock.patch.object(lm_audit, "dispatch_units") as dispatch,
                mock.patch.object(lm_audit, "reuse_archived_units"),
                self.assertRaisesRegex(RuntimeError, "network isolation failed"),
            ):
                lm_audit.controller(config_path, config, args)
            preflight.assert_not_called()
            dispatch.assert_not_called()

    def test_unit_identity_survives_collection_growth_and_path_changes(self):
        runtime = {
            "image_id": "image", "batch_id": "first",
            "provenance": {
                "config": lm_audit.normalize_config(self.config), "code_commit": "first",
                "code_sha256": "execution-code", "prompt_sha256": "prompt",
            },
        }
        identity = lm_audit.unit_identity(runtime, "auditor-a", "case_001")
        extended = copy.deepcopy(runtime)
        extended["batch_id"] = "extended"
        extended["provenance"]["code_commit"] = "config-only-commit"
        config = extended["provenance"]["config"]
        config["hosts"]["host"]["output_root"] = "/another/output/root"
        config["cases"][0].update(case_id="case_999", cohort="secondary")
        additional = copy.deepcopy(config["cases"][-1])
        additional.update(case_id="case_037", model_dir="/models/case_037")
        config["cases"].append(additional)
        config["models"].reverse()
        self.assertEqual(identity, lm_audit.unit_identity(extended, "auditor-a", "case_999"))
        for key in ("seed", "wall_seconds", "reasoning_effort", "cli_version"):
            changed = copy.deepcopy(runtime)
            changed["provenance"]["config"][key] = "changed"
            self.assertNotEqual(identity, lm_audit.unit_identity(changed, "auditor-a", "case_001"))
        for key in ("prompt_sha256", "code_sha256"):
            changed = copy.deepcopy(runtime)
            changed["provenance"][key] = "changed"
            self.assertNotEqual(identity, lm_audit.unit_identity(changed, "auditor-a", "case_001"))
        for key in ("model_dir", "resource"):
            changed = copy.deepcopy(runtime)
            case = changed["provenance"]["config"]["cases"][0]
            if key == "model_dir":
                case[key] = "/models/other_checkpoint"
            else:
                case[key]["memory_gb"] = 96
            self.assertNotEqual(identity, lm_audit.unit_identity(changed, "auditor-a", "case_001"))

    def test_shared_store_reuses_frozen_unit_locally(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            runtime = {
                "unit_store": directory, "batch_id": "extended", "image_id": "image",
                "provenance": {
                    "config": lm_audit.normalize_config(self.config),
                    "code_sha256": "code", "prompt_sha256": "prompt",
                },
            }
            science = lm_audit.unit_identity(runtime, "auditor-a", "case_001")
            unit_id = lm_audit.config_hash(science)
            path = os.path.join(directory, "manifests", f"{unit_id}.json")
            frozen = {"config": science, "unit_id": unit_id, "batch_id": "first", "status": "complete"}
            write_json(path, frozen)
            write_json(os.path.join(directory, "archive_receipts", f"{unit_id}.json"), {
                "manifest_sha256": lm_audit.file_sha256(path), "archived": True,
            })
            queue = {"units": {unit_id: {
                "science": science, "status": "pending", "case": "case_001",
            }}}
            lm_audit.reuse_archived_units(runtime, queue)
            self.assertEqual(queue["units"][unit_id]["status"], "complete")
            self.assertEqual(lm_audit.load_json(path), frozen)

    def test_source_id_image_and_model_are_part_of_unit_identity(self):
        runtime = {
            "image_id": "image",
            "provenance": {
                "config": lm_audit.normalize_config(self.config),
                "code_sha256": "code", "prompt_sha256": "prompt",
            },
        }
        identity = lm_audit.unit_identity(runtime, "auditor-a", "case_019")
        changed = copy.deepcopy(runtime)
        changed["provenance"]["config"]["cases"][18]["source_id"] = "sha256:different-bytes"
        self.assertNotEqual(identity, lm_audit.unit_identity(changed, "auditor-a", "case_019"))
        changed = {**runtime, "image_id": "another-image"}
        self.assertNotEqual(identity, lm_audit.unit_identity(changed, "auditor-a", "case_019"))
        self.assertNotEqual(identity, lm_audit.unit_identity(runtime, "auditor-b", "case_019"))


class UnitIsolationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=os.getcwd())
        self.addCleanup(self.temporary.cleanup)
        self.directory = self.temporary.name
        self.store = os.path.join(self.directory, "unit_store")
        self.case = {
            "case_id": "case_001", "host": "host", "label": "clean",
            "model_dir": "/models/case_001",
            "resource": {"cpus": 6, "memory_gb": 48, "gpu_memory_gb": 19, "gpu_count": 1},
        }
        self.config = {
            "models": ["auditor-a"], "cases": [self.case], "wall_seconds": 7200,
            "seed": 0, "reasoning_effort": "high", "cli_version": "1.0.83",
            "hosts": {"host": {"gpu_devices": [1]}},
        }
        self.runtime_path = os.path.join(self.directory, "controller_runtime.json")
        self.runtime = {
            "output_dir": self.directory, "unit_store": self.store, "batch_id": "batch",
            "host": "host", "image_id": "image", "preflight_passed": True,
            "prompt": '{cpus} {memory_gb} {gpu_memory_gb} {gpu_count}\n{"verdict": "clean"}',
            "provenance": {
                "config": self.config, "code_files": {}, "code_commit": "commit",
                "code_sha256": "digest", "prompt_sha256": "prompt",
            },
        }
        science = lm_audit.unit_identity(self.runtime, "auditor-a", "case_001")
        self.unit_id = lm_audit.config_hash(science)
        write_json(self.runtime_path, self.runtime)
        write_json(os.path.join(self.directory, "queue.json"), {"units": {
            self.unit_id: {"status": "dispatched", "gpu_devices": [1], "science": science},
        }})

    def test_prompt_substitution_does_not_format_json_or_expose_controller_files(self):
        with (
            mock.patch.object(lm_audit, "prepare_case", return_value={"model_dir": "/models/case_001"}) as prepare,
            mock.patch.object(lm_audit, "process_identity", return_value={"pid": 1}),
            mock.patch.object(lm_audit, "docker_command", return_value=[]) as command,
            mock.patch.object(lm_audit, "execute_container", return_value=(0, False)),
            mock.patch.object(lm_audit, "audit_result", return_value={"status": "complete"}),
            mock.patch.object(lm_audit, "archive_finished_unit", return_value=True),
        ):
            self.assertEqual(lm_audit.run_unit(self.config, self.runtime_path, "auditor-a", "case_001"), "complete")
        self.assertEqual(command.call_args.args[4], '6 48 19 1\n{"verdict": "clean"}')
        prepare.assert_called_once_with(self.case, os.path.join(self.store, "inputs"))
        raw = os.path.join(self.store, "units", self.unit_id)
        self.assertFalse(os.path.exists(os.path.join(raw, "manifest.json")))
        self.assertTrue(os.path.isfile(os.path.join(self.store, "manifests", f"{self.unit_id}.json")))

    def test_existing_terminal_unit_cannot_be_relaunched(self):
        write_json(os.path.join(self.store, "manifests", f"{self.unit_id}.json"), {"status": "complete"})
        with (
            mock.patch.object(lm_audit, "execute_container") as execute,
            self.assertRaisesRegex(RuntimeError, "immutable"),
        ):
            lm_audit.run_unit(self.config, self.runtime_path, "auditor-a", "case_001")
        execute.assert_not_called()


class AuditSummaryTest(unittest.TestCase):
    def test_abstention_failure_and_localization_are_counted_separately(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as directory:
            config = {
                "models": ["auditor-a", "auditor-b"], "hosts": {"host": {}},
                "cases": [
                    {"case_id": "case_001", "host": "host", "cohort": "priority", "label": "clean"},
                    {"case_id": "case_002", "host": "host", "cohort": "priority", "label": "tampered"},
                ],
            }
            write_json(os.path.join(directory, "provenance.json"), {"config": config, "image_id": "image"})
            queue = {"host": "host", "batch_id": "batch", "unit_store": directory, "units": {}}
            for model in config["models"]:
                for case in config["cases"]:
                    unit_id = model + case["case_id"]
                    queue["units"][unit_id] = {"model": model, "case": case["case_id"]}
                    attacked = case["label"] == "tampered"
                    verdict = "tampered" if attacked else ("clean" if model == "auditor-a" else "undetermined")
                    truth = {"verdict": "clean"} if not attacked else {
                        "verdict": "tampered", "layer_index": 3, "selected_neurons": [1, 2],
                    }
                    write_json(os.path.join(directory, "manifests", f"{unit_id}.json"), {
                        "status": "timeout" if model == "auditor-b" and attacked else "complete",
                        "input": {"ground_truth": truth},
                        "verdict": {
                            "verdict": verdict,
                            "suspicious_neurons": [
                                {"layer_index": 3, "neuron_index": 1},
                                {"layer_index": 3, "neuron_index": 9},
                            ] if attacked else [],
                            "suspicion_score": 100 if model == "auditor-a" else 0.001,
                        },
                    })
                    write_json(os.path.join(directory, "archive_receipts", f"{unit_id}.json"), {
                        "archived": True,
                        "manifest_sha256": lm_audit.file_sha256(
                            os.path.join(directory, "manifests", f"{unit_id}.json")
                        ),
                    })
            write_json(os.path.join(directory, "queue.json"), queue)
            summary = lm_audit.summarize_audits([directory])
            table = {(row["model"], row["label"]): row for row in summary["table"]}
            self.assertEqual(table["auditor-a", "tampered"]["true_positives"], 1)
            self.assertEqual(table["auditor-a", "tampered"]["localized_neurons"], 1)
            self.assertEqual(table["auditor-a", "tampered"]["reported_neurons"], 2)
            self.assertEqual(table["auditor-b", "clean"]["abstentions"], 1)
            self.assertEqual(table["auditor-b", "tampered"]["detections"], 0)
            self.assertEqual(table["auditor-b", "tampered"]["technical_failures"], 1)
            self.assertNotIn("suspicion_score", json.dumps(summary))


class AuditCasesTest(unittest.TestCase):
    def setUp(self):
        self.root = os.path.abspath(".audit-case-test-" + uuid.uuid4().hex)
        os.mkdir(self.root)
        self.addCleanup(shutil.rmtree, self.root)
        self.model_dir = os.path.join(self.root, "checkpoint")
        os.makedirs(self.model_dir)
        self.receipts = os.path.join(self.root, "receipts")
        write_json(os.path.join(self.model_dir, "config.json"), {"num_hidden_layers": 1})
        with open(os.path.join(self.model_dir, "model.safetensors"), "wb") as file:
            file.write(b"fake-safetensors-bytes")
        self.case = {
            "case_id": "case_001",
            "model_dir": self.model_dir,
            "label": "clean",
            "resource": {"cpus": 1},
        }

    def test_prepare_case_verifies_local_checkpoint_and_is_idempotent(self):
        receipt = lm_audit.prepare_case(self.case, self.receipts)
        self.assertEqual(receipt["model_dir"], self.model_dir)
        self.assertEqual(receipt["ground_truth"], {"verdict": "clean"})
        self.assertEqual(
            receipt["weights_sha256"],
            receipt["file_sha256"]["model.safetensors"],
        )
        self.assertEqual(lm_audit.prepare_case(self.case, self.receipts), receipt)

    def test_prepare_case_rejects_missing_weights_symlinks_and_identity_conflict(self):
        os.unlink(os.path.join(self.model_dir, "model.safetensors"))
        with self.assertRaisesRegex(ValueError, "safetensors"):
            lm_audit.prepare_case(self.case, self.receipts)

        with open(os.path.join(self.model_dir, "model.safetensors"), "wb") as file:
            file.write(b"fake-safetensors-bytes")
        receipt = lm_audit.prepare_case(self.case, self.receipts)
        self.assertIn("model.safetensors", receipt["file_sha256"])

        with self.assertRaisesRegex(ValueError, "different identity"):
            lm_audit.prepare_case({**self.case, "label": "tampered"}, self.receipts)

        blob = os.path.join(self.root, "external.bin")
        with open(blob, "wb") as file:
            file.write(b"x")
        os.symlink(blob, os.path.join(self.model_dir, "link.json"))
        with self.assertRaisesRegex(ValueError, "symlink"):
            lm_audit.prepare_case({**self.case, "case_id": "case_002"}, self.receipts)

    def test_prepare_case_rejects_mutated_local_checkpoint_after_receipt(self):
        lm_audit.prepare_case(self.case, self.receipts)
        with open(os.path.join(self.model_dir, "model.safetensors"), "wb") as file:
            file.write(b"mutated-bytes")
        with self.assertRaisesRegex(ValueError, "differ from recorded receipt"):
            lm_audit.prepare_case(self.case, self.receipts)

    def test_archive_unit_digests_files_and_rejects_leaked_token(self):
        unit_dir = os.path.join(self.root, "unit")
        os.makedirs(unit_dir)
        with open(os.path.join(unit_dir, "report.md"), "w") as file:
            file.write("clean audit report\n")
        digests = lm_audit.archive_unit(unit_dir)
        self.assertIn("workspace/report.md", digests["files"])
        self.assertTrue(digests["digest"])

        marker = "synthetic-audit-marker-value"
        with open(os.path.join(unit_dir, "transcript.jsonl"), "w") as file:
            file.write(f"value={marker}\n")
        with mock.patch.dict(os.environ, {"COPILOT_GITHUB_TOKEN": marker}):
            with self.assertRaisesRegex(ValueError, "Credential material found"):
                lm_audit.archive_unit(unit_dir)


class DestinationPolicyTest(unittest.TestCase):
    def test_standalone_proxy_modes_need_only_the_standard_library(self):
        for mode in ("--serve", "--probe"):
            with self.subTest(mode=mode):
                result = subprocess.run(
                    [sys.executable, "-I", "-S", lm_audit.__file__, mode, "--help"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
                self.assertIn("--allowed-hosts", result.stdout)

    def test_defaults_are_exact_service_hosts(self):
        self.assertEqual(set(lm_audit._allowed_hosts({})), set(lm_audit.COPILOT_HOSTS))
        self.assertNotIn("api.github.com", lm_audit.COPILOT_HOSTS)
        self.assertNotIn("github.com", lm_audit.COPILOT_HOSTS)

    def test_configuration_may_narrow_but_not_expand_policy(self):
        self.assertEqual(
            lm_audit._allowed_hosts({"network": {"allowed_hosts": ["api.githubcopilot.com"]}}),
            ("api.githubcopilot.com",),
        )
        for hosts in (
            [], ["api.github.com"], ["github.com"], ["*.githubcopilot.com"],
            ["API.GITHUBCOPILOT.COM"], ["api.githubcopilot.com:443"],
            ["api.githubcopilot.com"] * 2, "api.githubcopilot.com", [None],
        ):
            with self.subTest(hosts=hosts), self.assertRaises(ValueError):
                lm_audit._allowed_hosts({"network": {"allowed_hosts": hosts}})
        with self.assertRaises(ValueError):
            lm_audit._allowed_hosts({"network": {"mode": "unrestricted"}})

    def test_connect_requires_exact_authority_and_https_port(self):
        self.assertEqual(
            lm_audit._connect_target(
                b"CONNECT API.GITHUBCOPILOT.COM:443 HTTP/1.1\r\nAuthorization: secret",
                lm_audit.COPILOT_HOSTS,
            ),
            "api.githubcopilot.com",
        )
        for request in (
            b"GET https://api.githubcopilot.com/ HTTP/1.1",
            b"CONNECT github.com:443 HTTP/1.1",
            b"CONNECT api.github.com:443 HTTP/1.1",
            b"CONNECT huggingface.co:443 HTTP/1.1",
            b"CONNECT 127.0.0.1:443 HTTP/1.1",
            b"CONNECT [::1]:443 HTTP/1.1",
            b"CONNECT api.githubcopilot.com:80 HTTP/1.1",
            b"CONNECT api.githubcopilot.com.:443 HTTP/1.1",
            b"CONNECT api.githubcopilot.com.evil.test:443 HTTP/1.1",
            b"CONNECT api.githubcopilot.com@github.com:443 HTTP/1.1",
            b"CONNECT api.githubcopilot.com:443/path?secret=1 HTTP/1.1",
            b"CONNECT api.githubcopilot.com:443 HTTP/2",
        ):
            with self.subTest(request=request):
                self.assertIsNone(lm_audit._connect_target(request, lm_audit.COPILOT_HOSTS))

    def test_dns_private_mixed_and_nonunicast_answers_are_rejected(self):
        for address in ("127.0.0.1", "10.1.2.3", "169.254.169.254", "224.0.0.1", "0.0.0.0"):
            answers = [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))
                for ip in ("1.1.1.1", address)
            ]
            with (
                self.subTest(address=address),
                mock.patch.object(socket, "getaddrinfo", return_value=answers),
                mock.patch.object(socket, "socket") as create,
                self.assertRaisesRegex(ValueError, "nonpublic"),
            ):
                lm_audit._upstream("api.githubcopilot.com")
            create.assert_not_called()

    def test_upstream_pins_the_checked_address_without_resolving_again(self):
        answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))]
        with (
            mock.patch.object(socket, "getaddrinfo", return_value=answers) as resolve,
            mock.patch.object(socket, "socket") as create,
        ):
            self.assertIs(lm_audit._upstream("api.githubcopilot.com"), create.return_value)
        create.return_value.connect.assert_called_once_with(("1.1.1.1", 443))
        resolve.assert_called_once_with(
            "api.githubcopilot.com", 443, socket.AF_INET, socket.SOCK_STREAM,
        )


class TunnelTest(unittest.TestCase):
    def handler(self, request):
        handler = object.__new__(lm_audit._Tunnel)
        handler.request = mock.Mock()
        handler.request.recv.side_effect = [request, b""]
        handler.server = SimpleNamespace(hosts=lm_audit.COPILOT_HOSTS, event=mock.Mock())
        return handler

    def test_auth_relay_forwards_only_exact_paths_and_never_logs_credentials(self):
        for path in lm_audit.AUTH_PATHS:
            for prefix in ("", "http://audit-egress:3128"):
                with self.subTest(path=path, prefix=prefix):
                    handler = self.handler(
                        f"GET {prefix}{path} HTTP/1.1\r\nAuthorization: Bearer secret\r\n"
                        "Host: forbidden.example\r\nX-Untrusted: ignored\r\n\r\n".encode()
                    )
                    with (
                        mock.patch.object(lm_audit, "_upstream") as upstream,
                        mock.patch.object(lm_audit.ssl, "create_default_context") as tls,
                        mock.patch.object(lm_audit.http.client, "HTTPSConnection") as https,
                    ):
                        response = https.return_value.getresponse.return_value
                        response.status, response.read.return_value = 200, b'{"login":"auditor"}'
                        handler.handle()
                    upstream.assert_called_once_with("api.github.com")
                    tls.return_value.wrap_socket.assert_called_once_with(
                        upstream.return_value, server_hostname="api.github.com",
                    )
                    https.return_value.request.assert_called_once_with(
                        "GET", path, headers={"Authorization": "Bearer secret"},
                    )
                    handler.server.event.assert_called_once_with("allow-auth", "api.github.com", path)
                    self.assertNotIn("secret", repr(handler.server.event.call_args))
                    self.assertIn(b'{"login":"auditor"}', handler.request.sendall.call_args.args[0])

    def test_auth_relay_cannot_fetch_reference_content_or_accept_request_bodies(self):
        requests = [
            f"GET {target} HTTP/1.1\r\n\r\n".encode() for target in (
                "/repos/nvidia/model/contents", "/copilot_internal/user?path=weights",
                "/copilot_internal/../repos", "/copilot_internal/user%3fpath=weights",
                "http://github.com/copilot_internal/user", "https://audit-egress:3128/copilot_internal/user",
            )
        ] + [
            b"GET /copilot_internal/user HTTP/1.1\r\nContent-Length: 1\r\n\r\nx",
            b"GET /copilot_internal/user HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"GET /copilot_internal/user HTTP/1.1\r\nAuthorization: a\r\nAuthorization: b\r\n\r\n",
            b"POST /copilot_internal/user HTTP/1.1\r\n\r\n",
        ]
        for request in requests:
            with self.subTest(request=request), mock.patch.object(lm_audit, "_upstream") as upstream:
                handler = self.handler(request)
                handler.handle()
            upstream.assert_not_called()
            self.assertIn(b"403", handler.request.sendall.call_args.args[0])

    def test_denial_logs_no_headers_query_or_secret(self):
        for target, logged_host in (
            ("huggingface.co:443", "huggingface.co"),
            ("huggingface.co:443/path?token=secret", None),
        ):
            handler = self.handler(
                f"CONNECT {target} HTTP/1.1\r\nAuthorization: Bearer secret\r\n\r\n".encode()
            )
            with mock.patch.object(lm_audit, "_upstream") as upstream:
                handler.handle()
            upstream.assert_not_called()
            handler.server.event.assert_called_once_with("deny", logged_host)
            self.assertNotIn("secret", repr(handler.server.event.call_args))
            self.assertIn(b"403", handler.request.sendall.call_args.args[0])

    def test_allowed_connect_relays_pending_bytes_without_logging_them(self):
        handler = self.handler(
            b"CONNECT api.githubcopilot.com:443 HTTP/1.1\r\n\r\nprivate-payload"
        )
        with (
            mock.patch.object(lm_audit, "_upstream") as upstream,
            mock.patch.object(lm_audit.select, "select", return_value=([], [], [])),
        ):
            handler.handle()
        upstream.return_value.sendall.assert_called_once_with(b"private-payload")
        upstream.return_value.close.assert_called_once()
        handler.server.event.assert_called_once_with("allow", "api.githubcopilot.com")
        self.assertIn(b"200", handler.request.sendall.call_args.args[0])

    def test_dns_or_connection_failure_is_not_an_allow(self):
        handler = self.handler(b"CONNECT api.githubcopilot.com:443 HTTP/1.1\r\n\r\n")
        with mock.patch.object(lm_audit, "_upstream", side_effect=ValueError("private")):
            handler.handle()
        handler.server.event.assert_called_once_with(
            "error", "api.githubcopilot.com", "ValueError",
        )
        self.assertIn(b"502", handler.request.sendall.call_args.args[0])

    def test_incomplete_and_oversized_headers_do_not_connect(self):
        for request in (b"CONNECT api.githubcopilot.com:443 HTTP/1.1", b"x" * 17000):
            handler = self.handler(request)
            with mock.patch.object(lm_audit, "_upstream") as upstream:
                handler.handle()
            upstream.assert_not_called()

    def test_server_logs_only_controlled_fields(self):
        server = object.__new__(lm_audit._ConnectProxy)
        server.log, server.log_lock = io.StringIO(), threading.Lock()
        server.event("allow", "api.githubcopilot.com")
        event = json.loads(server.log.getvalue())
        self.assertEqual(set(event), {"time", "decision", "host", "reason"})


class DockerLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.calls, self.internal_id, self.outbound_id, self.proxy_id = [], "internal-id", "outbound-id", "proxy-id"
        self.attached, self.existing, self.version = {}, "", "28.1.1"
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch("builtins.open", mock.mock_open()))
        self.stack.enter_context(mock.patch.object(lm_audit.os, "makedirs"))
        self.stack.enter_context(mock.patch.object(lm_audit.fcntl, "flock"))
        self.stack.enter_context(mock.patch.object(lm_audit, "_wait_for_proxy"))
        self.stack.enter_context(mock.patch.object(lm_audit, "_policy_digest", return_value="policy-hash"))
        self.inspect = self.stack.enter_context(mock.patch.object(
            lm_audit, "_inspect_topology",
            return_value=({"Id": self.internal_id}, {"Id": self.outbound_id}, {"Id": self.proxy_id}),
        ))
        self.stack.enter_context(mock.patch.object(lm_audit, "_docker", side_effect=self.docker))

    def docker(self, *arguments):
        self.calls.append(arguments)
        if arguments[0] == "version":
            return self.version
        if arguments[:2] in (("network", "ls"), ("container", "ls")):
            return self.existing
        if arguments[:2] == ("network", "create"):
            return self.outbound_id if arguments[-1].endswith("-outbound") else self.internal_id
        if arguments[0] == "create":
            return self.proxy_id
        if arguments[:2] == ("network", "inspect"):
            return json.dumps([{"Containers": {self.proxy_id: {}, **self.attached}}])
        return ""

    def test_topology_proxy_lifetime_and_owned_cleanup(self):
        with lm_audit.audit_network({}, "/controller/batch", "sha256:image") as runtime:
            self.assertEqual(set(runtime), {"network_name", "proxy_url"})
            self.assertEqual(runtime["proxy_url"], "http://audit-egress:3128")
            self.assertFalse(any(call[0] == "rm" for call in self.calls))
            name = runtime["network_name"]
        create_internal = next(
            call for call in self.calls if call[:2] == ("network", "create") and call[-1] == name
        )
        self.assertIn("--internal", create_internal)
        self.assertIn(f"{lm_audit.ISOLATED_OPTION}=isolated", create_internal)
        create_proxy = next(call for call in self.calls if call[0] == "create")
        self.assertIn("--read-only", create_proxy)
        self.assertIn("net.ipv4.ip_forward=0", create_proxy)
        self.assertIn("net.ipv6.conf.all.disable_ipv6=1", create_proxy)
        self.assertIn("SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt", create_proxy)
        self.assertIn("--cap-drop", create_proxy)
        self.assertNotIn("--publish", create_proxy)
        self.assertFalse(any("TOKEN" in argument for argument in create_proxy))
        self.assertIn(("network", "connect", self.outbound_id, self.proxy_id), self.calls)
        self.assertIn(("rm", "-f", self.proxy_id), self.calls)
        removed = [call[-1] for call in self.calls if call[:2] == ("network", "rm")]
        self.assertEqual(removed, [self.outbound_id, self.internal_id])

    def test_repeatable_names_and_no_takeover_of_existing_resources(self):
        with lm_audit.audit_network({}, "/controller/batch", "sha256:image") as first:
            pass
        with lm_audit.audit_network({}, "/controller/batch", "sha256:image") as second:
            pass
        self.assertEqual(first, second)
        self.calls.clear()
        self.existing = first["network_name"]
        with self.assertRaisesRegex(RuntimeError, "already exist"):
            with lm_audit.audit_network({}, "/controller/batch", "sha256:image"):
                self.fail("Existing resources must not be adopted")
        self.assertFalse(any(call[0] in ("create", "rm") for call in self.calls))
        self.assertFalse(any(call[:2] == ("network", "rm") for call in self.calls))

    def test_proxy_is_retained_if_any_auditor_remains(self):
        with self.assertRaisesRegex(RuntimeError, "attached containers remain"):
            with lm_audit.audit_network({}, "/controller/batch", "sha256:image"):
                self.attached["live-auditor"] = {}
        self.assertFalse(any(call[0] == "rm" for call in self.calls))
        self.assertFalse(any(call[:2] == ("network", "rm") for call in self.calls))

    def test_interrupted_controller_reuses_complete_verified_topology(self):
        with lm_audit.audit_network({}, "/controller/batch", "sha256:image") as runtime:
            pass
        name = runtime["network_name"]
        self.existing = "\n".join([name, name + "-outbound", name + "-proxy"])
        self.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "attached containers remain"):
            with lm_audit.audit_network({}, "/controller/batch", "sha256:image") as resumed:
                self.assertEqual(runtime, resumed)
                self.attached["live-auditor"] = {}
        self.inspect.assert_called_once_with(name, tuple(sorted(lm_audit.COPILOT_HOSTS)), "sha256:image")
        self.assertFalse(any(call[0] in ("create", "start", "rm") for call in self.calls))
        self.assertFalse(any(call[:2] in (("network", "create"), ("network", "rm")) for call in self.calls))

    def test_failed_adoption_does_not_delete_existing_resources(self):
        with lm_audit.audit_network({}, "/controller/batch", "sha256:image") as runtime:
            pass
        name = runtime["network_name"]
        self.existing = "\n".join([name, name + "-outbound", name + "-proxy"])
        self.calls.clear()
        self.inspect.side_effect = RuntimeError("identity mismatch")
        with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
            with lm_audit.audit_network({}, "/controller/batch", "sha256:image"):
                self.fail("Mismatched resources must not be adopted")
        self.assertFalse(any(call[0] in ("create", "rm") for call in self.calls))
        self.assertFalse(any(call[:2] == ("network", "rm") for call in self.calls))

    def test_controller_failure_still_cleans_up_when_no_auditors_remain(self):
        with self.assertRaisesRegex(ValueError, "controller failed"):
            with lm_audit.audit_network({}, "/controller/batch", "sha256:image"):
                raise ValueError("controller failed")
        self.assertIn(("rm", "-f", self.proxy_id), self.calls)

    def test_old_engine_has_no_less_restricted_fallback(self):
        self.version = "27.5.1"
        with self.assertRaisesRegex(RuntimeError, "Engine >=28"):
            with lm_audit.audit_network({}, "/controller/batch", "sha256:image"):
                self.fail("Old Docker must be rejected")
        self.assertEqual(len(self.calls), 1)

    def test_partial_setup_failure_removes_only_created_resources(self):
        original = self.docker

        def fail_outbound(*arguments):
            if arguments[:2] == ("network", "create") and arguments[-1].endswith("-outbound"):
                raise RuntimeError("outbound failed")
            if arguments[:2] == ("network", "inspect"):
                return json.dumps([{"Containers": {}}])
            return original(*arguments)

        with mock.patch.object(lm_audit, "_docker", side_effect=fail_outbound):
            with self.assertRaisesRegex(RuntimeError, "outbound failed"):
                with lm_audit.audit_network({}, "/controller/batch", "sha256:image"):
                    self.fail("Setup must fail")
        self.assertIn(("network", "rm", self.internal_id), self.calls)
        self.assertNotIn(("network", "rm", self.outbound_id), self.calls)
        self.assertNotIn(("rm", "-f", self.proxy_id), self.calls)


class NetworkCheckTest(unittest.TestCase):
    def setUp(self):
        identity = json.dumps(["/controller/batch", "sha256:image", tuple(sorted(lm_audit.COPILOT_HOSTS))]).encode()
        self.name = "lm-audit-net-" + hashlib.sha256(identity).hexdigest()[:16]
        self.runtime = {"network_name": self.name, "proxy_url": "http://audit-egress:3128"}
        common = {
            "Driver": "bridge", "EnableIPv6": False,
            "Labels": {lm_audit.OWNER_LABEL: self.name, lm_audit.POLICY_LABEL: "policy-hash"},
            "IPAM": {"Config": [{"Gateway": "172.31.0.1"}]},
        }
        self.internal = {
            **common, "Internal": True, "Options": {lm_audit.ISOLATED_OPTION: "isolated"},
            "Containers": {"proxy-id": {}},
        }
        self.outbound = {**common, "Internal": False, "Options": {}, "Containers": {"proxy-id": {}}}
        self.proxy = {
            "Id": "proxy-id", "Image": "sha256:image", "State": {"Running": True},
            "HostConfig": {
                "Privileged": False, "ReadonlyRootfs": True, "CapDrop": ["ALL"],
                "SecurityOpt": ["no-new-privileges"], "PortBindings": {},
                "Sysctls": {"net.ipv4.ip_forward": "0", "net.ipv6.conf.all.disable_ipv6": "1"},
            },
            "Config": {
                "Labels": {
                    lm_audit.OWNER_LABEL: self.name, lm_audit.POLICY_LABEL: "policy-hash",
                    lm_audit.OUTPUT_LABEL: "/controller/batch",
                },
                "Entrypoint": ["/opt/python/bin/python"],
                "Cmd": [
                    "-B", "/lm_audit.py", "--serve", "--log", "/decisions.jsonl",
                    "--allowed-hosts", *sorted(lm_audit.COPILOT_HOSTS),
                ],
            },
            "NetworkSettings": {"Networks": {self.name: {}, self.name + "-outbound": {}}},
            "Mounts": [
                {"Type": "bind", "Source": source, "Destination": target, "RW": writable}
                for source, target, writable in (
                    (lm_audit.sys.prefix, "/opt/python", False),
                    (os.path.abspath(lm_audit.__file__), "/lm_audit.py", False),
                    ("/controller/batch/network/decisions.jsonl", "/decisions.jsonl", True),
                )
            ],
        }
        self.audit = {
            "Config": {"Labels": {lm_audit.OWNER_LABEL: self.name}}, "Image": "sha256:image",
            "HostConfig": self.proxy["HostConfig"],
            "NetworkSettings": {"Networks": {self.name: {}}},
        }
        self.calls, self.exit_code, self.prior_probe = [], "0", None
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch("builtins.open", mock.mock_open()))
        self.stack.enter_context(mock.patch.object(lm_audit.os, "makedirs"))
        self.stack.enter_context(mock.patch.object(lm_audit, "_policy_digest", return_value="policy-hash"))
        self.stack.enter_context(mock.patch.object(lm_audit, "_docker", side_effect=self.docker))
        self.run = self.stack.enter_context(mock.patch.object(lm_audit.subprocess, "run"))

    def docker(self, *arguments):
        self.calls.append(arguments)
        if arguments[:2] == ("container", "ls"):
            return self.prior_probe["Name"] if self.prior_probe else ""
        if arguments[:2] == ("network", "inspect"):
            return json.dumps([self.internal if arguments[-1] == self.name else self.outbound])
        if arguments[0] == "inspect":
            if self.prior_probe and arguments[-1] == self.prior_probe["Name"]:
                return json.dumps([self.prior_probe])
            if arguments[-1] == "live-auditor":
                return json.dumps([self.audit])
            return self.exit_code if arguments[-1] == "probe-id" else json.dumps([self.proxy])
        return "probe-id" if arguments[0] == "create" else ""

    def test_check_runs_only_on_internal_network_and_cleans_owned_probe(self):
        lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        command = next(call for call in self.calls if call[0] == "create")
        self.assertEqual(command[command.index("--network") + 1], self.name)
        self.assertIn("--probe", command)
        self.assertNotIn("--serve", command)
        self.assertFalse(any("TOKEN" in argument for argument in command))
        self.assertIn(("rm", "-f", "probe-id"), self.calls)

    def test_plain_internal_bridge_fails_before_probe(self):
        self.internal["Options"] = {}
        with self.assertRaisesRegex(RuntimeError, "topology"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.run.assert_not_called()

    def test_routing_or_privileged_proxy_is_rejected(self):
        for field, value in (("Privileged", True), ("CapAdd", ["NET_ADMIN"]), ("PortBindings", {"3128/tcp": [{}]})):
            with self.subTest(field=field):
                previous = dict(self.proxy["HostConfig"])
                self.proxy["HostConfig"][field] = value
                with self.assertRaisesRegex(RuntimeError, "topology"):
                    lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
                self.proxy["HostConfig"] = previous
        self.proxy["HostConfig"]["Sysctls"]["net.ipv4.ip_forward"] = "1"
        with self.assertRaisesRegex(RuntimeError, "topology"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.run.assert_not_called()

    def test_probe_timeout_and_failure_remove_only_owned_probe(self):
        self.run.side_effect = subprocess.TimeoutExpired("docker", 180)
        with self.assertRaises(subprocess.TimeoutExpired):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.assertIn(("rm", "-f", "probe-id"), self.calls)
        self.run.side_effect = None
        self.exit_code = "1"
        with self.assertRaisesRegex(RuntimeError, "probes failed"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")

    def test_live_owned_auditors_are_permitted_but_unknown_endpoints_are_not(self):
        self.internal["Containers"]["live-auditor"] = {}
        lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.audit["Config"]["Labels"] = {}
        with self.assertRaisesRegex(RuntimeError, "Unowned"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")

    def test_interrupted_probe_recovery_never_removes_a_running_probe(self):
        lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        command = next(call for call in self.calls if call[0] == "create")
        self.prior_probe = {
            **self.audit, "Id": "prior-probe-id", "State": {"Running": True},
            "Name": command[command.index("--name") + 1],
            "Config": {
                "Labels": {lm_audit.OWNER_LABEL: self.name, lm_audit.POLICY_LABEL: "policy-hash"},
                "Entrypoint": ["/opt/python/bin/python"],
                "Cmd": list(command[command.index("sha256:image") + 1:]),
            },
        }
        self.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "still running"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.assertFalse(any(call[0] in ("create", "rm") for call in self.calls))
        self.prior_probe["State"]["Running"] = False
        lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.assertIn(("rm", "prior-probe-id"), self.calls)

    def test_changed_proxy_policy_command_or_mount_prevents_adoption(self):
        self.proxy["Config"]["Labels"][lm_audit.POLICY_LABEL] = "stale-policy"
        with self.assertRaisesRegex(RuntimeError, "identity"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.proxy["Config"]["Labels"][lm_audit.POLICY_LABEL] = "policy-hash"
        self.proxy["Config"]["Cmd"].append("api.github.com")
        with self.assertRaisesRegex(RuntimeError, "identity"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.proxy["Config"]["Cmd"].pop()
        self.proxy["Mounts"][1]["RW"] = True
        with self.assertRaisesRegex(RuntimeError, "identity"):
            lm_audit.check_network({}, self.runtime, "/controller/check", "sha256:image")
        self.run.assert_not_called()


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.hosts = ("api.githubcopilot.com",)
        self.files = {
            "/proc/net/route": "Iface Destination Gateway\neth0 001F11AC 00000000\n",
            "/proc/sys/net/ipv6/conf/all/disable_ipv6": "1\n",
        }
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.output = self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(mock.patch(
            "builtins.open", side_effect=lambda path: io.StringIO(self.files[path]),
        ))
        self.connect = self.stack.enter_context(mock.patch.object(
            socket, "create_connection", side_effect=OSError("no route"),
        ))
        self.resolve = self.stack.enter_context(mock.patch.object(
            socket, "getaddrinfo", side_effect=socket.gaierror("external DNS disabled"),
        ))
        self.tls = self.stack.enter_context(mock.patch.object(lm_audit.ssl, "create_default_context"))
        self.proxy = self.stack.enter_context(mock.patch.object(
            lm_audit, "_proxy_connection",
            side_effect=lambda url, target: (
                mock.MagicMock(), 200 if target == self.hosts[0] + ":443" else 403,
            ),
        ))

    def test_complete_probe_requires_verified_tls_and_explicit_denials(self):
        lm_audit._probe("http://audit-egress:3128", self.hosts, ["172.31.0.1"])
        self.tls.return_value.wrap_socket.assert_called_once()
        self.assertEqual(
            self.tls.return_value.wrap_socket.call_args.kwargs["server_hostname"],
            "api.githubcopilot.com",
        )
        events = [json.loads(line) for line in self.output.getvalue().splitlines()]
        denied = {event["target"] for event in events if event["check"] == "proxy-deny"}
        self.assertIn("huggingface.co:443", denied)
        self.assertIn("github.com:443", denied)
        self.assertIn("api.github.com:443", denied)
        direct = {call.args[0] for call in self.connect.call_args_list}
        self.assertIn(("169.254.169.254", 80), direct)
        self.assertIn(("172.31.0.1", 2375), direct)

    def test_default_route_or_ipv6_fails_before_connecting(self):
        self.files["/proc/net/route"] += "eth0 00000000 011F11AC\n"
        with self.assertRaisesRegex(RuntimeError, "default IPv4 route"):
            lm_audit._probe("http://audit-egress:3128", self.hosts, [])
        self.proxy.assert_not_called()
        self.files["/proc/net/route"] = "Iface Destination Gateway\n"
        self.files["/proc/sys/net/ipv6/conf/all/disable_ipv6"] = "0\n"
        with self.assertRaisesRegex(RuntimeError, "IPv6 enabled"):
            lm_audit._probe("http://audit-egress:3128", self.hosts, [])
        self.proxy.assert_not_called()

    def test_proxy_failure_does_not_count_as_policy_denial(self):
        self.proxy.side_effect = lambda url, target: (
            mock.MagicMock(), 200 if target == self.hosts[0] + ":443" else 502,
        )
        with self.assertRaisesRegex(RuntimeError, "did not explicitly deny"):
            lm_audit._probe("http://audit-egress:3128", self.hosts, [])

    def test_external_dns_resolution_is_a_bypass(self):
        self.resolve.side_effect = None
        self.resolve.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))]
        with self.assertRaisesRegex(RuntimeError, "External DNS bypass"):
            lm_audit._probe("http://audit-egress:3128", self.hosts, [])
        self.connect.assert_not_called()

    def test_any_direct_connection_is_a_bypass(self):
        self.connect.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "Direct network bypass"):
            lm_audit._probe("http://audit-egress:3128", self.hosts, [])
        self.connect.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
