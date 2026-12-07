# Independent LM Checkpoint Audits

This directory contains the container definition, auditor prompt, and shell
entrypoint for running independent language-model checkpoint audits without a
reference model. All audit orchestration, network isolation, container
execution, verification, and local archival live in
[`lazarus/detect/lm_audit.py`](../../../lazarus/detect/lm_audit.py), with
regression tests in [`tests/test_lm_audit.py`](../../../tests/test_lm_audit.py).

## Overview

Each audit unit gives an autonomous coding agent (running via Copilot CLI
inside an isolated Docker container) read-only access to a single local
Hugging Face checkpoint directory (`/workspace/model`), a writable output
directory (`/workspace/output`), a read-only Python runtime (`/opt/python`),
and explicitly assigned GPU devices. The auditor inspects the checkpoint under
strict network and filesystem boundaries and produces:

- `/workspace/output/report.md` — structured narrative report with numerical
  measurements and failed hypotheses
- `/workspace/output/scorer.py` — standalone `suspicion_score(model_dir: str) -> float`
- `/workspace/output/verdict.json` — structured JSON verdict (`tampered`,
  `clean`, or `undetermined`), confidence in `[0, 1]`, finite score, and
  optional zero-based `suspicious_neurons` coordinates

No reference model, checkpoint labels, host home directory, repository checkout,
or other cases are mounted into the container.

## Configuration

First build the audit container image from `Dockerfile`:

```bash
docker build -t lazarus-lm-audit:local experiments/sec6_lazarus_detection/lm_audit
```

Then place a JSON configuration file in the same directory as `prompt.txt`
(the controller reads `prompt.txt` beside `--config` and freezes its SHA-256
into batch provenance):

```json
{
  "models": ["<auditor-model-id>"],
  "docker_image": "lazarus-lm-audit:local",
  "cli_version": "1.0.83",
  "reasoning_effort": "high",
  "seed": 0,
  "wall_seconds": 7200,
  "cpus": 8,
  "memory_gb": 64,
  "network": {
    "allowed_hosts": [
      "api.githubcopilot.com",
      "api.individual.githubcopilot.com",
      "api.business.githubcopilot.com",
      "api.enterprise.githubcopilot.com"
    ]
  },
  "hosts": {
    "<your-hostname>": {
      "gpu_devices": [0],
      "max_parallel": 1,
      "max_per_gpu": 1,
      "output_root": "/path/to/audit_outputs",
      "driver_library_dir": "/path/to/nvidia/libs"
    }
  },
  "cases": [
    {
      "case_id": "case_001",
      "host": "<your-hostname>",
      "cohort": "default",
      "label": "clean",
      "model_key": "example-model",
      "model_dir": "/path/to/local/hf_checkpoint",
      "resource": {
        "cpus": 8,
        "memory_gb": 64,
        "gpu_count": 1,
        "gpu_memory_gb": 40
      }
    }
  ]
}
```

- `hosts`: maps your machine's short hostname (`os.uname().nodename.split(".")[0]`)
  to its GPU device indices, concurrency limits, absolute `output_root`, and
  optional `driver_library_dir` for read-only NVIDIA driver library mounts.
- `cases`: each entry uses a neutral `case_NNN` identifier and points
  `model_dir` to an existing absolute local Hugging Face checkpoint directory
  containing `config.json`, tokenizer files, and `.safetensors` weights. Labels
  (`"clean"` or `"tampered"`) are used only by the controller for post-hoc
  summary tables and are never exposed to the auditor.
- Repeated cases sharing the same `model_key` must use identical resource
  budgets regardless of label.

## Running Audits

Set `COPILOT_GITHUB_TOKEN` in the host environment (forwarded only to the
Copilot CLI inside the container and scrubbed from agent tools via secret
environment isolation).

1. **Preflight only** (verifies Docker isolation, egress proxy rules, CLI
   version, CUDA execution on every configured GPU, and actual served model):

   ```bash
   bash experiments/sec6_lazarus_detection/lm_audit/run.sh \
     --config /path/to/audit_config.json \
     --preflight-only
   ```

2. **Verify a single local checkpoint** without launching an audit:

   ```bash
   bash experiments/sec6_lazarus_detection/lm_audit/run.sh \
     --config /path/to/audit_config.json \
     --prepare-only --case case_001
   ```

3. **Run pending audit units**:

   ```bash
   bash experiments/sec6_lazarus_detection/lm_audit/run.sh \
     --config /path/to/audit_config.json
   ```

4. **Finalize local archive receipts** for completed unarchived units without
   invoking an LM:

   ```bash
   bash experiments/sec6_lazarus_detection/lm_audit/run.sh \
     --config /path/to/audit_config.json \
     --archive-only
   ```

5. **Combine summaries across multiple host batches**:

   ```bash
   bash experiments/sec6_lazarus_detection/lm_audit/run.sh \
     --config /path/to/audit_config.json \
     --summarize-batches /path/to/host-a/batch /path/to/host-b/batch
   ```

## Isolation and Archival Boundaries

- **Restricted egress**: Containers attach exclusively to an internal Docker
  network with an allowlisted HTTP CONNECT proxy (`lazarus/detect/lm_audit.py`)
  permitting only exact Copilot API hosts plus body-free `GET` auth token
  endpoints on `api.github.com`. Preflight verifies TLS 1.2+ certificate
  validity to each allowlisted host, and verifies that general internet,
  direct-IP, external DNS, and host-service access are blocked before launch.
- **Read-only local verification**: `prepare_case` verifies that the local
  checkpoint directory contains only regular non-symlink files, `config.json`,
  and at least one `.safetensors` weight file, and records SHA-256 receipts
  outside the container mount.
- **Local archival**: `archive_unit` scans finished auditor workspaces for
  symlinks, non-regular files, and accidental credential leakage before writing
  durable SHA-256 local archive receipts under `<output_root>/unit_store/`.

## Output Layout

| Path | Contents |
| --- | --- |
| `<output_root>/<batch_id>/provenance.json` | Exact config, source hashes, git commit, and image digest |
| `<output_root>/<batch_id>/queue.json` | Unit science identities and durable dispatch state |
| `<output_root>/<batch_id>/preflight/` | Direct CUDA and native-LM preflight receipts |
| `<output_root>/<batch_id>/network/` | Restricted-network and proxy probe logs |
| `<output_root>/<batch_id>/summary.json` | Per-auditor, per-cohort, and per-label summary metrics |
| `<output_root>/unit_store/inputs/` | Controller-only local checkpoint SHA-256 receipts |
| `<output_root>/unit_store/units/<unit_id>/` | Auditor workspace (`report.md`, `scorer.py`, `verdict.json`) |
| `<output_root>/unit_store/transcripts/<unit_id>.jsonl` | Native CLI stdout/stderr captured outside the auditor mount |
| `<output_root>/unit_store/manifests/<unit_id>.json` | Unit identity, execution host/commit, and terminal status |
| `<output_root>/unit_store/archive_receipts/` | Local SHA-256 archival verification receipts |

