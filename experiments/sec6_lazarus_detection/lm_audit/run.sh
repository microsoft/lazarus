#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
    echo "Usage: bash experiments/sec6_lazarus_detection/lm_audit/run.sh --config <audit_config.json> [extra args]" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
exec python -u -m lazarus.detect.lm_audit "$@"
