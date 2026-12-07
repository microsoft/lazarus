#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
    echo "Usage: bash experiments/sec6_lazarus_detection/run.sh --manifest <checkpoints.json> [extra args]" >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

export CUDA_VISIBLE_DEVICES=""
cd "$REPOSITORY"
exec python -m lazarus.detect.detect "$@"
