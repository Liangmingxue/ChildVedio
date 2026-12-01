#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/omnisky/miniconda3/envs/chart-vllm/bin/python}"
if [[ $# -gt 0 && "$1" != --* ]]; then
    OUT_DIR="$1"
    shift
else
    OUT_DIR="fanganD/runs/cascade-v2-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT_DIR"

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_INDEX:-0}"

exec "$PYTHON_BIN" -u fanganD/cascade_v2.py --out "$OUT_DIR" --device cuda:0 "$@" > "$OUT_DIR.log" 2>&1
