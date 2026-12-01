#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$PWD/shiyan/blim_official_pool/run/cache" TMPDIR="$PWD/shiyan/blim_official_pool/run/tmp"
export HF_HOME="$XDG_CACHE_HOME/hf" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export VLLM_RPC_BASE_PATH="shiyan/blim_official_pool/run/tmp"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec 9>shiyan/blim_official_pool/run/aligned.lock
flock -n 9
exec /home/omnisky/miniconda3/envs/chart-vllm/bin/python -Bu "shiyan/blim_official_pool/run.py" "$@"
