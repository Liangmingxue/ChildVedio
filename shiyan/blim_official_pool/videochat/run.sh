#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runtime/cache runtime/tmp
exec 9>runtime/run.lock
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/runtime/cache" TMPDIR="$PWD/runtime/tmp"
unset ALL_PROXY all_proxy HF_HUB_OFFLINE HF_ENDPOINT
download_python=/home/omnisky/miniconda3/envs/chart-vllm/bin/python
python="$PWD/runtime/venv/bin/python"
printf 'downloading\n' > runtime/status
trap 'printf "failed\n" > runtime/status' ERR
if [[ $# -eq 1 ]]; then
    while kill -0 "$1" 2>/dev/null; do sleep 10; done
fi
"$download_python" -Bu fetch.py
feature_dir="$PWD/assets/data/ActivityNet"
if [[ ! -f runtime/features_complete ]]; then
    cat "$feature_dir/features.tar.gz.partaa" "$feature_dir/features.tar.gz.partab" | "$python" -Bu extract_features.py
    touch runtime/features_complete
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf 'smoke\n' > runtime/status
CUDA_VISIBLE_DEVICES=0 "$python" -Bu score_v5.py --shard 0 --smoke
printf 'scoring\n' > runtime/status
CUDA_VISIBLE_DEVICES=0 "$python" -Bu score_v5.py --shard 0 > shard0.log 2>&1 &
worker0=$!
CUDA_VISIBLE_DEVICES=1 "$python" -Bu score_v5.py --shard 1 > shard1.log 2>&1 &
worker1=$!
wait "$worker0"
wait "$worker1"
"$python" -Bu score_v5.py
printf 'complete\n' > runtime/status
