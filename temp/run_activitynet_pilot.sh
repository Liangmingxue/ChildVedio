#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

runtime=/home/omnisky/miniconda3/envs/chart-vllm
export CUDA_HOME=/usr/local/cuda-12.2
export FLASHINFER_NVCC=/usr/local/cuda-12.2/bin/nvcc
export PATH="$CUDA_HOME/bin:$runtime/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/data/models/router-python-deps:$PWD/data/msrvtt/source/python-deps:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$runtime/lib:$runtime/lib/python3.12/site-packages/nvidia/cu13/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy

work_dir=outputs/activitynet_1k_qwen3vl8b
mkdir -p "$work_dir"

gpu0_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu1_uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)

echo "[1/3] Running ActivityNet 1K CLIP4Clip coarse paragraph retrieval on GPU 0..."
CUDA_VISIBLE_DEVICES="$gpu0_uuid" "$runtime/bin/python" -Bu temp/activitynet_clip4clip.py \
  --config configs/activitynet.yaml --split test --device cuda:0 --mode clause_frame_max

echo "[2/3] Launching frozen Qwen3-VL-8B-Instruct-FP8 verifier on GPU 1 (port 8026)..."
model=/media/omnisky/11D1C4300244251B1/xlm/model/Qwen3-VL-8B-Instruct-FP8
CUDA_VISIBLE_DEVICES="$gpu1_uuid" "$runtime/bin/vllm" serve "$model" \
  --host 127.0.0.1 \
  --port 8026 \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --trust-remote-code \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.88 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --limit-mm-per-prompt '{"image":16,"video":0}' \
  --max-logprobs 20 >"$work_dir/vlm_server.log" 2>&1 &
server=$!
trap 'status=$?; kill -TERM "$server" 2>/dev/null || true; echo "$status" > "$work_dir/pilot_exit_code"' EXIT

until curl -fsS --max-time 2 http://127.0.0.1:8026/health >/dev/null 2>&1; do
  kill -0 "$server"
  sleep 3
done
echo "[2/3] VLM server healthy on 127.0.0.1:8026."

echo "[3/3] Running Stage 0 (Yes/No) + Stage 1 (Zero-shot 3B Counterfactual Forced-Choice) Pilot..."
CUDA_VISIBLE_DEVICES="$gpu0_uuid" "$runtime/bin/python" -Bu temp/run_activitynet_pilot.py \
  --config configs/activitynet.yaml --split test --n "${PILOT_N:-1000}" --k 16 --gpu_local cuda:0
