#!/usr/bin/env bash
set -euo pipefail
run=$(dirname "$(realpath "$0")")
exec >>"$run/workflow.log" 2>&1
exec 9>"$run/lock"
flock -n 9
runtime=/home/omnisky/miniconda3/envs/chart-vllm
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.2 FLASHINFER_NVCC=/usr/local/cuda-12.2/bin/nvcc
export PATH="$CUDA_HOME/bin:$runtime/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/data/models/router-python-deps:$PWD/data/msrvtt/source/python-deps"
export LD_LIBRARY_PATH="$runtime/lib:$runtime/lib/python3.12/site-packages/nvidia/cu13/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
server=
stop_server() {
    if [[ -n "$server" ]]; then
        kill -TERM "$server" 2>/dev/null || :
        wait "$server" || :
        server=
    fi
}
trap 'rc=$?; stop_server; echo "$rc" > "$run/exit_code"' EXIT
if [[ ! -s "$run/samples.json" ]]; then
    "$runtime/bin/python" -u "$run/audit.py" generate
fi
model=/home/omnisky/xlm/newtask/charttrans-workspace/model/Qwen3-VL-8B-Instruct-FP8
"$runtime/bin/vllm" serve "$model" --host 127.0.0.1 --port 18026 --dtype bfloat16 --enable-prefix-caching --trust-remote-code --max-model-len 6144 --gpu-memory-utilization 0.78 --max-num-batched-tokens 4096 --max-num-seqs 32 --limit-mm-per-prompt '{"image":8,"video":0}' --max-logprobs 20 >"$run/verifier.log" 2>&1 &
server=$!
until curl -fsS --max-time 2 http://127.0.0.1:18026/health >/dev/null 2>&1; do kill -0 "$server"; sleep 2; done
"$runtime/bin/python" -u "$run/audit.py" score
stop_server
"$runtime/bin/python" -u "$run/audit.py" summarize
