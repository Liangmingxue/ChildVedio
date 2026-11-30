"""Unattended background coordinator: waits for Stage 15 (3,000-query VLM collection)
to finish and release GPU 1, then automatically runs Stage 16 (LoRA-JEV + GRPO + NP-CRC
+ full ActivityNet 1K evaluation) to completion without manual intervention.
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_FILE = ROOT / "outputs/activitynet_1k_qwen3vl8b/router_data/router_data_3000_summary.json"
DATA_FILE = ROOT / "outputs/activitynet_1k_qwen3vl8b/router_data/router_data_3000.jsonl"
LOG_DIR = ROOT / "outputs/activitynet_1k_qwen3vl8b/choice1_jev_grpo"
RUN_LOG = LOG_DIR / "run.log"


def port_in_use(port: int = 8026) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print("[chain] Waiting for Stage 15 (router_data_3000_summary.json) to complete...", flush=True)
    while not SUMMARY_FILE.is_file():
        time.sleep(10.0)

    # Ensure Stage 15's vLLM server on port 8026 has fully exited and released GPU 1 VRAM
    for _ in range(30):
        if not port_in_use(8026):
            break
        time.sleep(3.0)
    time.sleep(5.0)

    n_lines = sum(1 for line in DATA_FILE.open("r", encoding="utf-8") if line.strip())
    if n_lines != 3000:
        raise RuntimeError(f"Expected 3000 rows in {DATA_FILE}, got {n_lines}")
    print(f"[chain] Stage 15 verified ({n_lines} rows) and GPU 1 port 8026 is free. Launching Stage 16...", flush=True)

    python_bin = "/home/omnisky/miniconda3/envs/chart-vllm/bin/python"
    cmd = [
        python_bin, "-u", str(ROOT / "scripts/16_train_anet_jev_and_grpo.py"),
        "--config", "configs/activitynet.yaml",
        "--grpo_steps", "240",
        "--grpo_eval_every", "60",
        "--autostart_vlm",
        "--vlm_gpu", "1",
        "--vlm_port", "8026",
    ]
    with RUN_LOG.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(rc)
    print("[chain] Stage 16 completed successfully!", flush=True)


if __name__ == "__main__":
    main()
