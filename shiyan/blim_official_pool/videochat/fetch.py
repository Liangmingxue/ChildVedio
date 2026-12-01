"""Fetch the official checkpoint and BLiM ActivityNet feature archive."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent / "assets"
MODEL = "OpenGVLab/VideoChat-Flash-Qwen2-7B_res448"
DATA = "ikodoh/BLiM-Data"


def model():
    snapshot_download(MODEL, local_dir=ROOT / "model", token=False,
                      ignore_patterns=["training_args.bin", "trainer_state.json"],
                      max_workers=4)


def feature_part(suffix):
    return hf_hub_download(DATA, f"data/ActivityNet/features.tar.gz.part{suffix}",
                           repo_type="dataset", local_dir=ROOT, token=False)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(model)] + [pool.submit(feature_part, suffix) for suffix in ("aa", "ab")]
        for task in tasks:
            print(task.result(), flush=True)
