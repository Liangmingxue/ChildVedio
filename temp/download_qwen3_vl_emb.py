"""Download Qwen3-VL-Embedding-2B and Qwen3-VL-Embedding-8B via domestic mirror (hf-mirror.com)
with explicit HTTP Range byte-level resume (.part files), multi-file concurrency, and lock safety.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MIRROR = "https://hf-mirror.com"
MODEL_ROOT = Path("/media/omnisky/11D1C4300244251B1/xlm/model")
MODELS = [
    ("Qwen/Qwen3-VL-Embedding-2B", MODEL_ROOT / "Qwen3-VL-Embedding-2B"),
    ("Qwen/Qwen3-VL-Embedding-8B", MODEL_ROOT / "Qwen3-VL-Embedding-8B"),
]
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB


def _clean_proxy_env() -> None:
    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)


def fetch_repo_manifest(repo_id: str) -> list[dict]:
    url = f"{MIRROR}/api/models/{repo_id}/tree/main?recursive=true"
    last_err = None
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                items = json.loads(resp.read().decode("utf-8"))
                return [x for x in items if x.get("type") == "file"]
        except Exception as err:
            last_err = err
            time.sleep(min(2.0 * (attempt + 1), 15.0))
    raise RuntimeError(f"Failed to fetch manifest for {repo_id} from {MIRROR}: {last_err}")


def download_file_resumable(repo_id: str, rel_path: str, expected_size: int, target_root: Path) -> str:
    dest = target_root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        return f"SKIP {rel_path} ({dest.stat().st_size / 1e6:.1f} MB)"

    part = dest.with_name(dest.name + ".part")
    url = f"{MIRROR}/{repo_id}/resolve/main/{rel_path}?download=true"
    last_err = None

    for attempt in range(40):
        offset = part.stat().st_size if part.is_file() else 0
        if expected_size > 0 and offset == expected_size:
            part.replace(dest)
            return f"DONE {rel_path} ({expected_size / 1e6:.1f} MB)"
        if expected_size > 0 and offset > expected_size:
            part.unlink(missing_ok=True)
            offset = 0

        headers = {"User-Agent": "Mozilla/5.0"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                code = resp.getcode()
                mode = "ab" if (offset > 0 and code == 206) else "wb"
                if mode == "wb":
                    offset = 0
                t_last = time.time()
                written = offset
                with part.open(mode) as f:
                    while True:
                        buf = resp.read(CHUNK_SIZE)
                        if not buf:
                            break
                        f.write(buf)
                        written += len(buf)
                        now = time.time()
                        if expected_size > 100_000_000 and now - t_last >= 15.0:
                            pct = 100.0 * written / expected_size
                            print(
                                f"  [{repo_id.split('/')[-1]}] {rel_path}: "
                                f"{written / 1e9:.2f}/{expected_size / 1e9:.2f} GB ({pct:.1f}%)",
                                flush=True,
                            )
                            t_last = now

            final_sz = part.stat().st_size if part.is_file() else 0
            if expected_size <= 0 or final_sz == expected_size:
                part.replace(dest)
                return f"DONE {rel_path} ({final_sz / 1e6:.1f} MB)"
        except Exception as err:
            last_err = err
            cur_sz = part.stat().st_size if part.is_file() else 0
            print(
                f"  [retry {attempt + 1}/40] {rel_path} paused at {cur_sz / 1e6:.1f} MB ({type(err).__name__}: {err})",
                flush=True,
            )
            time.sleep(min(3.0 * (attempt + 1), 20.0))

    raise RuntimeError(f"Exhausted retries for {repo_id}/{rel_path}: {last_err}")


def verify_model_complete(target_dir: Path) -> bool:
    if not (target_dir / "config.json").is_file():
        return False
    idx_file = target_dir / "model.safetensors.index.json"
    single_file = target_dir / "model.safetensors"
    if idx_file.is_file():
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        shards = sorted(set(idx["weight_map"].values()))
        return all((target_dir / s).is_file() and (target_dir / s).stat().st_size > 1_000_000 for s in shards)
    return single_file.is_file() and single_file.stat().st_size > 500_000_000


def ensure_models_downloaded(max_workers: int = 4) -> None:
    _clean_proxy_env()
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = MODEL_ROOT / ".qwen3_vl_emb_download.lock"
    with lock_path.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        for repo_id, target_dir in MODELS:
            t0 = time.time()
            manifest = fetch_repo_manifest(repo_id)
            total_gb = sum(int(x.get("size") or 0) for x in manifest) / 1e9
            print(f"[mirror-dl] {repo_id} -> {target_dir} ({len(manifest)} files, {total_gb:.2f} GB) via {MIRROR}", flush=True)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(
                        download_file_resumable,
                        repo_id,
                        item["path"],
                        int(item.get("size") or item.get("lfs", {}).get("size") or 0),
                        target_dir,
                    ): item["path"]
                    for item in manifest
                }
                for fut in as_completed(futs):
                    msg = fut.result()
                    if not msg.startswith("SKIP"):
                        print(f"  {msg}", flush=True)
            if not verify_model_complete(target_dir):
                raise RuntimeError(f"Integrity verification failed for {target_dir}")
            print(f"[mirror-dl] Verified {repo_id} complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ensure_models_downloaded(max_workers=4)
    print("[mirror-dl] All Qwen3-VL-Embedding models downloaded and verified!", flush=True)
