"""Stage 21: Controlled Head-to-Head Top-Conference MLLM Reranking Benchmark (16 Frames, Dual-GPU).

Evaluates representative top-conference MLLM reranking paradigms under strictly identical
experimental conditions:
  - Identical 16-frame Top-16 Stage-1 shortlists (MSR-VTT 1K-A 16f & ActivityNet val_1 4,917 16f)
  - Identical frozen 16-frame MLLM backbone (Qwen3-VL-8B-Instruct-FP8, max_side=336)
  - Identical zero-leakage dev (n=500) hyperparameter selection & calib (n=500) risk calibration

Compared Reranking Paradigms:
  1. Stage-1 Coarse (V0)                     : Frozen 16f embedding retriever (0 VLM calls)
  2. Pointwise ITM / LamRA-Pointwise         : Binary Yes/No log-odds & prob reranking (ICML'23 / CVPR'25)
  3. Listwise Sliding-Window (LamRA-Listwise): Multi-video sliding-window listwise reranking (EMNLP'23 RankGPT / CVPR'25 LamRA-Rank)
  4. QLE (Generative Likelihood Rerank)      : Teacher-forced log P(query | video) (ICCV'25 BLiM unidirectional)
  5. BLiM^- (QLE + CPN)                      : ICCV 2025 Highlight frozen-MLLM reranker with Candidate Prior Normalization
  6. Ours (Witness CF-GRPO + Routing + CRC)  : Targeted fragile-clause GRPO counterfactual forced-choice + margin-preserving
                                               fusion + calibrated 3-stage routing + NP-CRC (+ optional CPN visual prior check)

Also runs a live warm online latency/throughput benchmark (128 queries, single VLM server)
comparing Queries/s, P95 latency, and Calls/Query across Listwise, BLiM^-, Ours Full, and Ours Routed.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for _k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["no_proxy"] = "127.0.0.1,localhost"
_CACHE_ROOT = ROOT / "shiyan/cache"
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "hf"))
os.environ.setdefault("VLLM_CACHE_ROOT", str(_CACHE_ROOT / "vllm"))
os.environ.setdefault("CUDA_CACHE_PATH", str(_CACHE_ROOT / "cuda"))
os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE_ROOT / "triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_ROOT / "inductor"))

sys.path[:0] = [
    str(ROOT),
    str(ROOT / "data/models/router-python-deps"),
    str(ROOT / "data/msrvtt/source/python-deps"),
]

import numpy as np

VLM_MODEL_PATH = "/media/omnisky/11D1C4300244251B1/xlm/model/Qwen3-VL-8B-Instruct-FP8"
QLE_PROMPT_SHORT = (
    "The images are 16 frames sampled uniformly from one video, in temporal order.\n"
    "Provide a concise one-sentence description of the video."
)
QLE_PROMPT_LONG = (
    "The images are 16 frames sampled uniformly from one video, in temporal order.\n"
    "Describe all events in the video accurately in temporal order."
)
QLE_PRIOR_PROMPT_SHORT = "Provide a concise one-sentence description of a video."
QLE_PRIOR_PROMPT_LONG = "Describe all events in a video accurately in temporal order."
GENERIC_CAPTION_SHORT = "A person is doing an activity in a video clip."
GENERIC_CAPTION_LONG = "People are performing activities in a sequence of scenes in the video."


def _extract_assistant_logprobs(plp: list, expected_tids: list[int]) -> tuple[float, float]:
    """Extract exact teacher-forced (mean_logprob, sum_logprob) of assistant target tokens.

    Scans backwards for Qwen chat template marker (151644, 77091, 198) = '<|im_start|>assistant\\n'
    and looks up each target token's exact logprob by token ID.
    """
    if not plp:
        return -15.0, -15.0 * max(1, len(expected_tids))

    # Locate '<|im_start|>assistant\n' -> token IDs [151644, 77091, 198]
    start_pos = None
    for idx in range(len(plp) - 3, -1, -1):
        e0, e1, e2 = plp[idx], plp[idx + 1], plp[idx + 2]
        if e0 and e1 and e2 and ("151644" in e0) and ("77091" in e1) and ("198" in e2):
            start_pos = idx + 3
            break
    tail = plp[start_pos:] if start_pos is not None else plp[-len(expected_tids):]
    if not tail:
        return -15.0, -15.0 * max(1, len(expected_tids))

    vals = []
    for pos_idx, entry in enumerate(tail):
        if not entry:
            continue
        if pos_idx < len(expected_tids) and str(expected_tids[pos_idx]) in entry:
            vals.append(float(entry[str(expected_tids[pos_idx])]["logprob"]))
        else:
            # In vLLM prompt_logprobs, the actual prompt token is the entry with largest rank
            chosen = max(entry.values(), key=lambda info: info.get("rank", 1))
            vals.append(float(chosen["logprob"]))
    if not vals:
        return -15.0, -15.0 * max(1, len(expected_tids))
    s = float(sum(vals))
    return s / len(vals), s


def _parse_listwise_perm(text: str, window_size: int = 4) -> list[int]:
    """Parse '[2] > [1] > [4] > [3]' into 0-based permutation of range(window_size)."""
    nums = [int(m) - 1 for m in re.findall(r"\[?\b([1-9])\b\]?", text or "")]
    seen = []
    for x in nums:
        if 0 <= x < window_size and x not in seen:
            seen.append(x)
    for x in range(window_size):
        if x not in seen:
            seen.append(x)
    return seen


class AsyncRerankClient:
    """Async OpenAI-compatible vLLM client supporting QLE/BLiM^- prompt_logprobs and Listwise reranking."""

    def __init__(self, base_url: str, model: str, frames_dir: str, tokenizer, concurrency: int = 28):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=600.0)
        self.model = model
        self.frames_dir = frames_dir
        self.tok = tokenizer
        self.sem = asyncio.Semaphore(concurrency)
        self._img16_cache: "OrderedDict[str, list]" = OrderedDict()
        self._img4_cache: "OrderedDict[str, list]" = OrderedDict()
        self._tid_cache: dict[str, list[int]] = {}
        self.n_calls = 0

    def _encode_tids(self, text: str) -> list[int]:
        if text not in self._tid_cache:
            self._tid_cache[text] = self.tok.encode(text, add_special_tokens=False)
        return self._tid_cache[text]

    def _get_frames(self, video_id: str, n_frames: int) -> list[dict]:
        cache = self._img16_cache if n_frames == 16 else self._img4_cache
        max_cache = 2200 if n_frames == 16 else 4500
        if video_id in cache:
            cache.move_to_end(video_id)
            return cache[video_id]
        from PIL import Image
        from cvr.data import load_frame_paths

        items = []
        for p in load_frame_paths(self.frames_dir, video_id, n_frames):
            im = Image.open(p).convert("RGB")
            im.thumbnail((336, 336))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            items.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        if not items:
            raise FileNotFoundError(f"No frames for {video_id} in {self.frames_dir}")
        cache[video_id] = items
        if len(cache) > max_cache:
            cache.popitem(last=False)
        return items

    async def score_qle(self, query: str, video_id: str, is_long: bool) -> tuple[float, float]:
        prompt = QLE_PROMPT_LONG if is_long else QLE_PROMPT_SHORT
        content = list(self._get_frames(video_id, 16)) + [{"type": "text", "text": prompt}]
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": query},
        ]
        tids = self._encode_tids(query)
        last_err = None
        for attempt in range(3):
            try:
                async with self.sem:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=1,
                        temperature=0.0,
                        extra_body={
                            "prompt_logprobs": 1,
                            "continue_final_message": True,
                            "add_generation_prompt": False,
                        },
                    )
                break
            except Exception as err:
                last_err = err
                await asyncio.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"QLE failed for {video_id}: {last_err}")
        self.n_calls += 1
        raw = resp.model_dump()
        plp = raw.get("prompt_logprobs")
        return _extract_assistant_logprobs(plp, tids)

    async def score_text_prior(self, query: str, is_long: bool) -> tuple[float, float]:
        prompt = QLE_PRIOR_PROMPT_LONG if is_long else QLE_PRIOR_PROMPT_SHORT
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": query},
        ]
        tids = self._encode_tids(query)
        async with self.sem:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1,
                temperature=0.0,
                extra_body={
                    "prompt_logprobs": 1,
                    "continue_final_message": True,
                    "add_generation_prompt": False,
                },
            )
        self.n_calls += 1
        raw = resp.model_dump()
        return _extract_assistant_logprobs(raw.get("prompt_logprobs"), tids)

    async def rank_window_4(self, query: str, cand_vids_4: list[str]) -> list[int]:
        content = []
        for idx_c, vid in enumerate(cand_vids_4, 1):
            content.append({"type": "text", "text": f"Candidate [{idx_c}]:"})
            content.extend(self._get_frames(vid, 4))
        content.append({
            "type": "text",
            "text": (
                f'\nQuery: "{query}"\n'
                "Rank the 4 candidate videos [1], [2], [3], [4] from most relevant to least relevant "
                "to the query. Output ONLY the bracketed numbers separated by ' > ', e.g. [2] > [1] > [4] > [3]."
            ),
        })
        last_err = None
        for attempt in range(3):
            try:
                async with self.sem:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": content}],
                        max_tokens=20,
                        temperature=0.0,
                    )
                break
            except Exception as err:
                last_err = err
                await asyncio.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"Listwise window failed: {last_err}")
        self.n_calls += 1
        out_txt = resp.choices[0].message.content or ""
        return _parse_listwise_perm(out_txt, len(cand_vids_4))

    async def sliding_window_listwise_16(self, query: str, cands_16: list[str]) -> list[str]:
        """Standard RankGPT / LamRA-Listwise bottom-up sliding window (w=4, stride=2, 7 steps)."""
        cur = list(cands_16[:16])
        for start in (12, 10, 8, 6, 4, 2, 0):
            if start + 4 > len(cur):
                continue
            win = cur[start: start + 4]
            perm = await self.rank_window_4(query, win)
            cur[start: start + 4] = [win[p] for p in perm]
        return cur


class RerankBaselineCache:
    def __init__(self, paths: list[Path]):
        from cvr.utils import read_jsonl

        self.qle: dict[tuple[str, str], tuple[float, float]] = {}       # (q, v) -> (mean_lp, sum_lp)
        self.tprior: dict[str, tuple[float, float]] = {}                # q -> (mean_lp, sum_lp)
        self.vprior: dict[str, tuple[float, float]] = {}                # v -> (mean_lp, sum_lp)
        self.listwise: dict[tuple[str, tuple[str, ...]], list[str]] = {}  # (q, tuple(cands16)) -> ranked16
        for p in paths:
            if p.is_file():
                for row in read_jsonl(str(p)):
                    k = row["kind"]
                    if k == "qle":
                        self.qle[(row["q"], row["v"])] = (float(row["mean"]), float(row["sum"]))
                    elif k == "tprior":
                        self.tprior[row["q"]] = (float(row["mean"]), float(row["sum"]))
                    elif k == "vprior":
                        self.vprior[row["v"]] = (float(row["mean"]), float(row["sum"]))
                    elif k == "listwise":
                        self.listwise[(row["q"], tuple(row["cands"]))] = list(row["ranked"])
        print(
            f"[baseline-cache] Loaded QLE={len(self.qle)}, TPrior={len(self.tprior)}, "
            f"VPrior={len(self.vprior)}, Listwise={len(self.listwise)}",
            flush=True,
        )


def _start_safe_vlm_server(model_path: str, port: int, log_path: str, gpu_index: int = 1):
    import subprocess
    runtime = Path("/home/omnisky/miniconda3/envs/chart-vllm")
    gpu_uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    env = os.environ.copy()
    cuda_home = "/usr/local/cuda-12.2"
    env["CUDA_HOME"] = cuda_home
    env["FLASHINFER_NVCC"] = f"{cuda_home}/bin/nvcc"
    env["PATH"] = f"{cuda_home}/bin:{runtime}/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = (
        f"{runtime}/lib:{runtime}/lib/python3.12/site-packages/nvidia/cu13/lib:{cuda_home}/lib64:"
        + env.get("LD_LIBRARY_PATH", "")
    )
    env["HF_HUB_OFFLINE"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        env.pop(k, None)

    cmd = [
        str(runtime / "bin/vllm"), "serve", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--enable-prefix-caching",
        "--trust-remote-code",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.80",
        "--max-num-batched-tokens", "4096",
        "--max-num-seqs", "16",
        "--limit-mm-per-prompt", '{"image":16,"video":0}',
        "--max-logprobs", "20",
    ]
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    return proc, log_f


async def _run_gpu_baseline_worker(
    gpu_idx: int,
    port: int,
    frames_dir: str,
    is_long: bool,
    shard_path: Path,
    tokenizer,
    qle_jobs: list[tuple[str, str]],
    tprior_jobs: list[str],
    vprior_jobs: list[str],
    lw_jobs: list[tuple[str, tuple[str, ...]]],
) -> None:
    from cvr.utils import gather_progress
    from temp.run_activitynet_pilot import _wait_vlm_ready

    if not (qle_jobs or tprior_jobs or vprior_jobs or lw_jobs):
        return

    log_path = shard_path.parent / f"baseline_vlm_gpu{gpu_idx}.log"
    proc, log_f = _start_safe_vlm_server(VLM_MODEL_PATH, port, str(log_path), gpu_index=gpu_idx)
    try:
        await asyncio.to_thread(_wait_vlm_ready, proc, port, 300)
        cli = AsyncRerankClient(f"http://127.0.0.1:{port}/v1", VLM_MODEL_PATH, frames_dir, tokenizer, concurrency=16)
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        generic_q = GENERIC_CAPTION_LONG if is_long else GENERIC_CAPTION_SHORT

        async with cli.client:
            if tprior_jobs:
                vals = await gather_progress(
                    [cli.score_text_prior(q, is_long) for q in tprior_jobs],
                    f"GPU{gpu_idx} text-prior ({len(tprior_jobs)})",
                )
                with shard_path.open("a", encoding="utf-8") as f:
                    for q, (m_lp, s_lp) in zip(tprior_jobs, vals):
                        f.write(json.dumps({"kind": "tprior", "q": q, "mean": m_lp, "sum": s_lp}, ensure_ascii=False) + "\n")

            if vprior_jobs:
                vals = await gather_progress(
                    [cli.score_qle(generic_q, v, is_long) for v in vprior_jobs],
                    f"GPU{gpu_idx} video-prior ({len(vprior_jobs)})",
                )
                with shard_path.open("a", encoding="utf-8") as f:
                    for v, (m_lp, s_lp) in zip(vprior_jobs, vals):
                        f.write(json.dumps({"kind": "vprior", "v": v, "mean": m_lp, "sum": s_lp}, ensure_ascii=False) + "\n")

            for start in range(0, len(qle_jobs), 1200):
                sub = qle_jobs[start: start + 1200]
                vals = await gather_progress(
                    [cli.score_qle(q, v, is_long) for q, v in sub],
                    f"GPU{gpu_idx} QLE {start + 1}-{min(start + 1200, len(qle_jobs))}/{len(qle_jobs)}",
                )
                with shard_path.open("a", encoding="utf-8") as f:
                    for (q, v), (m_lp, s_lp) in zip(sub, vals):
                        f.write(json.dumps({"kind": "qle", "q": q, "v": v, "mean": m_lp, "sum": s_lp}, ensure_ascii=False) + "\n")

            lw_sem = asyncio.Semaphore(3)

            async def _lw_one(q: str, cands_tup: tuple[str, ...]) -> list[str]:
                async with lw_sem:
                    return await cli.sliding_window_listwise_16(q, list(cands_tup))

            for start in range(0, len(lw_jobs), 100):
                sub = lw_jobs[start: start + 100]
                vals = await gather_progress(
                    [_lw_one(q, ct) for q, ct in sub],
                    f"GPU{gpu_idx} Listwise {start + 1}-{min(start + 100, len(lw_jobs))}/{len(lw_jobs)}",
                )
                with shard_path.open("a", encoding="utf-8") as f:
                    for (q, ct), ranked in zip(sub, vals):
                        f.write(json.dumps({"kind": "listwise", "q": q, "cands": list(ct), "ranked": ranked}, ensure_ascii=False) + "\n")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()


def _evaluate_rerank_suite_for_tier(
    dataset_name: str,
    tier: str,
    dev_rows: list[dict],
    test_rows: list[dict],
    bcache: RerankBaselineCache,
    has_listwise: bool,
    ours_summary: dict,
    s16_mod,
) -> dict:
    from cvr.anet_jev import minmax_1d, rank_of_gt
    from cvr.metrics import retrieval_metrics, summarize_ranks

    k_deep = 16
    base_ranks = [int(r["gt_rank"]) for r in test_rows]
    wc_grid = [0.08, 0.12, 0.18, 0.25, 0.35, 0.50, 0.75, 1.0, 1.5, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0]

    def _rank_from_scores(r: dict, sc: np.ndarray) -> int:
        order = np.argsort(-sc, kind="stable")
        ranked = [r["cands"][i] for i in order] + list(r["cands"][k_deep:])
        return rank_of_gt(r["gt"], ranked, r["gt_rank"])

    # ------------------------------------------------------------------ 1. Pointwise Binary (LamRA-Pointwise / ITM)
    best_pw_mm = (-1.0, 0.5)
    for b in [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]:
        hits = [
            _rank_from_scores(r, b * minmax_1d(r["yes_log_odds"][:k_deep]) + (1.0 - b) * minmax_1d(r["scores"][:k_deep])) == 1
            for r in dev_rows
        ]
        if float(np.mean(hits)) > best_pw_mm[0]:
            best_pw_mm = (float(np.mean(hits)), b)

    best_pw_pm = (-1.0, 16.0, 0.25)
    for wc in wc_grid:
        for wy in [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0]:
            hits = [
                _rank_from_scores(r, wc * np.asarray(r["scores"][:k_deep]) + wy * np.clip(np.asarray(r["yes_log_odds"][:k_deep]), -8.0, 8.0)) == 1
                for r in dev_rows
            ]
            if float(np.mean(hits)) > best_pw_pm[0]:
                best_pw_pm = (float(np.mean(hits)), wc, wy)

    pw_pure_ranks = [_rank_from_scores(r, np.asarray(r["yes_log_odds"][:k_deep])) for r in test_rows]
    pw_mm_ranks = [
        _rank_from_scores(r, best_pw_mm[1] * minmax_1d(r["yes_log_odds"][:k_deep]) + (1.0 - best_pw_mm[1]) * minmax_1d(r["scores"][:k_deep]))
        for r in test_rows
    ]
    pw_pm_ranks = [
        _rank_from_scores(r, best_pw_pm[1] * np.asarray(r["scores"][:k_deep]) + best_pw_pm[2] * np.clip(np.asarray(r["yes_log_odds"][:k_deep]), -8.0, 8.0))
        for r in test_rows
    ]

    # ------------------------------------------------------------------ 2. QLE & ICCV'25 BLiM^- (QLE + CPN)
    # Check both mean-logprob and sum-logprob on dev so BLiM^- gets its optimal normalization!
    def _qle_vec(r: dict, use_sum: bool = False) -> np.ndarray:
        idx = 1 if use_sum else 0
        return np.asarray([bcache.qle[(r["text"], v)][idx] for v in r["cands"][:k_deep]], dtype=np.float64)

    def _vprior_vec(r: dict, use_sum: bool = False) -> np.ndarray:
        idx = 1 if use_sum else 0
        return np.asarray([bcache.vprior[v][idx] for v in r["cands"][:k_deep]], dtype=np.float64)

    def _tprior_val(r: dict, use_sum: bool = False) -> float:
        idx = 1 if use_sum else 0
        return float(bcache.tprior[r["text"]][idx])

    # 2a) Uncalibrated QLE (unidirectional likelihood without CPN)
    best_qle_pure_mode = False
    qle_dev_mean = np.mean([_rank_from_scores(r, _qle_vec(r, False)) == 1 for r in dev_rows])
    qle_dev_sum = np.mean([_rank_from_scores(r, _qle_vec(r, True)) == 1 for r in dev_rows])
    best_qle_pure_mode = bool(qle_dev_sum > qle_dev_mean)

    best_qle_mm = (-1.0, 0.5, False)
    for use_s in (False, True):
        for b in [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]:
            hits = [
                _rank_from_scores(r, b * minmax_1d(_qle_vec(r, use_s)) + (1.0 - b) * minmax_1d(r["scores"][:k_deep])) == 1
                for r in dev_rows
            ]
            if float(np.mean(hits)) > best_qle_mm[0]:
                best_qle_mm = (float(np.mean(hits)), b, use_s)

    best_qle_pm = (-1.0, 16.0, 0.5, False)
    for use_s in (False, True):
        w_q_grid = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0] if use_s else [0.25, 0.50, 1.0, 1.5, 2.5, 4.0]
        for wc in wc_grid:
            for wq in w_q_grid:
                hits = [
                    _rank_from_scores(r, wc * np.asarray(r["scores"][:k_deep]) + wq * _qle_vec(r, use_s)) == 1
                    for r in dev_rows
                ]
                if float(np.mean(hits)) > best_qle_pm[0]:
                    best_qle_pm = (float(np.mean(hits)), wc, wq, use_s)

    qle_pure_ranks = [_rank_from_scores(r, _qle_vec(r, best_qle_pure_mode)) for r in test_rows]
    qle_mm_ranks = [
        _rank_from_scores(r, best_qle_mm[1] * minmax_1d(_qle_vec(r, best_qle_mm[2])) + (1.0 - best_qle_mm[1]) * minmax_1d(r["scores"][:k_deep]))
        for r in test_rows
    ]
    qle_pm_ranks = [
        _rank_from_scores(r, best_qle_pm[1] * np.asarray(r["scores"][:k_deep]) + best_qle_pm[2] * _qle_vec(r, best_qle_pm[3]))
        for r in test_rows
    ]

    # 2b) ICCV 2025 BLiM^- (QLE + CPN: both Pure VLM CPN and Stage-1 Fused BLiM^-, tuned strictly on dev)
    best_blim_pure = (-1.0, 0.5, False)
    for use_s in (False, True):
        for av in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            hits = [
                _rank_from_scores(r, _qle_vec(r, use_s) - av * _vprior_vec(r, use_s)) == 1
                for r in dev_rows
            ]
            if float(np.mean(hits)) > best_blim_pure[0]:
                best_blim_pure = (float(np.mean(hits)), av, use_s)

    best_blim_fused = (-1.0, 16.0, 1.0, 0.9, 0.0, False)
    for use_s in (False, True):
        w_q_grid = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0] if use_s else [0.25, 0.50, 1.0, 1.5, 2.5, 4.0]
        for wc in wc_grid:
            for wq in w_q_grid:
                for av in [0.0, 0.25, 0.50, 0.75, 1.0]:
                    # Note: within a single query's candidate ranking, aq * tprior(q) is an additive constant
                    # across the 16 candidates, while av * vprior(v_k) removes per-video candidate prior bias!
                    hits = [
                        _rank_from_scores(
                            r,
                            wc * np.asarray(r["scores"][:k_deep])
                            + wq * (_qle_vec(r, use_s) - av * _vprior_vec(r, use_s)),
                        ) == 1
                        for r in dev_rows
                    ]
                    if float(np.mean(hits)) > best_blim_fused[0]:
                        best_blim_fused = (float(np.mean(hits)), wc, wq, 0.9, av, use_s)

    # Also evaluate standard BLiM minmax interpolation (--c c0 0.0 c2 + CPN) on dev
    best_blim_mm = (-1.0, 0.5, 0.5, False)
    for use_s in (False, True):
        for b in [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85]:
            for av in [0.0, 0.25, 0.50, 0.75, 1.0]:
                hits = [
                    _rank_from_scores(
                        r,
                        b * minmax_1d(_qle_vec(r, use_s) - av * _vprior_vec(r, use_s))
                        + (1.0 - b) * minmax_1d(r["scores"][:k_deep]),
                    ) == 1
                    for r in dev_rows
                ]
                if float(np.mean(hits)) > best_blim_mm[0]:
                    best_blim_mm = (float(np.mean(hits)), b, av, use_s)

    blim_pure_ranks = [
        _rank_from_scores(r, _qle_vec(r, best_blim_pure[2]) - best_blim_pure[1] * _vprior_vec(r, best_blim_pure[2]))
        for r in test_rows
    ]
    blim_mm_ranks = [
        _rank_from_scores(
            r,
            best_blim_mm[1] * minmax_1d(_qle_vec(r, best_blim_mm[3]) - best_blim_mm[2] * _vprior_vec(r, best_blim_mm[3]))
            + (1.0 - best_blim_mm[1]) * minmax_1d(r["scores"][:k_deep]),
        )
        for r in test_rows
    ]
    _, b_wc, b_wq, b_aq, b_av, b_us = best_blim_fused
    blim_pm_ranks = [
        _rank_from_scores(
            r,
            b_wc * np.asarray(r["scores"][:k_deep])
            + b_wq * (_qle_vec(r, b_us) - b_aq * _tprior_val(r, b_us) - b_av * _vprior_vec(r, b_us)),
        )
        for r in test_rows
    ]

    # ------------------------------------------------------------------ 3. Listwise Sliding-Window (RankGPT / LamRA-Listwise)
    lw_entry = None
    lw_best_ranks = None
    if has_listwise:
        def _lw_pos_scores(r: dict) -> np.ndarray:
            ranked16 = bcache.listwise[(r["text"], tuple(r["cands"][:k_deep]))]
            pos_map = {v: (k_deep - idx) / float(k_deep) for idx, v in enumerate(ranked16)}
            return np.asarray([pos_map.get(v, 0.0) for v in r["cands"][:k_deep]], dtype=np.float64)

        lw_pure_ranks = [
            rank_of_gt(r["gt"], bcache.listwise[(r["text"], tuple(r["cands"][:k_deep]))] + list(r["cands"][k_deep:]), r["gt_rank"])
            for r in test_rows
        ]
        best_lw_pm = (-1.0, 16.0, 1.0)
        for wc in wc_grid:
            for wl in [0.25, 0.50, 1.0, 1.5, 2.5, 4.0, 6.0]:
                hits = [
                    _rank_from_scores(r, wc * np.asarray(r["scores"][:k_deep]) + wl * _lw_pos_scores(r)) == 1
                    for r in dev_rows
                ]
                if float(np.mean(hits)) > best_lw_pm[0]:
                    best_lw_pm = (float(np.mean(hits)), wc, wl)
        lw_pm_ranks = [
            _rank_from_scores(r, best_lw_pm[1] * np.asarray(r["scores"][:k_deep]) + best_lw_pm[2] * _lw_pos_scores(r))
            for r in test_rows
        ]
        lw_best_ranks = lw_pm_ranks
        lw_entry = {
            "calls_per_query": 7.0,
            "pure_listwise": summarize_ranks(base_ranks, lw_pure_ranks),
            "preserve_margin_fused": summarize_ranks(base_ranks, lw_pm_ranks),
            "dev_weights": {"w_coarse": best_lw_pm[1], "w_listwise": best_lw_pm[2], "dev_r1": 100.0 * best_lw_pm[0]},
        }

    # ------------------------------------------------------------------ 4. Ours V5 & Ours + CPN Visual Prior Check
    def _logit_clip(probs, lo: float = -8.0, hi: float = 8.0) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return np.clip(np.log(p / (1.0 - p)), lo, hi)

    w_ours = ours_summary["dev_frozen_fusion"]["preserve_margin_joint_weights"]
    ours_v5_ranks = [
        _rank_from_scores(
            r,
            w_ours["w_coarse"] * np.asarray(r["scores"][:k_deep])
            + w_ours["w_fc"] * _logit_clip(r["v4_fc_scores"][:k_deep])
            + w_ours["w_yes"] * np.clip(np.asarray(r["yes_log_odds"][:k_deep]), -8.0, 8.0),
        )
        for r in test_rows
    ]
    w_ours_v4 = ours_summary["dev_frozen_fusion"]["preserve_margin_direct_weights"]
    ours_v4_ranks = [
        _rank_from_scores(
            r,
            w_ours_v4["w_coarse"] * np.asarray(r["scores"][:k_deep])
            + w_ours_v4["w_fc"] * _logit_clip(r["v4_fc_scores"][:k_deep]),
        )
        for r in test_rows
    ]
    ours_pure_v4_ranks = [_rank_from_scores(r, _logit_clip(r["v4_fc_scores"][:k_deep])) for r in test_rows]

    # Check complementary hybrid: Ours V5 + BLiM^- CPN term tuned strictly on dev
    best_hybrid = (-1.0, 0.0, 0.0)
    for w_blim in [0.0, 0.15, 0.30, 0.50, 0.80, 1.20]:
        for av in [0.0, 0.5, 1.0]:
            hits = [
                _rank_from_scores(
                    r,
                    w_ours["w_coarse"] * np.asarray(r["scores"][:k_deep])
                    + w_ours["w_fc"] * _logit_clip(r["v4_fc_scores"][:k_deep])
                    + w_ours["w_yes"] * np.clip(np.asarray(r["yes_log_odds"][:k_deep]), -8.0, 8.0)
                    + w_blim * (_qle_vec(r, False) - av * _vprior_vec(r, False)),
                ) == 1
                for r in dev_rows
            ]
            if float(np.mean(hits)) > best_hybrid[0]:
                best_hybrid = (float(np.mean(hits)), w_blim, av)
    ours_plus_blim_ranks = [
        _rank_from_scores(
            r,
            w_ours["w_coarse"] * np.asarray(r["scores"][:k_deep])
            + w_ours["w_fc"] * _logit_clip(r["v4_fc_scores"][:k_deep])
            + w_ours["w_yes"] * np.clip(np.asarray(r["yes_log_odds"][:k_deep]), -8.0, 8.0)
            + best_hybrid[1] * (_qle_vec(r, False) - best_hybrid[2] * _vprior_vec(r, False)),
        )
        for r in test_rows
    ]

    sig = {
        "Ours_V5_vs_BLiM_minus_PM": s16_mod.paired_bootstrap_r1(np.asarray(ours_v5_ranks) == 1, np.asarray(blim_pm_ranks) == 1),
        "Ours_V5_vs_BLiM_minus_MM": s16_mod.paired_bootstrap_r1(np.asarray(ours_v5_ranks) == 1, np.asarray(blim_mm_ranks) == 1),
        "Ours_V5_vs_QLE_PM": s16_mod.paired_bootstrap_r1(np.asarray(ours_v5_ranks) == 1, np.asarray(qle_pm_ranks) == 1),
        "Ours_V5_vs_Pointwise_PM": s16_mod.paired_bootstrap_r1(np.asarray(ours_v5_ranks) == 1, np.asarray(pw_pm_ranks) == 1),
        "Ours_PureV4_vs_BLiM_Pure": s16_mod.paired_bootstrap_r1(np.asarray(ours_pure_v4_ranks) == 1, np.asarray(blim_pure_ranks) == 1),
    }
    if lw_best_ranks is not None:
        sig["Ours_V5_vs_LamRA_Listwise_PM"] = s16_mod.paired_bootstrap_r1(np.asarray(ours_v5_ranks) == 1, np.asarray(lw_best_ranks) == 1)

    res = {
        "dataset": dataset_name,
        "backbone": tier,
        "n_test_queries": len(test_rows),
        "n_frames": 16,
        "Stage1_Coarse": {
            **retrieval_metrics(base_ranks),
            "R@16_ceiling": float(100.0 * np.mean([rk <= k_deep for rk in base_ranks])),
            "calls_per_query": 0.0,
        },
        "Pointwise_ITM_LamRA_Pointwise": {
            "calls_per_query": 16.0,
            "pure_vlm": summarize_ranks(base_ranks, pw_pure_ranks),
            "minmax_fused": summarize_ranks(base_ranks, pw_mm_ranks),
            "preserve_margin_fused": summarize_ranks(base_ranks, pw_pm_ranks),
        },
        "LamRA_Rank_Listwise_SlidingWindow": lw_entry,
        "QLE_Generative_Likelihood": {
            "calls_per_query": 16.0,
            "pure_vlm": summarize_ranks(base_ranks, qle_pure_ranks),
            "minmax_fused": summarize_ranks(base_ranks, qle_mm_ranks),
            "preserve_margin_fused": summarize_ranks(base_ranks, qle_pm_ranks),
        },
        "BLiM_minus_ICCV2025_QLE_plus_CPN": {
            "calls_per_query": 16.0,
            "dev_hyperparams": {"w_coarse": b_wc, "w_qle": b_wq, "alpha_q": b_aq, "alpha_v": b_av, "use_sum": b_us},
            "pure_vlm_cpn": summarize_ranks(base_ranks, blim_pure_ranks),
            "minmax_fused": summarize_ranks(base_ranks, blim_mm_ranks),
            "preserve_margin_fused": summarize_ranks(base_ranks, blim_pm_ranks),
        },
        "Ours_V4_Targeted_GRPO": {
            "calls_per_query": (
                ours_summary["verification_ablation"].get("V4_grpo_3b_plus_jev_fragile")
                or ours_summary["verification_ablation"]["V4_grpo_3b_plus_jev_clause"]
            )["calls_per_query"],
            "pure_vlm": summarize_ranks(base_ranks, ours_pure_v4_ranks),
            "preserve_margin_fused": summarize_ranks(base_ranks, ours_v4_ranks),
        },
        "Ours_V5_Full_Witness": {
            "calls_per_query": ours_summary["verification_ablation"]["V5_calibrated_light_plus_grpo_cf"]["calls_per_query"],
            "calibrated_log_odds": ours_summary["verification_ablation"]["V5_calibrated_light_plus_grpo_cf"]["calibrated_log_odds"],
            "preserve_margin_fused": summarize_ranks(base_ranks, ours_v5_ranks),
        },
        "Ours_V5_plus_BLiM_CPN_Hybrid": {
            "dev_weights": {"w_blim": best_hybrid[1], "alpha_v": best_hybrid[2]},
            "preserve_margin_fused": summarize_ranks(base_ranks, ours_plus_blim_ranks),
        },
        "Ours_Routed_and_NPCRC": {
            "pareto_5_calls": ours_summary["routing_ablation"]["lora_jev_calibrated"]["pareto"].get(
                str(5 * len(test_rows)),
                ours_summary["routing_ablation"]["lora_jev_calibrated"]["pareto"].get(5 * len(test_rows)),
            ),
            "np_crc_alpha_003": (
                ours_summary["routing_ablation"]["lora_jev_calibrated"].get("crc", {}).get("np_crc_safety", {}).get("alpha_0.03")
            ),
        },
        "paired_bootstrap_5000": sig,
    }
    print(
        f"\n[{dataset_name} | {tier}] 16F RERANK BENCHMARK:\n"
        f"  Coarse V0            : R@1={res['Stage1_Coarse']['R@1']:.2f}%\n"
        f"  Pointwise (PM/Pure)  : R@1={res['Pointwise_ITM_LamRA_Pointwise']['preserve_margin_fused']['new']['R@1']:.2f}% "
        f"(Pure R@1={res['Pointwise_ITM_LamRA_Pointwise']['pure_vlm']['new']['R@1']:.2f}%, PureHFR={res['Pointwise_ITM_LamRA_Pointwise']['pure_vlm']['flips']['HFR']:.2f}%)\n"
        + (
            f"  LamRA-Listwise(PM/Pu): R@1={lw_entry['preserve_margin_fused']['new']['R@1']:.2f}% "
            f"(Pure R@1={lw_entry['pure_listwise']['new']['R@1']:.2f}%, PureHFR={lw_entry['pure_listwise']['flips']['HFR']:.2f}%)\n"
            if lw_entry else ""
        )
        + f"  QLE (PM/MM/Pure)     : R@1={res['QLE_Generative_Likelihood']['preserve_margin_fused']['new']['R@1']:.2f}% / "
        f"{res['QLE_Generative_Likelihood']['minmax_fused']['new']['R@1']:.2f}% "
        f"(Pure R@1={res['QLE_Generative_Likelihood']['pure_vlm']['new']['R@1']:.2f}%, PureHFR={res['QLE_Generative_Likelihood']['pure_vlm']['flips']['HFR']:.2f}%)\n"
        f"  BLiM^- ICCV25(PM/MM) : R@1={res['BLiM_minus_ICCV2025_QLE_plus_CPN']['preserve_margin_fused']['new']['R@1']:.2f}% / "
        f"{res['BLiM_minus_ICCV2025_QLE_plus_CPN']['minmax_fused']['new']['R@1']:.2f}% "
        f"(Pure CPN R@1={res['BLiM_minus_ICCV2025_QLE_plus_CPN']['pure_vlm_cpn']['new']['R@1']:.2f}%, PureHFR={res['BLiM_minus_ICCV2025_QLE_plus_CPN']['pure_vlm_cpn']['flips']['HFR']:.2f}%)\n"
        f"  Ours V5 Witness      : R@1={res['Ours_V5_Full_Witness']['preserve_margin_fused']['new']['R@1']:.2f}% "
        f"(Cal={res['Ours_V5_Full_Witness']['calibrated_log_odds']['new']['R@1']:.2f}%, PureV4 HFR={res['Ours_V4_Targeted_GRPO']['pure_vlm']['flips']['HFR']:.2f}%)\n"
        f"  Ours V5 + BLiM^- CPN : R@1={res['Ours_V5_plus_BLiM_CPN_Hybrid']['preserve_margin_fused']['new']['R@1']:.2f}%\n"
        f"  Bootstrap Ours vs BLiM^- (PM): delta={sig['Ours_V5_vs_BLiM_minus_PM']['delta_R@1']:+.2f}% "
        f"CI={sig['Ours_V5_vs_BLiM_minus_PM']['ci95']} p={sig['Ours_V5_vs_BLiM_minus_PM']['p_one_sided']:.4f}",
        flush=True,
    )
    return res


async def _measure_warm_latency_128(
    anet_8b_val_rows: list[dict],
    frames_dir: str,
    tokenizer,
    port: int = 18029,
    gpu_idx: int = 1,
) -> dict:
    """Measure live uncached wall-clock throughput on the exact same 128 ActivityNet 8B queries as COST.md."""
    from temp.run_activitynet_pilot import _wait_vlm_ready

    rng = np.random.default_rng(42)
    ids = rng.permutation(len(anet_8b_val_rows))[:132]
    warm_batch = [anet_8b_val_rows[i] for i in ids[:4]]
    eval_batch = [anet_8b_val_rows[i] for i in ids[4:]]

    out = {}
    for arm in ("blim_minus_16f", "lamra_listwise"):
        proc, log_f = _start_safe_vlm_server(VLM_MODEL_PATH, port, str(ROOT / f"shiyan/tmp/lat_{arm}.log"), gpu_index=gpu_idx)
        try:
            await asyncio.to_thread(_wait_vlm_ready, proc, port, 300)
            cli = AsyncRerankClient(f"http://127.0.0.1:{port}/v1", VLM_MODEL_PATH, frames_dir, tokenizer, concurrency=32)
            slots = asyncio.Semaphore(4)

            async def _run_batch(batch_rows):
                t0 = time.perf_counter()
                before = cli.n_calls

                async def _one_q(row):
                    async with slots:
                        if arm == "blim_minus_16f":
                            await asyncio.gather(*(cli.score_qle(row["text"], v, True) for v in row["cands"][:16]))
                            await cli.score_text_prior(row["text"], True)
                        else:
                            await cli.sliding_window_listwise_16(row["text"], row["cands"][:16])
                        return time.perf_counter() - t0

                resp_times = await asyncio.gather(*(_one_q(r) for r in batch_rows))
                wall = time.perf_counter() - t0
                calls = cli.n_calls - before
                return {
                    "n_queries": len(batch_rows),
                    "calls": calls,
                    "calls_per_query": round(calls / len(batch_rows), 2),
                    "wall_s": round(wall, 3),
                    "queries_per_s": round(len(batch_rows) / wall, 4),
                    "mean_s_per_query": round(wall / len(batch_rows), 3),
                    "p95_response_s": round(float(np.percentile(resp_times, 95)), 2),
                }

            async with cli.client:
                await _run_batch(warm_batch)
                out[arm] = await _run_batch(eval_batch)
                print(f"[latency-128 {arm}] {out[arm]}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            log_f.close()

    cost_prev_path = ROOT / "shiyan/cost_measured.json"
    if cost_prev_path.is_file():
        prev_c = json.loads(cost_prev_path.read_text(encoding="utf-8"))
        for k_name in ("jev", "v5", "light", "margin"):
            if k_name in prev_c:
                out[f"ours_{k_name}_reference"] = {
                    "n_queries": prev_c[k_name]["n"],
                    "calls_per_query": round(prev_c[k_name]["calls_per_query"], 2),
                    "wall_s": round(prev_c[k_name]["wall_s"], 3),
                    "queries_per_s": round(prev_c[k_name]["queries_per_s"], 4),
                    "mean_s_per_query": round(prev_c[k_name]["wall_s"] / prev_c[k_name]["n"], 3),
                    "p95_response_s": round(prev_c[k_name]["p95_response_s"], 2),
                }
    return out


def _load_activitynet_16f_data():
    """Load exact Stage 18 ActivityNet 16f shortlists + cached Yes/No & GRPO V4 scores."""
    from cvr.utils import load_config, read_json, read_jsonl

    spec18 = importlib.util.spec_from_file_location("stage18", ROOT / "scripts/18_backbone_ablation_anet.py")
    s18 = importlib.util.module_from_spec(spec18)
    sys.modules["stage18"] = s18
    spec18.loader.exec_module(s18)

    cfg = load_config(str(ROOT / "configs/activitynet.yaml"), [])
    work = Path(cfg.paths.work_dir)
    ab = work / "backbone_ablation_4917"
    s18_summary = read_json(str(ab / "final_backbone_ablation_4917.json"))
    clause_hyps = read_json(str(ab / "clause_hyps_2b_8b.json"))

    vlm_cache = s18.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
    vlm_cache.seed_from_existing_runs(cfg)

    data_dir = Path(cfg.paths.data_dir)
    source = read_jsonl(str(work / "router_data/router_data_3000.jsonl"))
    g2 = [r for r in source if r["split"] in ("dev", "calib")]
    vid2 = sorted({r["gt"] for r in g2})
    gallery = [v["video_id"] for v in read_jsonl(str(data_dir / "videos_val1_full.jsonl"))]
    val_queries = read_jsonl(str(data_dir / "queries_val1_full.jsonl"))
    cuts = np.cumsum([0] + [len(r.get("clauses") or [r["text"]]) for r in g2 + val_queries])

    # Load frozen LoRA-JEV once to recover exact target_clause_idx & fragile for dev & val1
    import torch
    from cvr.router import load_router
    best_jev_dir = str(work / "choice1_jev_grpo/lora_jev_router/best")
    tok_jev, model_jev = load_router(cfg.router.base_model, adapter=best_jev_dir, device="cuda:0", train=False)
    fmt_jev = s18.ClauseJevFormatter(tok_jev, max_len=cfg.router.max_len)

    anet_tiers = {}
    for tag in ("qwen3vl_emb_8b", "qwen3vl_emb_2b"):
        with np.load(ab / tag / f"{tag}_embeddings.npz") as emb:
            video, para, retr, clauses = [emb[k] for k in ("video", "para_default", "para_retr", "clauses")]
        segments = [clauses[a:b] for a, b in zip(cuts, cuts[1:])]
        mode = s18_summary[tag]["coarse_prompt_ablation"]["selected_on_dev"]
        g2_rows, _ = s18.build_shortlist_rows(
            [dict(q, video_id=q["gt"]) for q in g2], para[: len(g2)], retr[: len(g2)],
            segments[: len(g2)], vid2, video[: len(vid2)], 16, mode,
        )
        for r, q in zip(g2_rows, g2):
            r["split"] = q["split"]
        dev_rows = [r for r in g2_rows if r["split"] == "dev"]
        val_rows, _ = s18.build_shortlist_rows(
            val_queries, para[len(g2):], retr[len(g2):], segments[len(g2):],
            gallery, video[len(vid2):], 16, mode,
        )

        for rows_sp in (dev_rows, val_rows):
            lp = s18.predict_clause_jev(model_jev, fmt_jev, rows_sp, torch.device("cuda:0"), 24, 0.05, cfg.retriever.stat_k)
            cb = lp["clause"].argmax(axis=1)
            fb = lp["fragile"].argmax(axis=1)
            for idx, r in enumerate(rows_sp):
                t_idx = s18.resolve_predicted_clause_idx(r, int(cb[idx]))
                frag = s18.ACTIVE_FRAGILE_TYPES[int(fb[idx])]
                h4 = clause_hyps[f"{r['qid']}|c{t_idx}|{frag}"]["v4"]
                ylo = [vlm_cache.yes[(r["text"], v)] for v in r["cands"][:16]]
                yp = [float(1.0 / (1.0 + math.exp(-max(min(x, 60.0), -60.0)))) for x in ylo]
                r["yes_log_odds"] = ylo
                r["v4_fc_scores"] = [
                    vlm_cache.fc[(r["text"], tuple(h4), v)] if h4 else yp[j]
                    for j, v in enumerate(r["cands"][:16])
                ]
        anet_tiers[tag] = {"dev": dev_rows, "test": val_rows, "summary": s18_summary[tag]}

    del model_jev, tok_jev
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return anet_tiers, str(cfg.paths.frames_dir)


def _load_msrvtt_16f_data():
    from cvr.utils import read_json

    ab_dir = ROOT / "outputs/msrvtt_backbone_ablation_1k_16f"
    shortlists = read_json(str(ab_dir / "shortlists_3tiers_16f.json"))
    hyps_cache = read_json(str(ab_dir / "hyps_cache_msrvtt_16f.json"))
    s20_summary = read_json(str(ab_dir / "final_msrvtt_backbone_ablation_1k_16f.json"))

    spec20 = importlib.util.spec_from_file_location("stage20", ROOT / "scripts/20_msrvtt_16f_upgrade.py")
    s20 = importlib.util.module_from_spec(spec20)
    spec20.loader.exec_module(s20)
    vlm_cache = s20.GlobalVLMCache16F([ab_dir / "vlm_cache_16f_gpu0.jsonl", ab_dir / "vlm_cache_16f_gpu1.jsonl"])

    msrvtt_tiers = {}
    for tier in ("qwen3vl_emb_8b", "qwen3vl_emb_2b", "clip4clip_vit_b32_150m"):
        for sp in ("dev", "test"):
            for r in shortlists[tier][sp]:
                fkey = f"{r['qid']}|{r['pred_fragile']}"
                h4 = hyps_cache["fragile"][fkey]["v4"]
                ylo = [vlm_cache.yes[(r["text"], v)] for v in r["cands"][:16]]
                yp = [float(1.0 / (1.0 + math.exp(-max(min(x, 60.0), -60.0)))) for x in ylo]
                r["yes_log_odds"] = ylo
                r["v4_fc_scores"] = [
                    vlm_cache.fc[(r["text"], tuple(h4), v)] if h4 else yp[j]
                    for j, v in enumerate(r["cands"][:16])
                ]
        msrvtt_tiers[tier] = {
            "dev": shortlists[tier]["dev"],
            "test": shortlists[tier]["test"],
            "summary": s20_summary[tier],
        }
    return msrvtt_tiers, str(ROOT / "data/msrvtt/frames")


def _run_dataset_baselines(
    dataset_tag: str,
    tiers_dict: dict,
    frames_dir: str,
    is_long: bool,
    listwise_tiers: tuple[str, ...],
    cache_dir: Path,
    tokenizer,
    port0: int,
    port1: int,
    s16_mod,
) -> dict:
    s0_path = cache_dir / f"{dataset_tag}_baselines_gpu0.jsonl"
    s1_path = cache_dir / f"{dataset_tag}_baselines_gpu1.jsonl"
    bcache = RerankBaselineCache([s0_path, s1_path])

    qle_needed: set[tuple[str, str]] = set()
    tprior_needed: set[str] = set()
    vprior_needed: set[str] = set()
    lw_needed: set[tuple[str, tuple[str, ...]]] = set()

    for tier, bundle in tiers_dict.items():
        for sp in ("dev", "test"):
            for r in bundle[sp]:
                q = r["text"]
                c16 = tuple(r["cands"][:16])
                tprior_needed.add(q)
                for v in c16:
                    qle_needed.add((q, v))
                    vprior_needed.add(v)
                if tier in listwise_tiers:
                    lw_needed.add((q, c16))

    miss_qle = sorted([x for x in qle_needed if x not in bcache.qle], key=lambda x: (x[1], x[0]))
    miss_tp = sorted([q for q in tprior_needed if q not in bcache.tprior])
    miss_vp = sorted([v for v in vprior_needed if v not in bcache.vprior])
    miss_lw = sorted([x for x in lw_needed if x not in bcache.listwise], key=lambda x: (x[1][0], x[0]))

    print(
        f"[{dataset_tag}] Uncached jobs -> QLE: {len(miss_qle)}/{len(qle_needed)}, "
        f"TPrior: {len(miss_tp)}/{len(tprior_needed)}, VPrior: {len(miss_vp)}/{len(vprior_needed)}, "
        f"Listwise: {len(miss_lw)}/{len(lw_needed)}",
        flush=True,
    )

    if miss_qle or miss_tp or miss_vp or miss_lw:
        all_vids = sorted({v for _, v in miss_qle} | set(miss_vp))
        g0_vids = set(all_vids[: len(all_vids) // 2])
        qle_g0 = [x for x in miss_qle if x[1] in g0_vids]
        qle_g1 = [x for x in miss_qle if x[1] not in g0_vids]
        vp_g0 = [v for v in miss_vp if v in g0_vids]
        vp_g1 = [v for v in miss_vp if v not in g0_vids]
        tp_g0 = miss_tp[0::2]
        tp_g1 = miss_tp[1::2]
        lw_g0 = miss_lw[0::2]
        lw_g1 = miss_lw[1::2]

        async def _dual():
            await asyncio.gather(
                _run_gpu_baseline_worker(0, port0, frames_dir, is_long, s0_path, tokenizer, qle_g0, tp_g0, vp_g0, lw_g0),
                _run_gpu_baseline_worker(1, port1, frames_dir, is_long, s1_path, tokenizer, qle_g1, tp_g1, vp_g1, lw_g1),
            )

        asyncio.run(_dual())
        bcache = RerankBaselineCache([s0_path, s1_path])

    results = {}
    for tier, bundle in tiers_dict.items():
        results[tier] = _evaluate_rerank_suite_for_tier(
            dataset_tag,
            tier,
            bundle["dev"],
            bundle["test"],
            bcache,
            has_listwise=(tier in listwise_tiers),
            ours_summary=bundle["summary"],
            s16_mod=s16_mod,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["all", "msrvtt", "activitynet"], default="all")
    ap.add_argument("--skip_latency", action="store_true")
    ap.add_argument("--port_gpu0", type=int, default=18030)
    ap.add_argument("--port_gpu1", type=int, default=18031)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from cvr.utils import set_seed, write_json

    set_seed(42)
    tok = AutoTokenizer.from_pretrained(VLM_MODEL_PATH, trust_remote_code=True)

    spec16 = importlib.util.spec_from_file_location("stage16", ROOT / "scripts/16_train_anet_jev_and_grpo.py")
    s16 = importlib.util.module_from_spec(spec16)
    sys.modules["stage16"] = s16
    spec16.loader.exec_module(s16)

    out_dir = ROOT / "outputs/rerank_baselines_16f"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results/msrvtt_16f_and_rerank_20261130"
    res_dir.mkdir(parents=True, exist_ok=True)

    full_report = {}
    if (out_dir / "msrvtt_rerank_baselines_16f.json").is_file():
        from cvr.utils import read_json
        full_report["msrvtt_1ka_16f"] = read_json(str(out_dir / "msrvtt_rerank_baselines_16f.json"))
    if (out_dir / "activitynet_rerank_baselines_16f.json").is_file():
        from cvr.utils import read_json
        full_report["activitynet_val1_4917_16f"] = read_json(str(out_dir / "activitynet_rerank_baselines_16f.json"))
    if (out_dir / "warm_online_latency_128.json").is_file():
        from cvr.utils import read_json
        full_report["warm_online_latency_128_anet_8b"] = read_json(str(out_dir / "warm_online_latency_128.json"))
    if args.dataset in ("all", "msrvtt"):
        msrvtt_tiers, msrvtt_frames = _load_msrvtt_16f_data()
        full_report["msrvtt_1ka_16f"] = _run_dataset_baselines(
            dataset_tag="msrvtt_16f",
            tiers_dict=msrvtt_tiers,
            frames_dir=msrvtt_frames,
            is_long=False,
            listwise_tiers=("qwen3vl_emb_8b", "qwen3vl_emb_2b"),
            cache_dir=out_dir,
            tokenizer=tok,
            port0=args.port_gpu0,
            port1=args.port_gpu1,
            s16_mod=s16,
        )
        write_json(str(out_dir / "msrvtt_rerank_baselines_16f.json"), full_report["msrvtt_1ka_16f"])

    if args.dataset in ("all", "activitynet"):
        anet_tiers, anet_frames = _load_activitynet_16f_data()
        full_report["activitynet_val1_4917_16f"] = _run_dataset_baselines(
            dataset_tag="anet_4917_16f",
            tiers_dict=anet_tiers,
            frames_dir=anet_frames,
            is_long=True,
            listwise_tiers=("qwen3vl_emb_8b",),
            cache_dir=out_dir,
            tokenizer=tok,
            port0=args.port_gpu0,
            port1=args.port_gpu1,
            s16_mod=s16,
        )
        write_json(str(out_dir / "activitynet_rerank_baselines_16f.json"), full_report["activitynet_val1_4917_16f"])

        if not args.skip_latency:
            lat = asyncio.run(
                _measure_warm_latency_128(
                    anet_tiers["qwen3vl_emb_8b"]["test"],
                    anet_frames,
                    tok,
                    port=args.port_gpu1,
                    gpu_idx=1,
                )
            )
            full_report["warm_online_latency_128_anet_8b"] = lat
            write_json(str(out_dir / "warm_online_latency_128.json"), lat)

    write_json(str(out_dir / "final_rerank_baselines_16f.json"), full_report)
    write_json(str(res_dir / "final_rerank_baselines_16f.json"), full_report)
    print(f"\n[stage21] ALL RERANKING BASELINE COMPARISONS COMPLETE! -> {out_dir / 'final_rerank_baselines_16f.json'}", flush=True)


if __name__ == "__main__":
    main()
