"""ActivityNet Captions Stage 0 + Stage 1 Pilot Runner.

Evaluates on the 1,000-query ActivityNet val_1 test gallery (Top-16 candidates, 16 frames):
1. Coarse first-stage paragraph retrieval (CLIP4Clip).
2. Stage-0 Yes/No VLM verification (both pure VLM beta=1.0 and fused beta=0.7),
   measuring Harmful Flip Rate (HFR), Helpful Flip Rate, and hard-negative false-positive Yes rate.
3. Stage-1 Zero-shot Counterfactual Forced-Choice verification (using local Qwen2.5-3B-Instruct
   + DeBERTa-v3 NLI contradiction filter, n_perm=2, beta=0.7 and beta=1.0), with checkpoint resume.
4. Stratified breakdown by clause count (2, 3, 4+ clauses), paragraph word length, and query tags.
"""
import argparse
import asyncio
import gc
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "data/models/router-python-deps"),
    str(ROOT / "data/msrvtt/source/python-deps"),
]

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cvr.counterfactual import build_cf_messages, parse_hypotheses, rule_fallback
from cvr.factory import make_nli, make_verifier
from cvr.metrics import breakdown_by_tag, flip_metrics, retrieval_metrics, summarize_ranks
from cvr.rerank import new_gt_rank, rerank_topk
from cvr.utils import add_common_args, gather_progress, load_config, read_jsonl, set_seed, work_path, write_json, write_jsonl


@torch.inference_mode()
def generate_zero_shot_hyps(rows, model_path: str, m: int, max_new_tokens: int,
                            batch_size: int, device: str):
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device).eval()

    raw_hyps = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start: start + batch_size]
        prompts = [
            tok.apply_chat_template(
                build_cf_messages(r["text"], "auto", m), tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            parsed = parse_hypotheses(t, m, r["text"])
            raw_hyps.append(parsed or rule_fallback(r["text"]))
        if (start + batch_size) % 128 == 0 or start + batch_size >= len(rows):
            print(f"[cf-gen] {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return raw_hyps


async def run_yesno(cfg, rows, k: int, progress_path: str):
    done = read_jsonl(progress_path) if os.path.exists(progress_path) else []
    done_ids = {r["qid"] for r in done}
    if len(done) == len(rows) and [r["qid"] for r in done] == [r["qid"] for r in rows]:
        print(f"[yesno] Loaded complete cached scores ({len(done)} queries)", flush=True)
        return done

    if done_ids and [r["qid"] for r in done] != [r["qid"] for r in rows[: len(done)]]:
        done = []

    verifier = make_verifier(cfg)
    async with verifier.client:
        for start in range(len(done), len(rows), 250):
            stop = min(start + 250, len(rows))
            # Sort jobs by video_id inside super-batch to maximize vLLM 16-frame prefix cache hits
            jobs = sorted((v, i, j) for i in range(start, stop) for j, v in enumerate(rows[i]["cands"][:k]))
            vals = await gather_progress(
                [verifier.yes_log_odds(rows[i]["text"], v) for v, i, j in jobs],
                f"yes/no {start + 1}-{stop}/{len(rows)}",
            )
            by_pos = {(i, j): val for (_, i, j), val in zip(jobs, vals)}
            for i in range(start, stop):
                r = rows[i]
                n = len(r["cands"][:k])
                log_odds = [float(by_pos[i, j]) for j in range(n)]
                yes = (1.0 / (1.0 + np.exp(-np.clip(log_odds, -60.0, 60.0)))).tolist()
                rank_b10 = new_gt_rank(r, rerank_topk(r["cands"], r["scores"], log_odds, 1.0))
                rank_b07 = new_gt_rank(r, rerank_topk(r["cands"], r["scores"], yes, cfg.rerank.beta))
                done.append({
                    **r,
                    "yes_log_odds": log_odds,
                    "light_scores": yes,
                    "yesno_b10_rank": rank_b10,
                    "yesno_b07_rank": rank_b07,
                })
            write_jsonl(progress_path + ".part", done)
            os.replace(progress_path + ".part", progress_path)
    return done


async def run_fc(cfg, rows_with_yes, hyp_map, k: int, progress_path: str):
    done = read_jsonl(progress_path) if os.path.exists(progress_path) else []
    if len(done) == len(rows_with_yes) and [r["qid"] for r in done] == [r["qid"] for r in rows_with_yes]:
        print(f"[fc] Loaded complete cached forced-choice scores ({len(done)} queries)", flush=True)
        return done
    if done and [r["qid"] for r in done] != [r["qid"] for r in rows_with_yes[: len(done)]]:
        done = []

    verifier = make_verifier(cfg)
    async with verifier.client:
        for start in range(len(done), len(rows_with_yes), 250):
            stop = min(start + 250, len(rows_with_yes))
            jobs = sorted((v, i, j) for i in range(start, stop) for j, v in enumerate(rows_with_yes[i]["cands"][:k]))

            async def _score_one(i: int, j: int, video: str) -> float:
                hyps = hyp_map[rows_with_yes[i]["qid"]]["hyps"]
                if not hyps:
                    return float(rows_with_yes[i]["light_scores"][j])
                return await verifier.forced_choice(
                    rows_with_yes[i]["text"], hyps, video, n_perm=cfg.vlm.n_perm, seed=cfg.seed
                )

            vals = await gather_progress(
                [_score_one(i, j, v) for v, i, j in jobs],
                f"forced-choice {start + 1}-{stop}/{len(rows_with_yes)}",
            )
            by_pos = {(i, j): float(val) for (_, i, j), val in zip(jobs, vals)}
            for i in range(start, stop):
                r = rows_with_yes[i]
                hinfo = hyp_map[r["qid"]]
                n = len(r["cands"][:k])
                fc_scores = [by_pos[i, j] for j in range(n)]
                rank_fc_b07 = new_gt_rank(r, rerank_topk(r["cands"], r["scores"], fc_scores, cfg.rerank.beta))
                rank_fc_b10 = new_gt_rank(r, rerank_topk(r["cands"], r["scores"], fc_scores, 1.0))
                done.append({
                    **r,
                    "generated_hyps": hinfo["generated_hyps"],
                    "hyps": hinfo["hyps"],
                    "deep_scores": fc_scores,
                    "fc_b07_rank": rank_fc_b07,
                    "fc_b10_rank": rank_fc_b10,
                })
            write_jsonl(progress_path + ".part", done)
            os.replace(progress_path + ".part", progress_path)
    return done


def stratify_by_clause_count(rows, rank_key: str):
    buckets = defaultdict(list)
    for r in rows:
        nc = len(r.get("clauses", []))
        label = "2_clauses" if nc <= 2 else ("3_clauses" if nc == 3 else "4plus_clauses")
        buckets[label].append(r)
    out = {}
    for label, sub in sorted(buckets.items()):
        b = [x["gt_rank"] for x in sub]
        n = [x[rank_key] for x in sub]
        out[label] = {
            "n": len(sub),
            "base_R@1": retrieval_metrics(b)["R@1"],
            "new_R@1": retrieval_metrics(n)["R@1"],
            **flip_metrics(b, n),
        }
    return out


def _start_vlm_server(model_path: str, port: int, log_path: str, gpu_index: int = 1):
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
        "--gpu-memory-utilization", "0.88",
        "--max-num-batched-tokens", "8192",
        "--max-num-seqs", "32",
        "--limit-mm-per-prompt", '{"image":16,"video":0}',
        "--max-logprobs", "20",
    ]
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    return proc, log_f


def _wait_vlm_ready(proc, port: int, timeout_s: int = 420):
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[vlm] Server ready on {url} ({time.time() - t0:.1f}s)", flush=True)
                    return
        except Exception:
            time.sleep(3.0)
    raise TimeoutError(f"Timed out waiting for vLLM server on {url}")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000, help="0 = all queries in split")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--cf_model", default="data/models/qwen2.5-3b-instruct")
    ap.add_argument("--cf_batch_size", type=int, default=16)
    ap.add_argument("--cf_max_new_tokens", type=int, default=384)
    ap.add_argument("--gpu_local", default="cuda:0")
    ap.add_argument("--autostart_vlm", action="store_true")
    ap.add_argument("--vlm_gpu", type=int, default=1)
    ap.add_argument("--vlm_port", type=int, default=8026)
    args = ap.parse_args()

    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)
    os.environ["HF_HUB_OFFLINE"] = "1"

    cfg = load_config(args.config, args.set)
    set_seed(cfg.seed)
    rows = read_jsonl(work_path(cfg, "retrieval", f"{args.split}.jsonl"))
    if args.n and args.n < len(rows):
        rows = rows[: args.n]

    pilot_dir = work_path(cfg, "pilot", f"{args.split}_n{len(rows)}_k{args.k}")
    os.makedirs(pilot_dir, exist_ok=True)

    vlm_proc, vlm_log = None, None
    if args.autostart_vlm:
        vlm_log_path = os.path.join(pilot_dir, "vlm_server.log")
        print(f"[vlm] Starting {cfg.vlm.model} on GPU {args.vlm_gpu} (port {args.vlm_port})...", flush=True)
        vlm_proc, vlm_log = _start_vlm_server(cfg.vlm.model, args.vlm_port, vlm_log_path, args.vlm_gpu)

    try:
        # 1. Generate & NLI-filter zero-shot counterfactual hypotheses on GPU 0 (in parallel with VLM boot!)
        hyp_path = os.path.join(pilot_dir, "hypotheses_3b_zeroshot.jsonl")
        if os.path.exists(hyp_path):
            hyp_rows = read_jsonl(hyp_path)
        else:
            raw_hyps = generate_zero_shot_hyps(
                rows, args.cf_model, cfg.cf.m, args.cf_max_new_tokens, args.cf_batch_size, args.gpu_local
            )
            nli = make_nli(cfg)
            accepted = nli.filter_many([r["text"] for r in rows], raw_hyps)
            del nli
            gc.collect()
            torch.cuda.empty_cache()
            hyp_rows = [
                {"qid": r["qid"], "generated_hyps": g, "hyps": h}
                for r, g, h in zip(rows, raw_hyps, accepted)
            ]
            write_jsonl(hyp_path + ".part", hyp_rows)
            os.replace(hyp_path + ".part", hyp_path)

        hyp_map = {h["qid"]: h for h in hyp_rows}
        covered = sum(bool(h["hyps"]) for h in hyp_rows)
        print(f"[cf-gen] Valid NLI-contradicting counterfactual coverage: {covered}/{len(rows)}", flush=True)

        if vlm_proc is not None:
            _wait_vlm_ready(vlm_proc, args.vlm_port)

        # 2. Stage-0 Yes/No VLM verification
        yes_path = os.path.join(pilot_dir, "yesno_progress.jsonl")
        yes_rows = asyncio.run(run_yesno(cfg, rows, args.k, yes_path))

        # 3. Stage-1 Zero-shot Counterfactual Forced-Choice verification
        fc_path = os.path.join(pilot_dir, "fc_progress.jsonl")
        full_rows = asyncio.run(run_fc(cfg, yes_rows, hyp_map, args.k, fc_path))
        write_jsonl(os.path.join(pilot_dir, "pilot_full.jsonl"), full_rows)
    finally:
        if vlm_proc is not None:
            vlm_proc.terminate()
            try:
                vlm_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                vlm_proc.kill()
        if vlm_log is not None:
            vlm_log.close()

    # 4. Compute comprehensive metrics & diagnostics
    base = [r["gt_rank"] for r in full_rows]
    pos_yes, neg_yes = [], []
    for r in full_rows:
        for v, s in zip(r["cands"][: args.k], r["light_scores"]):
            (pos_yes if v == r["gt"] else neg_yes).append(s > 0.5)

    variants = {
        "yesno_pure_b10": ("yesno_b10_rank", float(args.k)),
        "yesno_fused_b07": ("yesno_b07_rank", float(args.k)),
        "fc_zeroshot_3b_pure_b10": ("fc_b10_rank", sum((cfg.vlm.n_perm if r["hyps"] else 1) * len(r["cands"][: args.k]) for r in full_rows) / len(full_rows)),
        "fc_zeroshot_3b_fused_b07": ("fc_b07_rank", sum((cfg.vlm.n_perm if r["hyps"] else 1) * len(r["cands"][: args.k]) for r in full_rows) / len(full_rows)),
    }

    # Oracle upper bounds within Top-16 & Best-of-(Accept, Light@5, Deep@16) routing headroom
    light5_ranks = [
        new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["light_scores"][: cfg.rerank.k_light], cfg.rerank.beta))
        for r in full_rows
    ]
    oracle_3path = [
        min(r["gt_rank"], l5, r["fc_b07_rank"])
        for r, l5 in zip(full_rows, light5_ranks)
    ]

    summary = {
        "n_queries": len(full_rows),
        "k": args.k,
        "n_frames": cfg.frames.n_frames,
        "cf_generator": args.cf_model,
        "vlm_model": cfg.vlm.model,
        "coarse": {
            **retrieval_metrics(base),
            "R@16_top_k_ceiling": float(100.0 * np.mean([b <= args.k for b in base])),
        },
        "yes_rate_on_gt": float(np.mean(pos_yes)) if pos_yes else None,
        "yes_rate_on_hard_negatives": float(np.mean(neg_yes)) if neg_yes else None,
        "cf_coverage": {
            "queries_with_valid_cf": covered,
            "coverage_pct": 100.0 * covered / len(full_rows),
            "total_generated": sum(len(h["generated_hyps"]) for h in hyp_rows),
            "total_nli_accepted": sum(len(h["hyps"]) for h in hyp_rows),
        },
        "light_k5_fused_b07": {
            **summarize_ranks(base, light5_ranks),
            "vlm_calls_per_query": float(cfg.rerank.k_light),
        },
        "oracle_3path_accept_light5_deep16": retrieval_metrics(oracle_3path),
        "methods": {},
    }

    for name, (rkey, calls_q) in variants.items():
        new_r = [r[rkey] for r in full_rows]
        entry = {
            **summarize_ranks(base, new_r),
            "vlm_calls_per_query": calls_q,
            "by_clause_count": stratify_by_clause_count(full_rows, rkey),
            "by_tag": breakdown_by_tag([r["text"] for r in full_rows], base, new_r),
        }
        if name.startswith("fc_"):
            ref_key = "yesno_b10_rank" if "b10" in name else "yesno_b07_rank"
            entry["yesno_harms_recovered"] = sum(
                r["gt_rank"] == 1 and r[ref_key] != 1 and r[rkey] == 1 for r in full_rows
            )
            entry["yesno_helps_retained"] = sum(
                r["gt_rank"] != 1 and r[ref_key] == 1 and r[rkey] == 1 for r in full_rows
            )
        summary["methods"][name] = entry
        f = entry["flips"]
        print(
            f"[{name}] R@1: {entry['base']['R@1']:.2f}% -> {entry['new']['R@1']:.2f}% "
            f"(R@5: {entry['new']['R@5']:.2f}%, R@10: {entry['new']['R@10']:.2f}%) | "
            f"Helps={f['helpful_flips']} Harms={f['harmful_flips']} HFR={f['HFR']:.2f}% | calls/q={calls_q:.1f}",
            flush=True,
        )

    print(
        f"[oracle_3path (Accept / Light@5 / Deep@16)] R@1 ceiling = {summary['oracle_3path_accept_light5_deep16']['R@1']:.2f}%",
        flush=True,
    )
    out_metrics = os.path.join(pilot_dir, "pilot_metrics.json")
    write_json(out_metrics, summary)
    print(f"Saved pilot summary -> {out_metrics}", flush=True)


if __name__ == "__main__":
    main()
