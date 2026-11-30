"""Stage 17: Full-Scale Zero-Leakage Evaluation on ActivityNet Captions val_1 (4,917 x 4,917).

Evaluates the already-trained Method 1 (3-Slot LoRA-JEV Router, Qwen3-4B) and Method 2
(Clause-Targeted GRPO Counterfactual Policy, Qwen2.5-3B) strictly without retraining or
hyperparameter retuning on the complete standard ActivityNet val_1 benchmark:
  - 4,917 paragraph queries searching across all 4,917 val_1 videos.
  - Compares V0 (Coarse) -> V1 (Yes/No) -> V2 (Zero-Shot 3B Blind CF)
    -> V3 (Zero-Shot 3B + LoRA-JEV Clause) -> V4 (GRPO 3B + LoRA-JEV Clause)
    -> V5 (Calibrated Light + GRPO Evidence Fusion).
  - Evaluates all 5 routers (Margin, Score-MLP, Zero-Shot JEV, Uncalibrated LoRA-JEV,
    Calibrated LoRA-JEV) + Neyman-Pearson CRC across identical calls/query budgets,
    and builds a side-by-side Gallery-Scale Sensitivity comparison (N=1,000 vs N=4,917).
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import math
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
MSRVTT_SOURCE = ROOT / "data/msrvtt/source"
UPSTREAM = MSRVTT_SOURCE / "clip4clip"
sys.path[:0] = [
    str(ROOT),
    str(UPSTREAM),
    str(MSRVTT_SOURCE / "python-deps"),
    str(ROOT / "data/models/router-python-deps"),
]

import numpy as np
import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from tqdm import tqdm

from cvr.anet_jev import (
    ACTIVE_FRAGILE_TYPES,
    CLAUSE_BINS,
    ClauseCFGRPOTrainer,
    ClauseJevFormatter,
    extract_anet_labels,
    minmax_1d,
    predict_clause_jev,
    rank_of_gt,
    resolve_predicted_clause_idx,
    score_deep_candidates,
)
from cvr.calibration import crc_threshold, fit_temperature
from cvr.factory import make_nli, make_verifier
from cvr.metrics import retrieval_metrics, summarize_ranks
from cvr.rerank import new_gt_rank, rerank_topk
from cvr.router import ACTIONS, decide_action, load_router
from cvr.utils import (
    add_common_args,
    gather_progress,
    load_config,
    read_json,
    read_jsonl,
    set_seed,
    softmax_np,
    work_path,
    write_json,
    write_jsonl,
)
import importlib.util
from cvr.data import extract_frames
from temp.activitynet_clip4clip import SimpleTokenizer, eval_sim, load_clip4clip
from temp.run_activitynet_pilot import _start_vlm_server, _wait_vlm_ready, generate_zero_shot_hyps

_spec14 = importlib.util.spec_from_file_location("stage14", ROOT / "scripts/14_prepare_anet_train_galleries.py")
_s14 = importlib.util.module_from_spec(_spec14)
sys.modules["stage14"] = _s14
_spec14.loader.exec_module(_s14)
run_gallery_clip4clip = _s14.run_gallery_clip4clip


def _extract_val1_job(row, frames_dir: str, n_frames: int, max_side: int):
    out = os.path.join(frames_dir, row["video_id"])
    if os.path.isdir(out) and len([f for f in os.listdir(out) if f.endswith(".jpg")]) >= n_frames:
        return row["video_id"], n_frames
    return row["video_id"], extract_frames(row["path"], out, n_frames, max_side)

CALLS_PER_QUERY_GRID = [3, 5, 8, 10, 12, 16, 20, 25, 32]


def paired_bootstrap_r1(hit_a: np.ndarray, hit_b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    diff = (hit_a.astype(np.float64) - hit_b.astype(np.float64)) * 100.0
    obs = float(diff.mean())
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    return {
        "delta_R@1": obs,
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "p_one_sided": float(np.mean(boots <= 0.0)),
    }


async def run_joint_vlm_eval(
    cfg,
    rows: list[dict],
    hyps_map: dict[str, dict],
    k_deep: int,
    progress_path: str,
    block_size: int = 500,
) -> list[dict]:
    """Score Yes/No + V2_blind_fc + V3_zs_clause_fc + V4_grpo_clause_fc jointly per video_id.

    Grouping all 4 verification modes by video_id inside each 500-query checkpoint block
    keeps every candidate video's 16 frames hot in vLLM's prefix cache across all 7 calls,
    maximizing throughput and saving checkpoint state every 500 queries.
    """
    done = read_jsonl(progress_path) if os.path.exists(progress_path) else []
    if len(done) == len(rows) and [r["qid"] for r in done] == [r["qid"] for r in rows]:
        print(f"[joint-vlm] Loaded complete 4,917 evaluation scores from {progress_path}", flush=True)
        return done
    if done and [r["qid"] for r in done] != [r["qid"] for r in rows[: len(done)]]:
        done = []

    verifier = make_verifier(cfg)
    verifier.cache_size = 6000

    async with verifier.client:
        for start in range(len(done), len(rows), block_size):
            stop = min(start + block_size, len(rows))
            jobs = sorted(
                (v, i, j) for i in range(start, stop) for j, v in enumerate(rows[i]["cands"][:k_deep])
            )

            async def _score_candidate_all_modes(i: int, j: int, video: str):
                qtext = rows[i]["text"]
                qid = rows[i]["qid"]
                hm = hyps_map[qid]
                yes_lo = await verifier.yes_log_odds(qtext, video)
                yes_p = float(1.0 / (1.0 + math.exp(-max(min(yes_lo, 60.0), -60.0))))

                h_v2 = hm["v2_blind"]
                h_v3 = hm["v3_zs_clause"]
                h_v4 = hm["v4_grpo_clause"]

                fc2_coro = (
                    verifier.forced_choice(qtext, h_v2, video, n_perm=cfg.vlm.n_perm, seed=cfg.seed)
                    if h_v2 else None
                )
                fc3_coro = (
                    verifier.forced_choice(qtext, h_v3, video, n_perm=cfg.vlm.n_perm, seed=cfg.seed)
                    if h_v3 else None
                )
                fc4_coro = (
                    verifier.forced_choice(qtext, h_v4, video, n_perm=cfg.vlm.n_perm, seed=cfg.seed)
                    if h_v4 else None
                )

                coros = [c for c in (fc2_coro, fc3_coro, fc4_coro) if c is not None]
                res_list = await asyncio.gather(*coros) if coros else []
                it = iter(res_list)
                fc2 = float(next(it)) if fc2_coro is not None else yes_p
                fc3 = float(next(it)) if fc3_coro is not None else yes_p
                fc4 = float(next(it)) if fc4_coro is not None else yes_p
                return float(yes_lo), yes_p, fc2, fc3, fc4

            vals = await gather_progress(
                [_score_candidate_all_modes(i, j, v) for v, i, j in jobs],
                f"val1-full VLM {start + 1}-{stop}/{len(rows)}",
            )
            by_pos = {(i, j): val for (_, i, j), val in zip(jobs, vals)}
            for i in range(start, stop):
                r = rows[i]
                n = len(r["cands"][:k_deep])
                done.append({
                    "qid": r["qid"],
                    "yes_log_odds": [by_pos[i, j][0] for j in range(n)],
                    "light_scores": [by_pos[i, j][1] for j in range(n)],
                    "v2_fc_scores": [by_pos[i, j][2] for j in range(n)],
                    "v3_fc_scores": [by_pos[i, j][3] for j in range(n)],
                    "v4_fc_scores": [by_pos[i, j][4] for j in range(n)],
                })
            write_jsonl(progress_path + ".part", done)
            os.replace(progress_path + ".part", progress_path)
    return done


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--autostart_vlm", action="store_true")
    ap.add_argument("--vlm_gpu", type=int, default=1)
    ap.add_argument("--vlm_port", type=int, default=8026)
    args = ap.parse_args()

    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)
    os.environ["HF_HUB_OFFLINE"] = "1"

    # Import Stage 16 evaluation helpers dynamically (clean module load)
    import importlib.util
    spec16 = importlib.util.spec_from_file_location("stage16", ROOT / "scripts/16_train_anet_jev_and_grpo.py")
    s16 = importlib.util.module_from_spec(spec16)
    spec16.loader.exec_module(s16)

    cfg = load_config(args.config, args.set)
    set_seed(cfg.seed)

    full_dir = work_path(cfg, "val1_full_4917", "")
    os.makedirs(full_dir, exist_ok=True)

    d = cfg.paths.data_dir
    val1_videos = read_jsonl(os.path.join(d, "videos_val1_full.jsonl"))
    val1_queries = read_jsonl(os.path.join(d, "queries_val1_full.jsonl"))
    print(f"[Stage 17] Target benchmark: val_1 full ({len(val1_queries)} queries x {len(val1_videos)} videos)", flush=True)

    # =========================================================================
    # 1. Extract 16 uniform frames for all 4,917 val_1 videos (skips existing 1k)
    # =========================================================================
    fn = partial(_extract_val1_job, frames_dir=cfg.paths.frames_dir, n_frames=cfg.frames.n_frames, max_side=cfg.frames.store_side)
    bad = []
    with Pool(args.workers) as pool:
        for vid, saved in tqdm(pool.imap_unordered(fn, val1_videos, chunksize=8), total=len(val1_videos), desc="Extract val1_full frames"):
            if saved == 0:
                bad.append(vid)
    if bad:
        raise RuntimeError(f"Failed to extract frames for {len(bad)} val_1 videos: {bad[:5]}")
    print(f"[Stage 17] All {len(val1_videos)} val_1 videos have 16 extracted frames (0 failed).", flush=True)

    # =========================================================================
    # 2. Full 4,917 x 4,917 CLIP4Clip Coarse Paragraph Retrieval + Clause Stats
    # =========================================================================
    retr_path = os.path.join(full_dir, "retrieval_val1_full_enriched.jsonl")
    if os.path.exists(retr_path):
        full_rows = read_jsonl(retr_path)
        print(f"[Stage 17] Loaded cached 4,917 coarse retrieval rows from {retr_path}", flush=True)
    else:
        clip_model = load_clip4clip(args.device)
        clip_tok = SimpleTokenizer()
        gallery_ids = [v["video_id"] for v in val1_videos]
        full_rows = run_gallery_clip4clip(
            clip_model, clip_tok, val1_queries, gallery_ids, cfg.paths.frames_dir, cfg.retriever.topk, args.device
        )
        write_jsonl(retr_path + ".part", full_rows)
        os.replace(retr_path + ".part", retr_path)
        del clip_model
        gc.collect()
        torch.cuda.empty_cache()

    coarse_ranks = np.asarray([r["gt_rank"] for r in full_rows])
    coarse_summary = {
        **retrieval_metrics(coarse_ranks),
        "R@16_top_k_ceiling": float(100.0 * np.mean(coarse_ranks <= cfg.retriever.topk)),
    }
    print(
        f"[Stage 17] Full 4,917 x 4,917 Coarse CLIP4Clip: "
        f"R@1={coarse_summary['R@1']:.2f}% | R@5={coarse_summary['R@5']:.2f}% | "
        f"R@10={coarse_summary['R@10']:.2f}% | R@16={coarse_summary['R@16_top_k_ceiling']:.2f}%",
        flush=True,
    )

    # =========================================================================
    # 3. Frozen Router Inference (LoRA-JEV, Zero-Shot JEV, Score-MLP) on 4,917
    # =========================================================================
    choice1_dir = work_path(cfg, "choice1_jev_grpo", "")
    prev_res = read_json(os.path.join(choice1_dir, "final_results.json"))
    fusion_cfg = prev_res["dev_frozen_fusion"]

    router_rows = read_jsonl(work_path(cfg, "router_data", "router_data_3000.jsonl"))
    train_rows = [r for r in router_rows if r["split"] == "train"]
    dev_rows = [r for r in router_rows if r["split"] == "dev"]
    calib_rows = [r for r in router_rows if r["split"] == "calib"]
    calib_grpo_fc = [
        c["fc_scores"]
        for c in read_jsonl(os.path.join(choice1_dir, "eval_caches", "calib_grpo_fc.jsonl"))
    ]

    router_pred_cache = os.path.join(full_dir, "router_preds_4917.npz")
    best_jev_dir = os.path.join(choice1_dir, "lora_jev_router", "best")
    dev_device = torch.device(cfg.router.device)

    tok_jev, model_jev = load_router(cfg.router.base_model, adapter=best_jev_dir, device=cfg.router.device, train=False)
    fmt_jev = ClauseJevFormatter(tok_jev, max_len=cfg.router.max_len)

    cal_lora = predict_clause_jev(model_jev, fmt_jev, calib_rows, dev_device, 16, 0.05, cfg.retriever.stat_k)
    with model_jev.disable_adapter():
        cal_zs = predict_clause_jev(model_jev, fmt_jev, calib_rows, dev_device, 16, 0.05, cfg.retriever.stat_k)

    if os.path.exists(router_pred_cache):
        z = np.load(router_pred_cache)
        full_lora = {"action": z["lora_action"], "clause": z["lora_clause"], "fragile": z["lora_fragile"]}
        full_zs = {"action": z["zs_action"], "clause": z["zs_clause"], "fragile": z["zs_fragile"]}
    else:
        print("[Stage 17] Running LoRA-JEV & Zero-Shot JEV inference on 4,917 queries...", flush=True)
        full_lora = predict_clause_jev(model_jev, fmt_jev, full_rows, dev_device, 24, 0.05, cfg.retriever.stat_k)
        with model_jev.disable_adapter():
            full_zs = predict_clause_jev(model_jev, fmt_jev, full_rows, dev_device, 24, 0.05, cfg.retriever.stat_k)
        np.savez(
            router_pred_cache,
            lora_action=full_lora["action"], lora_clause=full_lora["clause"], lora_fragile=full_lora["fragile"],
            zs_action=full_zs["action"], zs_clause=full_zs["clause"], zs_fragile=full_zs["fragile"],
        )

    del model_jev, tok_jev
    gc.collect()
    torch.cuda.empty_cache()

    c_bins = full_lora["clause"].argmax(axis=1)
    f_bins = full_lora["fragile"].argmax(axis=1)
    for idx, r in enumerate(full_rows):
        r["pred_clause_bin"] = CLAUSE_BINS[int(c_bins[idx])]
        r["pred_clause_idx"] = resolve_predicted_clause_idx(r, int(c_bins[idx]))
        r["pred_fragile"] = ACTIVE_FRAGILE_TYPES[int(f_bins[idx])]
        r["target_clause_idx"] = r["pred_clause_idx"]
        r["fragile"] = r["pred_fragile"]

    ca_labels, _, _ = extract_anet_labels(calib_rows)
    temp_lora, _ = fit_temperature(cal_lora["action"], ca_labels)
    temp_zs, _ = fit_temperature(cal_zs["action"], ca_labels)

    mlp_predict = s16.train_mlp_router(train_rows, dev_rows, seed=cfg.seed, device=cfg.router.device)
    mlp_cal_lg = mlp_predict(calib_rows)
    mlp_full_lg = mlp_predict(full_rows)
    temp_mlp, _ = fit_temperature(mlp_cal_lg, ca_labels)

    # =========================================================================
    # 4. Generate All 3 Counterfactual Sets (V2 Blind, V3 JEV-ZS, V4 JEV-GRPO)
    #    Up Front on GPU 0 + NLI Filter (frees GPU 0 before VLM scoring!)
    # =========================================================================
    hyps_path = os.path.join(full_dir, "all_hyps_4917.jsonl")
    if os.path.exists(hyps_path):
        hyps_records = read_jsonl(hyps_path)
        print(f"[Stage 17] Loaded cached counterfactual hypotheses ({len(hyps_records)} queries)", flush=True)
    else:
        print("[Stage 17] Generating V2 (Blind ZS 3B), V3 (JEV-Clause ZS 3B), and V4 (JEV-Clause GRPO 3B) hypotheses...", flush=True)
        raw_v2 = generate_zero_shot_hyps(full_rows, cfg.grpo.policy_model, cfg.cf.m, 384, 24, args.device)
        nli = make_nli(cfg)
        v2_hyps = nli.filter_many([r["text"] for r in full_rows], raw_v2)

        best_grpo_dir = os.path.join(choice1_dir, "clause_grpo_3b", "best")
        trainer = ClauseCFGRPOTrainer(cfg, verifier=None, nli=nli, out_dir=os.path.join(full_dir, "_tmp_grpo"))
        v3_hyps = trainer.generate_spliced_greedy(full_rows, batch_size=24, disable_lora=True)
        set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_grpo_dir, "adapter_model.safetensors")))
        v4_hyps = trainer.generate_spliced_greedy(full_rows, batch_size=24, disable_lora=False)

        del trainer, nli
        gc.collect()
        torch.cuda.empty_cache()

        hyps_records = [
            {
                "qid": r["qid"],
                "v2_blind": h2,
                "v3_zs_clause": h3,
                "v4_grpo_clause": h4,
            }
            for r, h2, h3, h4 in zip(full_rows, v2_hyps, v3_hyps, v4_hyps)
        ]
        write_jsonl(hyps_path + ".part", hyps_records)
        os.replace(hyps_path + ".part", hyps_path)

    hyps_map = {h["qid"]: h for h in hyps_records}
    print(
        "[Stage 17] Valid CF coverage on 4,917 queries: "
        f"V2_blind={100*np.mean([bool(h['v2_blind']) for h in hyps_records]):.1f}% | "
        f"V3_zs_clause={100*np.mean([bool(h['v3_zs_clause']) for h in hyps_records]):.1f}% | "
        f"V4_grpo_clause={100*np.mean([bool(h['v4_grpo_clause']) for h in hyps_records]):.1f}%",
        flush=True,
    )

    # =========================================================================
    # 5. Boot Qwen3-VL-8B on GPU 1 & Run Video-Sorted Joint VLM Verification
    # =========================================================================
    vlm_proc, vlm_log = None, None
    scores_path = os.path.join(full_dir, "vlm_scores_4917.jsonl")
    need_vlm = not (os.path.exists(scores_path) and len(read_jsonl(scores_path)) == len(full_rows))
    if args.autostart_vlm and need_vlm:
        vlm_log_path = os.path.join(full_dir, "vlm_server_4917.log")
        vlm_proc, vlm_log = _start_vlm_server(cfg.vlm.model, args.vlm_port, vlm_log_path, args.vlm_gpu)
        _wait_vlm_ready(vlm_proc, args.vlm_port)

    try:
        score_rows = asyncio.run(
            run_joint_vlm_eval(cfg, full_rows, hyps_map, cfg.rerank.k_deep, scores_path, block_size=500)
        )
    finally:
        if vlm_proc is not None:
            vlm_proc.terminate()
            try:
                vlm_proc.wait(timeout=15)
            except Exception:
                vlm_proc.kill()
        if vlm_log is not None:
            vlm_log.close()

    score_map = {s["qid"]: s for s in score_rows}
    for r in full_rows:
        s = score_map[r["qid"]]
        r["yes_log_odds"] = s["yes_log_odds"]
        r["light_scores"] = s["light_scores"]
        r["v2_fc_scores"] = s["v2_fc_scores"]
        r["v3_fc_scores"] = s["v3_fc_scores"]
        r["v4_fc_scores"] = s["v4_fc_scores"]

    # =========================================================================
    # 6. Compile Complete val_1 Full (4,917) Metrics, Pareto, NP-CRC & 1K vs 4917
    # =========================================================================
    base_ranks = [r["gt_rank"] for r in full_rows]
    dbeta = fusion_cfg["direct_beta"]
    jbeta = fusion_cfg["joint_beta"]
    jgamma = fusion_cfg["joint_gamma_yes"]

    def _eval_verif(fc_key: str, hyp_key: str, use_joint: bool = False):
        fc_list = [r[fc_key] for r in full_rows]
        hyps_list = [hyps_map[r["qid"]][hyp_key] for r in full_rows]
        r_prob07 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 0.7)) for r, sc in zip(full_rows, fc_list)]
        r_pure10 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 1.0)) for r, sc in zip(full_rows, fc_list)]
        if use_joint:
            r_cal = [
                rank_of_gt(r["gt"], score_deep_candidates(r, sc, 16, beta=jbeta, gamma_yes=jgamma, use_light_evidence=True), r["gt_rank"])
                for r, sc in zip(full_rows, fc_list)
            ]
            calls_q = 16.0 + sum((cfg.vlm.n_perm if h else 0) * len(r["cands"][:16]) for r, h in zip(full_rows, hyps_list)) / len(full_rows)
        else:
            r_cal = [
                rank_of_gt(r["gt"], score_deep_candidates(r, sc, 16, beta=dbeta, gamma_yes=0.0, use_light_evidence=False), r["gt_rank"])
                for r, sc in zip(full_rows, fc_list)
            ]
            calls_q = sum((cfg.vlm.n_perm if h else 1) * len(r["cands"][:16]) for r, h in zip(full_rows, hyps_list)) / len(full_rows)
        return {
            "valid_cf_pct": float(100.0 * np.mean([len(h) > 0 for h in hyps_list])),
            "calls_per_query": round(calls_q, 2),
            "prob_beta07": summarize_ranks(base_ranks, r_prob07),
            "pure_vlm_beta10": summarize_ranks(base_ranks, r_pure10),
            "calibrated_log_odds": summarize_ranks(base_ranks, r_cal),
            "_ranks_cal": r_cal,
            "_ranks_prob07": r_prob07,
            "_ranks_pure10": r_pure10,
        }

    r_yes_prob07 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["light_scores"], 0.7)) for r in full_rows]
    r_yes_pure10 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["yes_log_odds"], 1.0)) for r in full_rows]
    r_yes_cal = [
        rank_of_gt(
            r["gt"],
            [r["cands"][i] for i in np.argsort(-(dbeta * minmax_1d(r["yes_log_odds"][:16]) + (1.0 - dbeta) * minmax_1d(r["scores"][:16])), kind="stable")] + list(r["cands"][16:]),
            r["gt_rank"],
        )
        for r in full_rows
    ]

    v2 = _eval_verif("v2_fc_scores", "v2_blind", use_joint=False)
    v3 = _eval_verif("v3_fc_scores", "v3_zs_clause", use_joint=False)
    v4 = _eval_verif("v4_fc_scores", "v4_grpo_clause", use_joint=False)
    v5 = _eval_verif("v4_fc_scores", "v4_grpo_clause", use_joint=True)

    verif_ablation = {
        "V0_coarse_clip4clip": coarse_summary,
        "V1_yesno_top16": {
            "calls_per_query": 16.0,
            "prob_beta07": summarize_ranks(base_ranks, r_yes_prob07),
            "pure_vlm_beta10": summarize_ranks(base_ranks, r_yes_pure10),
            "calibrated_log_odds": summarize_ranks(base_ranks, r_yes_cal),
        },
        "V2_zeroshot_3b_blind_cf": {k: v for k, v in v2.items() if not k.startswith("_")},
        "V3_zeroshot_3b_plus_jev_clause": {k: v for k, v in v3.items() if not k.startswith("_")},
        "V4_grpo_3b_plus_jev_clause": {k: v for k, v in v4.items() if not k.startswith("_")},
        "V5_calibrated_light_plus_grpo_cf": {k: v for k, v in v5.items() if not k.startswith("_")},
        "bootstrap_significance": {
            "V4_vs_V1_pure10": paired_bootstrap_r1(np.asarray(v4["_ranks_pure10"]) == 1, np.asarray(r_yes_pure10) == 1),
            "V4_vs_V2_pure10": paired_bootstrap_r1(np.asarray(v4["_ranks_pure10"]) == 1, np.asarray(v2["_ranks_pure10"]) == 1),
            "V4_vs_V3_pure10": paired_bootstrap_r1(np.asarray(v4["_ranks_pure10"]) == 1, np.asarray(v3["_ranks_pure10"]) == 1),
            "V4_vs_V2_prob07": paired_bootstrap_r1(np.asarray(v4["_ranks_prob07"]) == 1, np.asarray(v2["_ranks_prob07"]) == 1),
            "V4_vs_V3_prob07": paired_bootstrap_r1(np.asarray(v4["_ranks_prob07"]) == 1, np.asarray(v3["_ranks_prob07"]) == 1),
            "V4_vs_V2_cal": paired_bootstrap_r1(np.asarray(v4["_ranks_cal"]) == 1, np.asarray(v2["_ranks_cal"]) == 1),
            "V5_vs_V2_cal": paired_bootstrap_r1(np.asarray(v5["_ranks_cal"]) == 1, np.asarray(v2["_ranks_cal"]) == 1),
        },
    }

    # Temporarily scale s16.BUDGET_GRID to match 4,917 queries at identical calls/query
    s16.BUDGET_GRID = [cpq * len(full_rows) for cpq in CALLS_PER_QUERY_GRID]
    v4_fc_all = [r["v4_fc_scores"] for r in full_rows]

    routers_eval = {
        "margin_threshold": s16.evaluate_router_suite(
            "margin_threshold",
            s16.margin_pseudo_probs(calib_rows, calib_rows),
            s16.margin_pseudo_probs(full_rows, calib_rows),
            calib_rows, calib_grpo_fc, full_rows, v4_fc_all, dbeta,
        ),
        "score_mlp": s16.evaluate_router_suite(
            "score_mlp",
            softmax_np(mlp_cal_lg / temp_mlp),
            softmax_np(mlp_full_lg / temp_mlp),
            calib_rows, calib_grpo_fc, full_rows, v4_fc_all, dbeta,
        ),
        "zeroshot_jev": s16.evaluate_router_suite(
            "zeroshot_jev",
            softmax_np(cal_zs["action"] / temp_zs),
            softmax_np(full_zs["action"] / temp_zs),
            calib_rows, calib_grpo_fc, full_rows, v4_fc_all, dbeta,
        ),
        "lora_jev_uncalibrated": s16.evaluate_router_suite(
            "lora_jev_uncalibrated",
            softmax_np(cal_lora["action"]),
            softmax_np(full_lora["action"]),
            calib_rows, calib_grpo_fc, full_rows, v4_fc_all, dbeta,
        ),
        "lora_jev_calibrated": s16.evaluate_router_suite(
            "lora_jev_calibrated",
            softmax_np(cal_lora["action"] / temp_lora),
            softmax_np(full_lora["action"] / temp_lora),
            calib_rows, calib_grpo_fc, full_rows, v4_fc_all, dbeta,
        ),
    }

    full_results = {
        "benchmark": "ActivityNet Captions val_1 Full (4,917 queries x 4,917 videos)",
        "n_queries": len(full_rows),
        "n_gallery": len(val1_videos),
        "zero_retraining": True,
        "dev_frozen_fusion": fusion_cfg,
        "verification_ablation": verif_ablation,
        "routing_ablation": routers_eval,
    }
    out_json = os.path.join(full_dir, "final_val1_full_4917_results.json")
    write_json(out_json, full_results)

    print("\n================ VAL_1 FULL (4917 x 4917) VERIFICATION ABLATION ================")
    print(f"V0 Coarse CLIP4Clip                  : R@1={coarse_summary['R@1']:.2f}% | R@5={coarse_summary['R@5']:.2f}% | R@16={coarse_summary['R@16_top_k_ceiling']:.2f}%")
    print(f"V1 Yes/No Top-16                     : beta0.7={verif_ablation['V1_yesno_top16']['prob_beta07']['new']['R@1']:.2f}% | pure={verif_ablation['V1_yesno_top16']['pure_vlm_beta10']['new']['R@1']:.2f}% (HFR={verif_ablation['V1_yesno_top16']['pure_vlm_beta10']['flips']['HFR']:.2f}%) | cal={verif_ablation['V1_yesno_top16']['calibrated_log_odds']['new']['R@1']:.2f}%")
    for k_name in ("V2_zeroshot_3b_blind_cf", "V3_zeroshot_3b_plus_jev_clause", "V4_grpo_3b_plus_jev_clause", "V5_calibrated_light_plus_grpo_cf"):
        d = verif_ablation[k_name]
        print(
            f"{k_name:36s} : beta0.7={d['prob_beta07']['new']['R@1']:.2f}% | "
            f"pure={d['pure_vlm_beta10']['new']['R@1']:.2f}% (HFR={d['pure_vlm_beta10']['flips']['HFR']:.2f}%) | "
            f"cal={d['calibrated_log_odds']['new']['R@1']:.2f}% (HFR={d['calibrated_log_odds']['flips']['HFR']:.2f}%)"
        )
    print("Bootstrap significance:", verif_ablation["bootstrap_significance"])
    print(f"Saved complete 4,917 evaluation -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
