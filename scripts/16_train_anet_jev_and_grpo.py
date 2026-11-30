"""Stage 16: Train ActivityNet 3-Slot LoRA-JEV Router + Clause-Targeted GRPO Counterfactual
Generator, calibrate with Temperature Scaling & Neyman-Pearson CRC, and run full zero-leakage
evaluation on the val_1 1,000-query test benchmark.

Produces two complete, publication-ready ablation suites:
1. Verification & Counterfactual Ablation (Top-16 reranking on test n=1,000):
   V0 Coarse -> V1 Yes/No -> V2 Zero-Shot 3B Blind CF -> V3 Zero-Shot 3B + LoRA-JEV Clause Target
   -> V4 GRPO 3B + LoRA-JEV Clause Target -> V5 Calibrated Light+GRPO Evidence Fusion.
2. Routing, Calibration & Risk-Control Ablation (3-branch Accept[0] / Light[5] / Deep[32]):
   Compares Margin, Score-MLP, Zero-Shot JEV, Uncalibrated LoRA-JEV, Temp-Calibrated LoRA-JEV,
   and LoRA-JEV + Neyman-Pearson CRC across full VLM call budgets + paired bootstrap tests.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import math
import os
import random
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "data/models/router-python-deps"),
    str(ROOT / "data/msrvtt/source/python-deps"),
]

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cvr.anet_jev import (
    ACTIVE_FRAGILE_TYPES,
    CLAUSE_BINS,
    ClauseCFGRPOTrainer,
    ClauseJevFormatter,
    build_clause_grpo_rows,
    extract_anet_labels,
    logit_array,
    minmax_1d,
    predict_clause_jev,
    rank_of_gt,
    resolve_predicted_clause_idx,
    score_deep_candidates,
    score_light_candidates,
    train_clause_jev,
)
from cvr.calibration import crc_threshold, ece_score, fit_temperature
from cvr.factory import make_nli, make_verifier
from cvr.metrics import flip_metrics, retrieval_metrics, summarize_ranks
from cvr.rerank import new_gt_rank, rerank_topk
from cvr.retriever import score_stats
from cvr.router import ACTIONS, action_classification, decide_action, load_router
from cvr.utils import (
    add_common_args,
    gather_progress,
    load_config,
    read_jsonl,
    set_seed,
    softmax_np,
    work_path,
    write_json,
    write_jsonl,
)
from temp.run_activitynet_pilot import _start_vlm_server, _wait_vlm_ready

BUDGET_GRID = [3000, 5000, 8000, 10000, 12000, 16000, 20000, 25000, 32000]


def paired_bootstrap_r1(hit_a: np.ndarray, hit_b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    """Paired bootstrap test for R@1 difference (100 * (hit_a - hit_b))."""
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


# ----------------------------------------------------------------------------- Score-Feature MLP Router Baseline
def extract_mlp_router_features(rows: list[dict], stat_temp: float = 0.05, stat_k: int = 10) -> np.ndarray:
    feats = []
    for r in rows:
        st = score_stats(r["scores"], temp=stat_temp, k=stat_k)
        top5 = (st["topk"] + [0.0] * 5)[:5]
        clauses = r.get("clauses") or [r["text"]]
        c_sims = r.get("clause_top1_sim") or [0.0]
        c_gaps = r.get("clause_top1_gap") or [0.0]
        feats.append([
            *top5,
            st["margin"],
            st["entropy"],
            st["p_top1"],
            len(r["text"].split()) / 60.0,
            len(clauses) / 5.0,
            float(np.min(c_sims)),
            float(np.mean(c_sims)),
            float(np.min(c_gaps)),
            float(np.mean(c_gaps)),
        ])
    return np.asarray(feats, dtype=np.float32)


def train_mlp_router(train_rows: list[dict], dev_rows: list[dict], seed: int = 42, device: str = "cuda:0"):
    torch.manual_seed(seed)
    x_tr = extract_mlp_router_features(train_rows)
    x_dv = extract_mlp_router_features(dev_rows)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    ya_tr, _, _ = extract_anet_labels(train_rows)
    ya_dv, _, _ = extract_anet_labels(dev_rows)

    counts = np.bincount(ya_tr, minlength=len(ACTIONS)).astype(np.float64)
    w = np.sqrt(counts.sum() / (len(ACTIONS) * np.maximum(counts, 1.0)))
    w_t = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    net = nn.Sequential(
        nn.Linear(x_tr.shape[1], 64),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.GELU(),
        nn.Linear(32, len(ACTIONS)),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    xt = torch.tensor((x_tr - mu) / sd, device=device)
    yt = torch.tensor(ya_tr, dtype=torch.long, device=device)
    xd = torch.tensor((x_dv - mu) / sd, device=device)

    best_f1, best_state = -1.0, None
    for _ in range(120):
        net.train()
        opt.zero_grad()
        loss = F.cross_entropy(net(xt), yt, weight=w_t)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            lg = net(xd).cpu().numpy()
        m = action_classification(lg, ya_dv)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()

    def _predict_logits(rows: list[dict]) -> np.ndarray:
        x = (extract_mlp_router_features(rows) - mu) / sd
        with torch.no_grad():
            return net(torch.tensor(x, device=device)).cpu().numpy()

    return _predict_logits


# ----------------------------------------------------------------------------- VLM Scoring Helper
async def score_fc_dataset(cfg, rows: list[dict], hyps_list: list[list[str]], k_deep: int,
                           n_perm: int, desc_prefix: str, save_path: str | None = None) -> list[list[float]]:
    if save_path and os.path.exists(save_path):
        cached = read_jsonl(save_path)
        if len(cached) == len(rows) and [c["qid"] for c in cached] == [r["qid"] for r in rows]:
            print(f"[{desc_prefix}] Loaded cached FC scores from {save_path}", flush=True)
            return [c["fc_scores"] for c in cached]

    done_records = []
    if save_path and os.path.exists(save_path + ".prog"):
        done_records = read_jsonl(save_path + ".prog")
        if [c["qid"] for c in done_records] != [r["qid"] for r in rows[: len(done_records)]]:
            done_records = []

    verifier = make_verifier(cfg)
    async with verifier.client:
        for start in range(len(done_records), len(rows), 250):
            stop = min(start + 250, len(rows))
            jobs = sorted(
                (v, i, j) for i in range(start, stop) for j, v in enumerate(rows[i]["cands"][:k_deep])
            )

            async def _one(i: int, j: int, video: str) -> float:
                hyps = hyps_list[i]
                if not hyps:
                    lo = rows[i]["yes_log_odds"][j]
                    return float(1.0 / (1.0 + np.exp(-np.clip(lo, -60.0, 60.0))))
                return await verifier.forced_choice(rows[i]["text"], hyps, video, n_perm=n_perm, seed=cfg.seed)

            vals = await gather_progress(
                [_one(i, j, v) for v, i, j in jobs],
                f"{desc_prefix} {start + 1}-{stop}/{len(rows)}",
            )
            by_pos = {(i, j): float(val) for (_, i, j), val in zip(jobs, vals)}
            for i in range(start, stop):
                n = len(rows[i]["cands"][:k_deep])
                done_records.append({
                    "qid": rows[i]["qid"],
                    "hyps": hyps_list[i],
                    "fc_scores": [by_pos[i, j] for j in range(n)],
                })
            if save_path:
                write_jsonl(save_path + ".prog", done_records)

    if save_path:
        write_jsonl(save_path, done_records)
        if os.path.exists(save_path + ".prog"):
            os.remove(save_path + ".prog")
    return [c["fc_scores"] for c in done_records]


def tune_deep_fusion_on_dev(dev_rows: list[dict], dev_fc_scores: list[list[float]], k_deep: int = 16) -> dict:
    """Tune (beta, gamma_yes) strictly on dev (n=500) before touching calib or test."""
    best_direct = (-1.0, 0.85)
    for b in [0.70, 0.80, 0.85, 0.90, 0.95, 1.0]:
        hits = [
            rank_of_gt(r["gt"], score_deep_candidates(r, fc, k_deep, beta=b, gamma_yes=0.0, use_light_evidence=False), r["gt_rank"]) == 1
            for r, fc in zip(dev_rows, dev_fc_scores)
        ]
        r1 = float(np.mean(hits))
        if r1 > best_direct[0]:
            best_direct = (r1, b)

    best_joint = (-1.0, 0.90, 0.35)
    for b in [0.75, 0.85, 0.90, 0.95]:
        for g in [0.0, 0.20, 0.30, 0.40, 0.50]:
            hits = [
                rank_of_gt(r["gt"], score_deep_candidates(r, fc, k_deep, beta=b, gamma_yes=g, use_light_evidence=True), r["gt_rank"]) == 1
                for r, fc in zip(dev_rows, dev_fc_scores)
            ]
            r1 = float(np.mean(hits))
            if r1 > best_joint[0]:
                best_joint = (r1, b, g)

    return {
        "direct_beta": best_direct[1],
        "direct_dev_r1": 100.0 * best_direct[0],
        "joint_beta": best_joint[1],
        "joint_gamma_yes": best_joint[2],
        "joint_dev_r1": 100.0 * best_joint[0],
    }


# ----------------------------------------------------------------------------- Budgeted Routing & NP-CRC Evaluation
def allocate_three_stage_budget(
    p_probs: np.ndarray,
    budget_calls: int,
    cost_light: int = 5,
    cost_deep: int = 32,
) -> tuple[np.ndarray, int]:
    """Marginal value-per-call allocation across Accept (0) -> Light (5) -> Deep (32).

    p_probs: (N, 3) calibrated probabilities for [accept, light, deep].
    Expected value of moving Accept -> Light: (p_light + 0.65 * p_deep) / cost_light.
    Expected incremental value of moving Light -> Deep: p_deep / (cost_deep - cost_light).
    """
    n = len(p_probs)
    actions = np.zeros(n, dtype=np.int64)  # 0=accept, 1=light, 2=deep
    spent = 0

    # Marginal ROI items: (roi, query_idx, target_stage, incremental_cost)
    # Because ROI(Accept->Light) can be higher or lower than ROI(Light->Deep),
    # if ROI(Accept->Deep direct) > ROI(Accept->Light), allow direct jump to Deep!
    p_l = p_probs[:, 1]
    p_d = p_probs[:, 2]

    # Greedy exact knapsack heuristic over 2-choice upgrades per query
    # Each query i has curve: cost=0 (v=0), cost=5 (v=p_l + 0.6*p_d), cost=32 (v=p_l + 0.6*p_d + 0.9*p_d)
    v1 = p_l + 0.55 * p_d
    v2 = v1 + 0.95 * p_d

    import heapq
    heap = []
    for i in range(n):
        roi_01 = float(v1[i]) / cost_light
        roi_02 = float(v2[i]) / cost_deep
        if roi_02 >= roi_01:
            heapq.heappush(heap, (-roi_02, i, 0, 2, cost_deep))
        else:
            heapq.heappush(heap, (-roi_01, i, 0, 1, cost_light))

    while heap and spent < budget_calls:
        neg_roi, i, cur_s, nxt_s, inc_c = heapq.heappop(heap)
        if actions[i] != cur_s:
            continue
        if spent + inc_c > budget_calls:
            # If Deep doesn't fit in remaining tail budget, check if Light fits
            if cur_s == 0 and nxt_s == 2 and spent + cost_light <= budget_calls:
                actions[i] = 1
                spent += cost_light
            continue
        actions[i] = nxt_s
        spent += inc_c
        if nxt_s == 1:
            inc_12 = cost_deep - cost_light
            roi_12 = float(v2[i] - v1[i]) / inc_12
            heapq.heappush(heap, (-roi_12, i, 1, 2, inc_12))

    return actions, spent


def compute_np_log_odds(row: dict, chosen_action: int, fc_scores: Sequence[float],
                        direct_beta: float, k_light: int = 5, k_deep: int = 16) -> tuple[int, float]:
    """Return (chosen_rank, neyman_pearson_log_odds_top_vs_cand0)."""
    base_rank = int(row["gt_rank"])
    if chosen_action == 0:
        return base_rank, -1e9
    if chosen_action == 1:
        k = min(k_light, len(row["cands"]), len(row["yes_log_odds"]))
        v_mm = minmax_1d(row["yes_log_odds"][:k])
        c_mm = minmax_1d(row["scores"][:k])
        comb = 0.7 * v_mm + 0.3 * c_mm
        order = np.argsort(-comb, kind="stable")
        ranked = [row["cands"][i] for i in order] + list(row["cands"][k:])
        rk = rank_of_gt(row["gt"], ranked, base_rank)
        # Neyman-Pearson log-odds ratio between new top candidate and coarse top-1 (idx 0)
        top_i = int(order[0])
        if top_i == 0:
            return rk, 1e9  # agrees with coarse top-1, zero harmful flip risk
        np_stat = float((comb[top_i] - comb[0]) * 6.0 + 0.25 * (row["yes_log_odds"][top_i] - row["yes_log_odds"][0]))
        return rk, np_stat
    else:
        k = min(k_deep, len(row["cands"]), len(fc_scores))
        fc_lo = logit_array(fc_scores[:k])
        v_mm = minmax_1d(fc_lo)
        c_mm = minmax_1d(row["scores"][:k])
        comb = direct_beta * v_mm + (1.0 - direct_beta) * c_mm
        order = np.argsort(-comb, kind="stable")
        ranked = [row["cands"][i] for i in order] + list(row["cands"][k:])
        rk = rank_of_gt(row["gt"], ranked, base_rank)
        top_i = int(order[0])
        if top_i == 0:
            return rk, 1e9
        np_stat = float((comb[top_i] - comb[0]) * 6.0 + 0.25 * (fc_lo[top_i] - fc_lo[0]))
        return rk, np_stat


def _np_conf_prob(np_stat: float) -> float:
    if np_stat >= 1e8:
        return 1.0
    if np_stat <= -1e8:
        return 0.0
    return float(1.0 / (1.0 + math.exp(-max(min(np_stat, 40.0), -40.0))))


def evaluate_router_suite(
    name: str,
    calib_probs: np.ndarray,
    test_probs: np.ndarray,
    calib_rows: list[dict],
    calib_fc: list[list[float]],
    test_rows: list[dict],
    test_fc: list[list[float]],
    direct_beta: float,
    alpha_list=(0.03, 0.05),
) -> dict:
    base_test = [r["gt_rank"] for r in test_rows]
    pareto = {}
    for b in BUDGET_GRID:
        acts, spent = allocate_three_stage_budget(test_probs, b, cost_light=5, cost_deep=32)
        ranks = [
            compute_np_log_odds(r, int(a), fc, direct_beta)[0]
            for r, a, fc in zip(test_rows, acts, test_fc)
        ]
        pareto[str(b)] = {
            "calls": int(spent),
            "calls_per_query": round(spent / len(test_rows), 2),
            "action_counts": {
                "accept": int((acts == 0).sum()),
                "light": int((acts == 1).sum()),
                "deep": int((acts == 2).sum()),
            },
            **summarize_ranks(base_test, ranks),
        }

    # Conformal Risk Control (CRC) on Acceptance Threshold (missed-fix risk <= alpha_miss)
    # + Neyman-Pearson CRC on Overturn Safety Gate (harmful-flip rate <= alpha_hfr)
    calib_opt_ranks = [
        min(
            r["gt_rank"],
            compute_np_log_odds(r, 1, fc, direct_beta)[0],
            compute_np_log_odds(r, 2, fc, direct_beta)[0],
        )
        for r, fc in zip(calib_rows, calib_fc)
    ]
    missed_fix_losses = np.asarray(
        [(r["gt_rank"] != 1) and (opt_r == 1) for r, opt_r in zip(calib_rows, calib_opt_ranks)],
        dtype=np.float64,
    )
    tau_accept = crc_threshold(calib_probs[:, 0], missed_fix_losses, alpha=0.05)

    cal_acts = np.asarray([ACTIONS.index(decide_action(p, tau_accept)) for p in calib_probs])
    cal_outs = [compute_np_log_odds(r, int(a), fc, direct_beta) for r, a, fc in zip(calib_rows, cal_acts, calib_fc)]
    cal_coarse_ok = [i for i, r in enumerate(calib_rows) if r["gt_rank"] == 1]
    cal_np_confs = np.asarray([_np_conf_prob(cal_outs[i][1]) for i in cal_coarse_ok], dtype=np.float64)
    cal_harm_losses = np.asarray([cal_outs[i][0] != 1 for i in cal_coarse_ok], dtype=np.float64)

    test_acts = np.asarray([ACTIONS.index(decide_action(p, tau_accept)) for p in test_probs])
    test_calls = int((test_acts == 1).sum() * 5 + (test_acts == 2).sum() * 32)
    test_outs = [compute_np_log_odds(r, int(a), fc, direct_beta) for r, a, fc in zip(test_rows, test_acts, test_fc)]
    raw_dec_ranks = [x[0] for x in test_outs]

    crc_results = {
        "tau_accept_alpha005": float(tau_accept),
        "unconstrained_decision": {
            "calls": test_calls,
            "calls_per_query": round(test_calls / len(test_rows), 2),
            "action_counts": {
                "accept": int((test_acts == 0).sum()),
                "light": int((test_acts == 1).sum()),
                "deep": int((test_acts == 2).sum()),
            },
            **summarize_ranks(base_test, raw_dec_ranks),
        },
        "np_crc_safety": {},
    }
    for alpha in alpha_list:
        tau_np = crc_threshold(cal_np_confs, cal_harm_losses, alpha=alpha)
        gated_ranks = [
            rk if _np_conf_prob(np_stat) >= tau_np else r["gt_rank"]
            for r, (rk, np_stat) in zip(test_rows, test_outs)
        ]
        crc_results["np_crc_safety"][f"alpha_{alpha:.2f}"] = {
            "tau_np": float(tau_np),
            "calls": test_calls,
            "calls_per_query": round(test_calls / len(test_rows), 2),
            **summarize_ranks(base_test, gated_ranks),
        }

    return {"router": name, "pareto": pareto, "crc": crc_results}


def margin_pseudo_probs(rows: list[dict], calib_rows: list[dict]) -> np.ndarray:
    c_margins = np.asarray([r["scores"][0] - r["scores"][1] for r in calib_rows])
    q_low, q_high = float(np.quantile(c_margins, 0.35)), float(np.quantile(c_margins, 0.75))
    probs = np.zeros((len(rows), 3), dtype=np.float64)
    for i, r in enumerate(rows):
        m = float(r["scores"][0] - r["scores"][1])
        p_acc = 1.0 / (1.0 + math.exp(-(m - q_high) * 35.0))
        rem = 1.0 - p_acc
        frac_deep = 1.0 / (1.0 + math.exp((m - q_low) * 35.0))
        probs[i, 0] = p_acc
        probs[i, 1] = rem * (1.0 - frac_deep)
        probs[i, 2] = rem * frac_deep
    return probs


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--grpo_steps", type=int, default=240)
    ap.add_argument("--grpo_eval_every", type=int, default=60)
    ap.add_argument("--autostart_vlm", action="store_true")
    ap.add_argument("--vlm_gpu", type=int, default=1)
    ap.add_argument("--vlm_port", type=int, default=8026)
    args = ap.parse_args()

    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)
    os.environ["HF_HUB_OFFLINE"] = "1"

    cfg = load_config(args.config, args.set)
    cfg.router.epochs = 4
    set_seed(cfg.seed)

    exp_dir = work_path(cfg, "choice1_jev_grpo", "")
    os.makedirs(exp_dir, exist_ok=True)

    # Load train/dev/calib 3-path data + enriched test + cached Pilot Yes/No & Blind-3B FC
    router_rows = read_jsonl(work_path(cfg, "router_data", "router_data_3000.jsonl"))
    train_rows = [r for r in router_rows if r["split"] == "train"]
    dev_rows = [r for r in router_rows if r["split"] == "dev"]
    calib_rows = [r for r in router_rows if r["split"] == "calib"]

    test_enriched = read_jsonl(work_path(cfg, "retrieval", "test_enriched.jsonl"))
    pilot_test = {
        r["qid"]: r
        for r in read_jsonl(work_path(cfg, "pilot", "test_n1000_k16", "pilot_full.jsonl"))
    }
    test_rows = []
    for r in test_enriched:
        p = pilot_test[r["qid"]]
        merged = {
            **r,
            "yes_log_odds": p["yes_log_odds"],
            "light_scores": p["light_scores"],
            "blind_hyps": p["hyps"],
            "blind_fc_scores": p["deep_scores"],
        }
        test_rows.append(merged)

    # =========================================================================
    # PHASE 1: Train 3-Slot LoRA-JEV Router (Qwen3-4B) + Score-MLP Baseline
    # =========================================================================
    jev_dir = os.path.join(exp_dir, "lora_jev_router")
    best_jev_dir = os.path.join(jev_dir, "best")
    jev_summary_path = os.path.join(jev_dir, "jev_summary.json")
    if os.path.exists(os.path.join(best_jev_dir, "adapter_model.safetensors")) and os.path.exists(jev_summary_path):
        print(f"[Phase 1] Reusing trained LoRA-JEV checkpoint at {best_jev_dir}", flush=True)
        from cvr.utils import read_json
        jev_train_info = read_json(jev_summary_path)
    else:
        print("[Phase 1] Training 3-Slot LoRA-JEV (Qwen3-4B)...", flush=True)
        best_jev_dir, jev_train_info = train_clause_jev(cfg, train_rows, dev_rows, jev_dir, stat_temp=0.05)
        write_json(jev_summary_path, jev_train_info)
        gc.collect()
        torch.cuda.empty_cache()

    # Run inference for both Trained LoRA-JEV and Zero-Shot JEV across dev, calib, test
    tok_jev, model_jev = load_router(cfg.router.base_model, adapter=best_jev_dir, device=cfg.router.device, train=False)
    fmt_jev = ClauseJevFormatter(tok_jev, max_len=cfg.router.max_len)
    dev_device = torch.device(cfg.router.device)

    preds_lora = {}
    preds_zs = {}
    for sp_name, sp_rows in (("dev", dev_rows), ("calib", calib_rows), ("test", test_rows)):
        preds_lora[sp_name] = predict_clause_jev(model_jev, fmt_jev, sp_rows, dev_device, 16, 0.05, cfg.retriever.stat_k)
        with model_jev.disable_adapter():
            preds_zs[sp_name] = predict_clause_jev(model_jev, fmt_jev, sp_rows, dev_device, 16, 0.05, cfg.retriever.stat_k)

        c_bins = preds_lora[sp_name]["clause"].argmax(axis=1)
        f_bins = preds_lora[sp_name]["fragile"].argmax(axis=1)
        for idx, r in enumerate(sp_rows):
            r["pred_clause_bin"] = CLAUSE_BINS[int(c_bins[idx])]
            r["pred_clause_idx"] = resolve_predicted_clause_idx(r, int(c_bins[idx]))
            r["pred_fragile"] = ACTIVE_FRAGILE_TYPES[int(f_bins[idx])]
            r["target_clause_idx"] = r["pred_clause_idx"]
            r["fragile"] = r["pred_fragile"]

    del model_jev, tok_jev
    gc.collect()
    torch.cuda.empty_cache()

    # Temperature Scaling on calib for LoRA-JEV, Zero-Shot JEV, and Score-MLP
    ca_labels, cc_labels, cf_labels = extract_anet_labels(calib_rows)
    temp_lora, _ = fit_temperature(preds_lora["calib"]["action"], ca_labels)
    temp_zs, _ = fit_temperature(preds_zs["calib"]["action"], ca_labels)

    mlp_predict = train_mlp_router(train_rows, dev_rows, seed=cfg.seed, device=cfg.router.device)
    mlp_cal_lg = mlp_predict(calib_rows)
    mlp_test_lg = mlp_predict(test_rows)
    temp_mlp, _ = fit_temperature(mlp_cal_lg, ca_labels)

    cal_ece_before, _ = ece_score(softmax_np(preds_lora["calib"]["action"]), ca_labels)
    cal_ece_after, _ = ece_score(softmax_np(preds_lora["calib"]["action"] / temp_lora), ca_labels)
    calib_clause_acc_lora = float((preds_lora["calib"]["clause"].argmax(1) == cc_labels).mean())
    calib_clause_acc_zs = float((preds_zs["calib"]["clause"].argmax(1) == cc_labels).mean())
    print(
        f"[Phase 1] Calib Temp={temp_lora:.3f} | ECE {cal_ece_before:.4f} -> {cal_ece_after:.4f} | "
        f"Calib Clause Acc: ZS={calib_clause_acc_zs*100:.2f}% -> LoRA={calib_clause_acc_lora*100:.2f}%",
        flush=True,
    )

    # =========================================================================
    # PHASE 2: Start VLM Server + Train Clause-Targeted GRPO (Qwen2.5-3B)
    # =========================================================================
    vlm_proc, vlm_log = None, None
    if args.autostart_vlm:
        vlm_log_path = os.path.join(exp_dir, "vlm_grpo_eval.log")
        vlm_proc, vlm_log = _start_vlm_server(cfg.vlm.model, args.vlm_port, vlm_log_path, args.vlm_gpu)
        _wait_vlm_ready(vlm_proc, args.vlm_port)

    try:
        grpo_dir = os.path.join(exp_dir, "clause_grpo_3b")
        best_grpo_dir = os.path.join(grpo_dir, "best")
        trainer = ClauseCFGRPOTrainer(cfg, make_verifier(cfg), make_nli(cfg), grpo_dir)
        trainer.verifier.cache_size = 4096

        # Dev subset (200 informative queries where GT in top-16) for fast checkpoint selection during GRPO
        dev_eval_sub = [r for r in dev_rows if r["gt"] in r["cands"][:16]][:200]

        def _eval_grpo_dev_sub(tag: str, disable_lora: bool = False) -> dict:
            hyps = trainer.generate_spliced_greedy(dev_eval_sub, batch_size=20, disable_lora=disable_lora)
            fc_sc = trainer.loop.run_until_complete(
                score_fc_dataset(cfg, dev_eval_sub, hyps, cfg.rerank.k_deep, n_perm=1, desc_prefix=f"dev-{tag}")
            )
            ranks = [
                rank_of_gt(r["gt"], score_deep_candidates(r, sc, 16, beta=0.85, use_light_evidence=False), r["gt_rank"])
                for r, sc in zip(dev_eval_sub, fc_sc)
            ]
            m = retrieval_metrics(ranks)
            fl = flip_metrics([r["gt_rank"] for r in dev_eval_sub], ranks)
            valid_cov = float(100.0 * np.mean([len(h) > 0 for h in hyps]))
            res = {"tag": tag, **m, **fl, "valid_cf_pct": valid_cov}
            print(
                f"[GRPO-dev {tag}] R@1={m['R@1']:.2f}% R@5={m['R@5']:.2f}% "
                f"Harms={fl['harmful_flips']} ValidCF={valid_cov:.1f}%",
                flush=True,
            )
            return res

        if os.path.exists(os.path.join(best_grpo_dir, "adapter_model.safetensors")) and os.path.exists(
            os.path.join(grpo_dir, "grpo_selection.json")
        ):
            print(f"[Phase 2] Reusing trained GRPO adapter at {best_grpo_dir}", flush=True)
            from cvr.utils import read_json
            grpo_selection = read_json(os.path.join(grpo_dir, "grpo_selection.json"))
        else:
            # Prepare teacher-forced clause targets on train for sharp RL credit assignment
            for r in train_rows:
                r["pred_clause_idx"] = r["label_clause_idx"]
                r["pred_fragile"] = r["label_fragile"]
            grpo_train_pool = build_clause_grpo_rows(train_rows, n_neg=cfg.grpo.n_neg, max_gt_rank=16)
            print(f"[Phase 2] Informative GRPO training pool: {len(grpo_train_pool)} queries", flush=True)

            zs_dev_sub = _eval_grpo_dev_sub("step_0_untrained", disable_lora=True)
            best_score_tuple = (-1.0, -1.0, -999)
            best_step = 0
            history = [zs_dev_sub]
            rng = random.Random(cfg.seed)
            pool_order = list(grpo_train_pool)
            rng.shuffle(pool_order)
            cursor = 0

            for step in range(1, args.grpo_steps + 1):
                if cursor + cfg.grpo.batch_queries > len(pool_order):
                    rng.shuffle(pool_order)
                    cursor = 0
                batch_q = pool_order[cursor: cursor + cfg.grpo.batch_queries]
                cursor += cfg.grpo.batch_queries
                st = trainer.step(batch_q, step, updates_per_rollout=2, beta_kl=0.015)
                trainer.log(st)
                if step % 15 == 0 or step == 1:
                    print(
                        f"[GRPO step {step}/{args.grpo_steps}] reward={st['reward_mean']:.3f} "
                        f"valid={st['valid_rate']*100:.1f}% disc={st['mean_disc_score']:.3f} kept={st['kept_groups']}",
                        flush=True,
                    )
                if step % args.grpo_eval_every == 0 or step == args.grpo_steps:
                    rep = _eval_grpo_dev_sub(f"step_{step}", disable_lora=False)
                    history.append(rep)
                    cand_key = (rep["R@1"], rep["R@5"], -rep["harmful_flips"])
                    if cand_key >= best_score_tuple:
                        best_score_tuple = cand_key
                        best_step = step
                        trainer.save("best")

            grpo_selection = {"best_step": best_step, "zeroshot_dev_sub": zs_dev_sub, "history": history}
            write_json(os.path.join(grpo_dir, "grpo_selection.json"), grpo_selection)

        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_grpo_dir, "adapter_model.safetensors")))

        # =====================================================================
        # PHASE 3: Full Leak-Free Evaluation on Dev, Calib, and Test (n=1,000)
        # =====================================================================
        eval_cache_dir = os.path.join(exp_dir, "eval_caches")
        os.makedirs(eval_cache_dir, exist_ok=True)

        # 1) Dev & Calib with GRPO 3B (n_perm=2) for fusion hyperparameter selection & CRC calibration
        dev_grpo_hyps = trainer.generate_spliced_greedy(dev_rows, batch_size=20, disable_lora=False)
        dev_grpo_fc = trainer.loop.run_until_complete(
            score_fc_dataset(
                cfg, dev_rows, dev_grpo_hyps, 16, n_perm=cfg.vlm.n_perm,
                desc_prefix="dev-grpo-fc", save_path=os.path.join(eval_cache_dir, "dev_grpo_fc.jsonl"),
            )
        )
        fusion_cfg = tune_deep_fusion_on_dev(dev_rows, dev_grpo_fc, k_deep=16)
        print("[Phase 3] Frozen dev fusion config:", fusion_cfg, flush=True)

        calib_grpo_hyps = trainer.generate_spliced_greedy(calib_rows, batch_size=20, disable_lora=False)
        calib_grpo_fc = trainer.loop.run_until_complete(
            score_fc_dataset(
                cfg, calib_rows, calib_grpo_hyps, 16, n_perm=cfg.vlm.n_perm,
                desc_prefix="calib-grpo-fc", save_path=os.path.join(eval_cache_dir, "calib_grpo_fc.jsonl"),
            )
        )

        # 2) Test V3: Zero-Shot 3B + LoRA-JEV Clause Localization (disable_lora=True)
        test_v3_hyps = trainer.generate_spliced_greedy(test_rows, batch_size=20, disable_lora=True)
        test_v3_fc = trainer.loop.run_until_complete(
            score_fc_dataset(
                cfg, test_rows, test_v3_hyps, 16, n_perm=cfg.vlm.n_perm,
                desc_prefix="test-V3-zs-clause-fc", save_path=os.path.join(eval_cache_dir, "test_v3_zs_clause_fc.jsonl"),
            )
        )

        # 3) Test V4/V5: GRPO-Trained 3B + LoRA-JEV Clause Localization (disable_lora=False)
        test_v4_hyps = trainer.generate_spliced_greedy(test_rows, batch_size=20, disable_lora=False)
        test_v4_fc = trainer.loop.run_until_complete(
            score_fc_dataset(
                cfg, test_rows, test_v4_hyps, 16, n_perm=cfg.vlm.n_perm,
                desc_prefix="test-V4-grpo-clause-fc", save_path=os.path.join(eval_cache_dir, "test_v4_grpo_clause_fc.jsonl"),
            )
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

    # =========================================================================
    # PHASE 4: Compile Complete Verification & Routing Ablation Tables
    # =========================================================================
    base_ranks = [r["gt_rank"] for r in test_rows]
    dbeta = fusion_cfg["direct_beta"]
    jbeta = fusion_cfg["joint_beta"]
    jgamma = fusion_cfg["joint_gamma_yes"]

    # Evaluate every verification stage under BOTH:
    # (a) Standard probability blending (beta=0.7) AND pure VLM (beta=1.0), and
    # (b) Dev-calibrated Log-Odds fusion (dbeta)
    def _eval_verif_variant(fc_list, hyps_list, use_joint: bool = False):
        r_prob07 = [
            new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 0.7))
            for r, sc in zip(test_rows, fc_list)
        ]
        r_pure10 = [
            new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 1.0))
            for r, sc in zip(test_rows, fc_list)
        ]
        if use_joint:
            r_cal = [
                rank_of_gt(r["gt"], score_deep_candidates(r, sc, 16, beta=jbeta, gamma_yes=jgamma, use_light_evidence=True), r["gt_rank"])
                for r, sc in zip(test_rows, fc_list)
            ]
            calls_q = 16.0 + sum((cfg.vlm.n_perm if h else 0) * len(r["cands"][:16]) for r, h in zip(test_rows, hyps_list)) / len(test_rows)
        else:
            r_cal = [
                rank_of_gt(r["gt"], score_deep_candidates(r, sc, 16, beta=dbeta, gamma_yes=0.0, use_light_evidence=False), r["gt_rank"])
                for r, sc in zip(test_rows, fc_list)
            ]
            calls_q = sum((cfg.vlm.n_perm if h else 1) * len(r["cands"][:16]) for r, h in zip(test_rows, hyps_list)) / len(test_rows)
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

    r_yes_prob07 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["light_scores"], 0.7)) for r in test_rows]
    r_yes_pure10 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["yes_log_odds"], 1.0)) for r in test_rows]
    r_yes_cal = [
        rank_of_gt(
            r["gt"],
            [r["cands"][i] for i in np.argsort(-(dbeta * minmax_1d(r["yes_log_odds"][:16]) + (1.0 - dbeta) * minmax_1d(r["scores"][:16])), kind="stable")] + list(r["cands"][16:]),
            r["gt_rank"],
        )
        for r in test_rows
    ]

    v2 = _eval_verif_variant([r["blind_fc_scores"] for r in test_rows], [r["blind_hyps"] for r in test_rows], use_joint=False)
    v3 = _eval_verif_variant(test_v3_fc, test_v3_hyps, use_joint=False)
    v4 = _eval_verif_variant(test_v4_fc, test_v4_hyps, use_joint=False)
    v5 = _eval_verif_variant(test_v4_fc, test_v4_hyps, use_joint=True)

    verification_ablation = {
        "V0_coarse_clip4clip": retrieval_metrics(base_ranks),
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
            "V3_vs_V2_cal": paired_bootstrap_r1(np.asarray(v3["_ranks_cal"]) == 1, np.asarray(v2["_ranks_cal"]) == 1),
            "V4_vs_V2_cal": paired_bootstrap_r1(np.asarray(v4["_ranks_cal"]) == 1, np.asarray(v2["_ranks_cal"]) == 1),
            "V4_vs_V3_cal": paired_bootstrap_r1(np.asarray(v4["_ranks_cal"]) == 1, np.asarray(v3["_ranks_cal"]) == 1),
            "V4_vs_V2_prob07": paired_bootstrap_r1(np.asarray(v4["_ranks_prob07"]) == 1, np.asarray(v2["_ranks_prob07"]) == 1),
            "V5_vs_V1_cal": paired_bootstrap_r1(np.asarray(v5["_ranks_cal"]) == 1, np.asarray(r_yes_cal) == 1),
            "V5_vs_V2_cal": paired_bootstrap_r1(np.asarray(v5["_ranks_cal"]) == 1, np.asarray(v2["_ranks_cal"]) == 1),
        },
    }

    # Routing & Risk-Control Ablation across all 5 routers using the trained V4 GRPO Deep verifier
    routers_eval = {
        "margin_threshold": evaluate_router_suite(
            "margin_threshold",
            margin_pseudo_probs(calib_rows, calib_rows),
            margin_pseudo_probs(test_rows, calib_rows),
            calib_rows, calib_grpo_fc, test_rows, test_v4_fc, dbeta,
        ),
        "score_mlp": evaluate_router_suite(
            "score_mlp",
            softmax_np(mlp_cal_lg / temp_mlp),
            softmax_np(mlp_test_lg / temp_mlp),
            calib_rows, calib_grpo_fc, test_rows, test_v4_fc, dbeta,
        ),
        "zeroshot_jev": evaluate_router_suite(
            "zeroshot_jev",
            softmax_np(preds_zs["calib"]["action"] / temp_zs),
            softmax_np(preds_zs["test"]["action"] / temp_zs),
            calib_rows, calib_grpo_fc, test_rows, test_v4_fc, dbeta,
        ),
        "lora_jev_uncalibrated": evaluate_router_suite(
            "lora_jev_uncalibrated",
            softmax_np(preds_lora["calib"]["action"]),
            softmax_np(preds_lora["test"]["action"]),
            calib_rows, calib_grpo_fc, test_rows, test_v4_fc, dbeta,
        ),
        "lora_jev_calibrated": evaluate_router_suite(
            "lora_jev_calibrated",
            softmax_np(preds_lora["calib"]["action"] / temp_lora),
            softmax_np(preds_lora["test"]["action"] / temp_lora),
            calib_rows, calib_grpo_fc, test_rows, test_v4_fc, dbeta,
        ),
    }

    # Save qualitative side-by-side counterfactual examples (Blind 3B vs JEV+GRPO 3B)
    qualitative = []
    for idx, r in enumerate(test_rows):
        if r["gt"] in r["cands"][:5] and v2["_ranks_cal"][idx] > 1 and v4["_ranks_cal"][idx] == 1:
            qualitative.append({
                "qid": r["qid"],
                "gt_rank_coarse": r["gt_rank"],
                "rank_blind_zs": v2["_ranks_cal"][idx],
                "rank_jev_grpo": v4["_ranks_cal"][idx],
                "clauses": r["clauses"],
                "jev_pred_clause_idx": r["pred_clause_idx"],
                "jev_pred_fragile": r["pred_fragile"],
                "blind_zs_hyps": r["blind_hyps"],
                "jev_zs_hyps": test_v3_hyps[idx],
                "jev_grpo_hyps": test_v4_hyps[idx],
            })
            if len(qualitative) >= 15:
                break

    final_results = {
        "jev_router_diagnostics": {
            **jev_train_info,
            "calib_temperature": float(temp_lora),
            "calib_ece_before": float(cal_ece_before),
            "calib_ece_after": float(cal_ece_after),
            "calib_clause_acc_zeroshot": calib_clause_acc_zs,
            "calib_clause_acc_lora": calib_clause_acc_lora,
        },
        "grpo_training_selection": grpo_selection,
        "dev_frozen_fusion": fusion_cfg,
        "verification_ablation": verification_ablation,
        "routing_ablation": routers_eval,
        "qualitative_wins": qualitative,
    }
    out_json = os.path.join(exp_dir, "final_results.json")
    write_json(out_json, final_results)

    print("\n================ VERIFICATION ABLATION (TEST n=1000) ================")
    print(f"V0 Coarse CLIP4Clip                  : R@1 = {verification_ablation['V0_coarse_clip4clip']['R@1']:.2f}%")
    print(f"V1 Yes/No Top-16                     : beta0.7={verification_ablation['V1_yesno_top16']['prob_beta07']['new']['R@1']:.2f}% | pure={verification_ablation['V1_yesno_top16']['pure_vlm_beta10']['new']['R@1']:.2f}% | cal={verification_ablation['V1_yesno_top16']['calibrated_log_odds']['new']['R@1']:.2f}%")
    for k_name in ("V2_zeroshot_3b_blind_cf", "V3_zeroshot_3b_plus_jev_clause", "V4_grpo_3b_plus_jev_clause", "V5_calibrated_light_plus_grpo_cf"):
        d = verification_ablation[k_name]
        print(
            f"{k_name:36s} : beta0.7={d['prob_beta07']['new']['R@1']:.2f}% | "
            f"pure={d['pure_vlm_beta10']['new']['R@1']:.2f}% | "
            f"cal={d['calibrated_log_odds']['new']['R@1']:.2f}% (HFR={d['calibrated_log_odds']['flips']['HFR']:.2f}%, ValidCF={d['valid_cf_pct']:.1f}%)"
        )
    print("Bootstrap V4 vs V2 (cal):", verification_ablation["bootstrap_significance"]["V4_vs_V2_cal"])
    print("Bootstrap V4 vs V3 (cal):", verification_ablation["bootstrap_significance"]["V4_vs_V3_cal"])
    print("Bootstrap V5 vs V2 (cal):", verification_ablation["bootstrap_significance"]["V5_vs_V2_cal"])
    print("\n================ ROUTING PARETO (TEST n=1000, V4 GRPO Deep) ================")
    for b in ["5000", "10000", "16000", "25000"]:
        line = [f"Budget {b:>5s}:"]
        for rname in ("margin_threshold", "score_mlp", "zeroshot_jev", "lora_jev_calibrated"):
            p = routers_eval[rname]["pareto"][b]
            line.append(f"{rname}={p['new']['R@1']:.2f}% (HFR={p['flips']['HFR']:.2f}%)")
        print(" | ".join(line))
    print(f"\nSaved complete Choice-1 results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
