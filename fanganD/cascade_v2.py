"""fanganD v2: Leak-Free Multimodal Ranker + 3-Stage Cost-Aware Cascade + Neyman-Pearson CRC.

Addresses both root causes diagnosed in fanganD:
1. Strategy / operating-point saturation:
   - Replaces forced 100%-light + forced 27,824-call budget-filling with a 3-stage
     adaptive cascade (Accept [0 calls] -> Light [5 calls] -> Deep [16/32 calls])
     guided by cost-normalized expected net gain and Net-Gain Abstention.
   - Evaluates both across the full VLM budget Pareto curve (2.5k .. 27.8k calls)
     and at the unconstrained net-gain optimal operating point.
2. Code / modeling fixes:
   - K-fold leave-one-gallery-out Out-of-Fold (OOF) base predictions eliminate
     in-sample residual overfitting when training multimodal rankers.
   - Enriched within-query VLM logit z-score, cross-stage delta (deep - light),
     confirmation-bias multi-positive indicators, and VLM-weighted visual consensus.
   - Cross-candidate self-attention + Qwen3-4B JEV video & 12-frame temporal PointerHead
     (comparing both frozen Qwen3-4B and fixed-bug LoRA with counterfactual hyps text).
   - Neyman-Pearson log-odds CRC statistic log(p_top / p_0) calibrated strictly on
     exchangeable coarse-correct queries, eliminating the -3 to -4 R@1 CRC drop.

Evaluates strictly without leakage on TWO benchmarks:
- Benchmark 1 (Gallery-Disjoint Holdout, Gallery 8, n=1000):
  galleries 0..3 ranker (4-fold OOF) | 4..5 router fit | 6 dev | 7 CRC calib | 8 holdout
- Benchmark 2 (MSR-VTT 1K-A JSFusion Test, test.jsonl, n=1000):
  hyperparameters frozen from Gallery 6; galleries 0..5 ranker (6-fold OOF) + 6 ranker dev |
  6..7 router fit | 8 CRC calib | test.jsonl one-shot evaluation.
"""
from __future__ import annotations

import argparse
import copy
import heapq
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cvr.calibration import crc_threshold, fit_temperature
from cvr.retriever import score_stats
from cvr.router import load_router
from cvr.utils import set_seed
from fanganC.common import atomic_json, digest, legacy, read_json, read_jsonl, resolve, snapshot_config
from fanganC.vendor.pointer import PointerHead
from fanganD.lib import BUDGET, K, ListwiseFusion, beta_ranks, build, fill_budget, metrics, paired_bootstrap


NEG_RE = re.compile(r"\b(no|not|without|nobody|nothing|never|none|neither)\b", re.I)
TEMP_RE = re.compile(r"\b(then|before|after|while|start|starts|starting|finish|finishes|first|finally|turn|turns)\b", re.I)
COUNT_RE = re.compile(r"\b(two|three|four|five|six|both|couple|several|many|group|2|3|4|5)\b", re.I)

BUDGET_GRID = (2500, 4000, 5000, 8000, 10000, 12000, 15000, 20000, 25000, BUDGET)


def logit_np(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    c = np.clip(p, eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def build_candidate_features(rows: list[dict], vv_sim: np.ndarray, qf_max: np.ndarray,
                             use_light: bool, use_deep: bool) -> np.ndarray:
    """Build 38-dim per-candidate relative, cross-stage, and visual-consensus features."""
    out = np.zeros((len(rows), K, 38), dtype=np.float32)
    pos = np.arange(K, dtype=np.float32)
    for i, row in enumerate(rows):
        s = np.asarray(row["scores"][:K], dtype=np.float32)
        n = len(s)
        minmax = (s - s.min()) / (s.max() - s.min() + 1e-9)
        z = (s - s.mean()) / (s.std() + 1e-6)
        gap = float(s[0] - s[1]) if n >= 2 else 0.0

        light = np.zeros(K, dtype=np.float32)
        l_mask = np.zeros(K, dtype=np.float32)
        l_logit = np.zeros(K, dtype=np.float32)
        l_z = np.zeros(K, dtype=np.float32)
        l_maxgap = np.zeros(K, dtype=np.float32)
        l_rank = np.zeros(K, dtype=np.float32)
        l_top_gap = 0.0
        l_multi_pos = 0.0
        if use_light:
            v = np.asarray(row["light_scores"][:K], dtype=np.float32)
            kl = len(v)
            light[:kl] = v
            l_mask[:kl] = 1.0
            lv = logit_np(v)
            l_logit[:kl] = lv
            l_z[:kl] = (lv - lv.mean()) / (lv.std() + 1e-5)
            l_maxgap[:kl] = lv - lv.max()
            l_rank[:kl] = 1.0 - np.argsort(np.argsort(-v)) / max(kl - 1, 1)
            sv = np.sort(v)
            l_top_gap = float(sv[-1] - sv[-2]) if kl >= 2 else 0.0
            l_multi_pos = float((v > 0.7).sum() >= 2)

        deep = np.zeros(K, dtype=np.float32)
        d_mask = np.zeros(K, dtype=np.float32)
        d_logit = np.zeros(K, dtype=np.float32)
        d_z = np.zeros(K, dtype=np.float32)
        d_maxgap = np.zeros(K, dtype=np.float32)
        d_rank = np.zeros(K, dtype=np.float32)
        d_top_gap = 0.0
        has_cf = float(len(row.get("hyps", [])) > 0) if use_deep else 0.0
        if use_deep:
            v = np.asarray(row["deep_scores"][:K], dtype=np.float32)
            kd = len(v)
            deep[:kd] = v
            d_mask[:kd] = 1.0
            dv = logit_np(v)
            d_logit[:kd] = dv
            d_z[:kd] = (dv - dv.mean()) / (dv.std() + 1e-5)
            d_maxgap[:kd] = dv - dv.max()
            d_rank[:kd] = 1.0 - np.argsort(np.argsort(-v)) / max(kd - 1, 1)
            sv = np.sort(v)
            d_top_gap = float(sv[-1] - sv[-2]) if kd >= 2 else 0.0

        both = l_mask * d_mask
        diff_prob = (deep - light) * both
        diff_logit = (d_logit - l_logit) * both
        agree_ld = float(light.argmax() == deep.argmax()) if (use_light and use_deep) else 0.0

        # Visual consensus transfer across Top-16 using VLM evidence weights
        vv = vv_sim[i]
        v_sim_c0 = vv[:, 0]
        v_sim_l = np.zeros(K, dtype=np.float32)
        v_sim_d = np.zeros(K, dtype=np.float32)
        if use_light:
            kl = int(l_mask.sum())
            wl = np.exp(l_logit[:kl] - l_logit[:kl].max())
            wl /= wl.sum() + 1e-9
            v_sim_l = vv[:, :kl] @ wl
        if use_deep:
            kd = int(d_mask.sum())
            wd = np.exp(d_logit[:kd] - d_logit[:kd].max())
            wd /= wd.sum() + 1e-9
            v_sim_d = vv[:, :kd] @ wd

        f_peak = qf_max[i]
        f_peak_z = (f_peak - f_peak.mean()) / (f_peak.std() + 1e-6)

        cols = [
            minmax, z, s - s[0], np.log1p(pos), (pos == 0) * 1.0, (pos < 5) * 1.0,
            light, l_logit / 10.0, l_z, l_maxgap / 10.0, l_mask,
            (l_rank == 1.0) * l_mask, l_rank * l_mask, light * minmax,
            deep, d_logit / 10.0, d_z, d_maxgap / 10.0, d_mask,
            (d_rank == 1.0) * d_mask, d_rank * d_mask, deep * minmax, (deep - deep.max()) * d_mask,
            diff_prob, diff_logit / 10.0, np.full(K, agree_ld) * both, np.full(K, has_cf) * d_mask,
            np.full(K, l_top_gap) * l_mask, np.full(K, l_multi_pos) * l_mask, np.full(K, d_top_gap) * d_mask,
            deep * light, (pos == 0) * gap / 10.0, deep * (pos == 0), light * (pos == 0),
            v_sim_c0, v_sim_l, v_sim_d, f_peak_z,
        ]
        out[i, :n] = np.stack(cols, axis=1)[:n]
    return out


class TorchListwiseMLP(nn.Module):
    """Fast GPU listwise MLP with proper hidden bias, LayerNorm, and dropout."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_oof_base_ranker(X_all: np.ndarray, gt_all: np.ndarray, train_ids: np.ndarray,
                        fold_ids: np.ndarray, dev_ids: np.ndarray, device: torch.device,
                        seeds: tuple[int, ...] = (0, 1, 2)) -> tuple[np.ndarray, float]:
    """Fit K-fold gallery-disjoint OOF ensemble on train_ids; average all fold*seed models outside train_ids."""
    N, _, D = X_all.shape
    oof_logits = np.zeros((N, K), dtype=np.float32)
    eval_Mask = np.ones(N, dtype=bool)
    eval_Mask[train_ids] = False
    eval_indices = np.flatnonzero(eval_Mask)
    eval_accum = np.zeros((len(eval_indices), K), dtype=np.float32)

    unique_folds = np.unique(fold_ids[train_ids])
    total_models = 0
    X_t = torch.as_tensor(X_all, dtype=torch.float32, device=device)
    gt_t = torch.as_tensor(gt_all, dtype=torch.long, device=device)

    for fold in unique_folds:
        val_fold = train_ids[fold_ids[train_ids] == fold]
        tr_fold = train_ids[fold_ids[train_ids] != fold]
        tr_valid = tr_fold[gt_all[tr_fold] >= 0]
        val_valid = val_fold[gt_all[val_fold] >= 0]

        mu = X_t[tr_valid].mean(dim=(0, 1), keepdim=True)
        sd = X_t[tr_valid].std(dim=(0, 1), keepdim=True).clamp_min(1e-5)

        fold_pred = np.zeros((len(val_fold), K), dtype=np.float32)
        for seed in seeds:
            torch.manual_seed(42 + int(fold) * 17 + seed)
            model = TorchListwiseMLP(D, hidden=32, dropout=0.1).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)
            best_loss = float("inf")
            best_state = None
            x_tr = (X_t[tr_valid] - mu) / sd
            y_tr = gt_t[tr_valid]
            x_va = (X_t[val_valid] - mu) / sd
            y_va = gt_t[val_valid]

            for ep in range(1, 221):
                model.train()
                opt.zero_grad(set_to_none=True)
                logits = model(x_tr)
                loss = F.cross_entropy(logits, y_tr)
                loss.backward()
                opt.step()
                sched.step()
                if ep % 10 == 0:
                    model.eval()
                    with torch.no_grad():
                        vloss = float(F.cross_entropy(model(x_va), y_va).item())
                    if vloss < best_loss:
                        best_loss = vloss
                        best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                fold_pred += model((X_t[val_fold] - mu) / sd).cpu().numpy() / len(seeds)
                eval_accum += model((X_t[eval_indices] - mu) / sd).cpu().numpy()
                total_models += 1
        oof_logits[val_fold] = fold_pred

    oof_logits[eval_indices] = eval_accum / max(total_models, 1)
    dev_valid = dev_ids[gt_all[dev_ids] >= 0]
    dev_ce = float(F.cross_entropy(
        torch.as_tensor(oof_logits[dev_valid]), torch.as_tensor(gt_all[dev_valid], dtype=torch.long)
    ).item())
    return oof_logits, dev_ce


class MultimodalSetRanker(nn.Module):
    """Cross-candidate set interaction + Qwen-JEV video & temporal-frame PointerHead on OOF base logits."""

    def __init__(self, feat_dim: int, text_dim: int, clip_dim: int, use_visual: bool = True,
                 cand_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.use_visual = use_visual
        self.cand_proj = nn.Sequential(
            nn.Linear(feat_dim + 1, cand_dim),
            nn.LayerNorm(cand_dim),
            nn.GELU(),
        )
        self.self_attn = nn.MultiheadAttention(cand_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(cand_dim)
        self.q_ctx = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, cand_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.res_head = nn.Linear(cand_dim * 2, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        if use_visual:
            self.q_video = nn.Sequential(nn.LayerNorm(text_dim), nn.Dropout(dropout), nn.Linear(text_dim, clip_dim))
            self.video_ptr = PointerHead(clip_dim, 128, head_norm="layernorm", similarity="cosine", logit_scale=10.0)
            self.q_frame = nn.Sequential(nn.LayerNorm(text_dim), nn.Dropout(dropout), nn.Linear(text_dim, clip_dim))
            self.frame_ptr = PointerHead(clip_dim, 128, head_norm="layernorm", similarity="cosine", logit_scale=10.0)
            self.vis_scale = nn.Parameter(torch.tensor([0.05, 0.02]))

    def forward(self, x_norm: torch.Tensor, base_logits: torch.Tensor, h_text: torch.Tensor,
                videos: torch.Tensor | None = None, frames: torch.Tensor | None = None,
                frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        base_prob = base_logits.softmax(dim=-1).unsqueeze(-1)
        c = self.cand_proj(torch.cat([x_norm, base_prob], dim=-1))
        attn_out, _ = self.self_attn(c, c, c, need_weights=False)
        c = self.attn_norm(c + attn_out)
        q = self.q_ctx(h_text.float()).unsqueeze(1).expand_as(c)
        scores = base_logits + self.res_head(torch.cat([c, c * q], dim=-1)).squeeze(-1)

        if self.use_visual and videos is not None:
            v_sem = self.video_ptr(videos, self.q_video(h_text.float()))
            scores = scores + self.vis_scale[0] * v_sem
            if frames is not None and frame_mask is not None:
                B, G, T, D = frames.shape
                qf = F.normalize(self.q_frame(h_text.float()), dim=-1)
                fn = F.normalize(frames.float(), dim=-1)
                sim = torch.einsum("bd,bgtd->bgt", qf, fn).masked_fill(~frame_mask, -1e4)
                w = (sim * 8.0).softmax(dim=-1).unsqueeze(-1)
                pooled_f = (frames.float() * w).sum(dim=2)
                f_sem = self.frame_ptr(pooled_f, self.q_frame(h_text.float()))
                scores = scores + self.vis_scale[1] * f_sem
        return scores


def train_multimodal_ranker(
    X_all: np.ndarray, base_oof: np.ndarray, gt_all: np.ndarray, h_text: torch.Tensor,
    v_clip: torch.Tensor, f_clip: torch.Tensor, f_mask: torch.Tensor, c_idx: torch.Tensor,
    train_ids: np.ndarray, dev_ids: np.ndarray, device: torch.device,
    use_visual: bool = True, seeds: tuple[int, ...] = (0, 1, 2), epochs: int = 12, batch_size: int = 32
) -> tuple[np.ndarray, dict]:
    """Train regularized MultimodalSetRanker ensemble on OOF logits, selecting best epoch by dev CE."""
    tr_valid = train_ids[gt_all[train_ids] >= 0]
    dev_valid = dev_ids[gt_all[dev_ids] >= 0]
    X_t = torch.as_tensor(X_all, dtype=torch.float32, device=device)
    base_t = torch.as_tensor(base_oof, dtype=torch.float32, device=device)
    gt_t = torch.as_tensor(gt_all, dtype=torch.long, device=device)

    mu = X_t[tr_valid].mean(dim=(0, 1), keepdim=True)
    sd = X_t[tr_valid].std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
    X_norm = (X_t - mu) / sd

    preds = np.zeros_like(base_oof)
    dev_ces = []
    for seed in seeds:
        set_seed(100 + seed)
        model = MultimodalSetRanker(
            X_all.shape[-1], h_text.shape[-1], v_clip.shape[-1], use_visual=use_visual, cand_dim=32, dropout=0.2
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        total_steps = epochs * int(math.ceil(len(tr_valid) / batch_size))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1))
        rng = np.random.default_rng(100 + seed)
        best_ce = float("inf")
        best_state = None

        def eval_split(ids_arr: np.ndarray) -> torch.Tensor:
            model.eval()
            outs = []
            with torch.no_grad():
                for st in range(0, len(ids_arr), 128):
                    b = ids_arr[st:st + 128]
                    cid = c_idx[b]
                    outs.append(model(
                        X_norm[b], base_t[b], h_text[b],
                        v_clip[cid] if use_visual else None,
                        f_clip[cid] if use_visual else None,
                        f_mask[cid] if use_visual else None,
                    ))
            return torch.cat(outs, dim=0)

        # Record epoch 0 (exact base_oof) so training can never degrade dev CE below base if noisy
        init_dev = eval_split(dev_valid)
        best_ce = float(F.cross_entropy(init_dev, gt_t[dev_valid]).item())
        best_state = copy.deepcopy(model.state_dict())

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(tr_valid)
            for st in range(0, len(perm), batch_size):
                b = perm[st:st + batch_size]
                cid = c_idx[b]
                opt.zero_grad(set_to_none=True)
                out = model(
                    X_norm[b], base_t[b], h_text[b],
                    v_clip[cid] if use_visual else None,
                    f_clip[cid] if use_visual else None,
                    f_mask[cid] if use_visual else None,
                )
                loss = F.cross_entropy(out, gt_t[b])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            dev_out = eval_split(dev_valid)
            ce = float(F.cross_entropy(dev_out, gt_t[dev_valid]).item())
            if ce < best_ce:
                best_ce = ce
                best_state = copy.deepcopy(model.state_dict())

        dev_ces.append(best_ce)
        model.load_state_dict(best_state)
        all_ids = np.arange(len(X_all))
        preds += eval_split(all_ids).cpu().numpy() / len(seeds)

    return preds, {"mean_seed_dev_ce": float(np.mean(dev_ces)), "seed_dev_ces": dev_ces}


def build_cf_evidence_prompt(row: dict) -> str:
    """Semantic prompt for LoRA ablation: includes counterfactual hypotheses & conflict structure."""
    hyps = row.get("hyps") or []
    hyps_str = "; ".join(f"({i+1}) {h}" for i, h in enumerate(hyps[:3])) if hyps else "none"
    l_scores = np.asarray(row["light_scores"], dtype=float)
    l_top = int(l_scores.argmax())
    margin = float(row["scores"][0] - row["scores"][1])
    return (
        f"Query: {row['text']}\n"
        f"Counterfactual hypotheses: {hyps_str}\n"
        f"Coarse top1-top2 margin: {margin:.4f} | Light top candidate: #{l_top + 1} "
        f"(top1 Yes={l_scores[0]:.3f}, max Yes={l_scores.max():.3f})\n"
        "Assess constraint fragility, counterfactual quality, and candidate alignment."
    )


def train_lora_ablation_ranker(
    rows: list[dict], X_light: np.ndarray, X_deep: np.ndarray,
    base_light_oof: np.ndarray, base_deep_oof: np.ndarray, gt_all: np.ndarray,
    v_clip: torch.Tensor, f_clip: torch.Tensor, f_mask: torch.Tensor, c_idx: torch.Tensor,
    train_ids: np.ndarray, dev_ids: np.ndarray, base_model_path: str, device: torch.device,
    out_dir: Path
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, dict]:
    """Clean LoRA ablation: feeds Query + Counterfactual hyps, trained on OOF logits without sign bug."""
    tok, model = load_router(base_model_path, device=str(device), train=True, lora_r=8, lora_alpha=16)
    model.config.use_cache = False
    prompts = [build_cf_evidence_prompt(r) for r in rows]
    tokens = tok(prompts, truncation=True, max_length=320)["input_ids"]

    def encode_batch(ids_arr: np.ndarray) -> torch.Tensor:
        batch = tok.pad({"input_ids": [tokens[int(i)] for i in ids_arr]}, return_tensors="pt").to(device)
        states = model.get_base_model().model(**batch, use_cache=False).last_hidden_state
        pos = torch.arange(states.shape[1], device=device).expand_as(batch.attention_mask)
        last = pos.masked_fill(batch.attention_mask == 0, -1).max(dim=1).values
        return states[torch.arange(len(ids_arr), device=device), last]

    # First extract frozen CF-prompt states for fair comparison
    model.eval()
    frozen_chunks = []
    with torch.no_grad():
        for st in range(0, len(rows), 16):
            frozen_chunks.append(encode_batch(np.arange(st, min(st + 16, len(rows)))).detach())
    frozen_cf_states = torch.cat(frozen_chunks, dim=0)

    tr_valid = train_ids[gt_all[train_ids] >= 0]
    dev_valid = dev_ids[gt_all[dev_ids] >= 0]
    gt_t = torch.as_tensor(gt_all, dtype=torch.long, device=device)

    Xl_t = torch.as_tensor(X_light, dtype=torch.float32, device=device)
    Xd_t = torch.as_tensor(X_deep, dtype=torch.float32, device=device)
    mu_l, sd_l = Xl_t[tr_valid].mean((0, 1), keepdim=True), Xl_t[tr_valid].std((0, 1), keepdim=True).clamp_min(1e-5)
    mu_d, sd_d = Xd_t[tr_valid].mean((0, 1), keepdim=True), Xd_t[tr_valid].std((0, 1), keepdim=True).clamp_min(1e-5)
    Xl_n, Xd_n = (Xl_t - mu_l) / sd_l, (Xd_t - mu_d) / sd_d
    bl_t = torch.as_tensor(base_light_oof, dtype=torch.float32, device=device)
    bd_t = torch.as_tensor(base_deep_oof, dtype=torch.float32, device=device)

    head_l = MultimodalSetRanker(X_light.shape[-1], frozen_cf_states.shape[-1], v_clip.shape[-1], True).to(device)
    head_d = MultimodalSetRanker(X_deep.shape[-1], frozen_cf_states.shape[-1], v_clip.shape[-1], True).to(device)

    # Phase 1: warm up heads for 4 epochs on frozen CF states
    warm_opt = torch.optim.AdamW(list(head_l.parameters()) + list(head_d.parameters()), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(42)
    for _ in range(4):
        head_l.train()
        head_d.train()
        for st in range(0, len(tr_valid), 32):
            b = rng.permutation(tr_valid)[st:st + 32]
            cid = c_idx[b]
            warm_opt.zero_grad(set_to_none=True)
            sl = head_l(Xl_n[b], bl_t[b], frozen_cf_states[b], v_clip[cid], f_clip[cid], f_mask[cid])
            sd_out = head_d(Xd_n[b], bd_t[b], frozen_cf_states[b], v_clip[cid], f_clip[cid], f_mask[cid])
            loss = 0.5 * (F.cross_entropy(sl, gt_t[b]) + F.cross_entropy(sd_out, gt_t[b]))
            loss.backward()
            warm_opt.step()

    # Phase 2: joint LoRA fine-tuning (1 epoch, microbatch=8, grad_accum=2, cosine decay, dev CE selection)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    joint_opt = torch.optim.AdamW([
        {"params": list(head_l.parameters()) + list(head_d.parameters()), "lr": 1e-4, "weight_decay": 1e-2},
        {"params": lora_params, "lr": 2e-5, "weight_decay": 1e-2},
    ])

    def eval_joint(ids_arr: np.ndarray, use_live: bool) -> tuple[torch.Tensor, torch.Tensor]:
        model.eval()
        head_l.eval()
        head_d.eval()
        ol, od = [], []
        with torch.no_grad():
            for st in range(0, len(ids_arr), 16):
                b = ids_arr[st:st + 16]
                h = encode_batch(b) if use_live else frozen_cf_states[b]
                cid = c_idx[b]
                ol.append(head_l(Xl_n[b], bl_t[b], h, v_clip[cid], f_clip[cid], f_mask[cid]))
                od.append(head_d(Xd_n[b], bd_t[b], h, v_clip[cid], f_clip[cid], f_mask[cid]))
        return torch.cat(ol, 0), torch.cat(od, 0)

    dl0, dd0 = eval_joint(dev_valid, use_live=False)
    best_ce = 0.5 * float(F.cross_entropy(dl0, gt_t[dev_valid]) + F.cross_entropy(dd0, gt_t[dev_valid]))
    best_hl = copy.deepcopy(head_l.state_dict())
    best_hd = copy.deepcopy(head_d.state_dict())
    best_lora = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
    history = [{"step": 0, "dev_ce": best_ce}]

    perm = rng.permutation(tr_valid)
    steps = int(math.ceil(len(perm) / 8))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(joint_opt, T_max=max(steps // 2, 1))
    model.train()
    head_l.train()
    head_d.train()
    joint_opt.zero_grad(set_to_none=True)

    for step, st in enumerate(range(0, len(perm), 8), 1):
        b = perm[st:st + 8]
        cid = c_idx[b]
        h = encode_batch(b)
        sl = head_l(Xl_n[b], bl_t[b], h, v_clip[cid], f_clip[cid], f_mask[cid])
        sd_out = head_d(Xd_n[b], bd_t[b], h, v_clip[cid], f_clip[cid], f_mask[cid])
        loss = 0.5 * (F.cross_entropy(sl, gt_t[b]) + F.cross_entropy(sd_out, gt_t[b])) / 2.0
        loss.backward()
        if step % 2 == 0 or st + 8 >= len(perm):
            nn.utils.clip_grad_norm_(lora_params + list(head_l.parameters()) + list(head_d.parameters()), 1.0)
            joint_opt.step()
            sched.step()
            joint_opt.zero_grad(set_to_none=True)
        if step in (steps // 3, (2 * steps) // 3, steps):
            dl, dd = eval_joint(dev_valid, use_live=True)
            ce = 0.5 * float(F.cross_entropy(dl, gt_t[dev_valid]) + F.cross_entropy(dd, gt_t[dev_valid]))
            history.append({"step": step, "dev_ce": ce})
            print(f"  [LoRA ablation] step {step}/{steps} dev_ce={ce:.4f} (best={best_ce:.4f})", flush=True)
            if ce < best_ce:
                best_ce = ce
                best_hl = copy.deepcopy(head_l.state_dict())
                best_hd = copy.deepcopy(head_d.state_dict())
                best_lora = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
            model.train()
            head_l.train()
            head_d.train()

    head_l.load_state_dict(best_hl)
    head_d.load_state_dict(best_hd)
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in best_lora:
                p.copy_(best_lora[k].to(device))
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "lora_adapter"))
    all_l, all_d = eval_joint(np.arange(len(rows)), use_live=True)

    del model, tok
    torch.cuda.empty_cache()
    return all_l.cpu().numpy(), all_d.cpu().numpy(), frozen_cf_states, {"history": history, "best_dev_ce": best_ce}


# ---------------------------------------------------------------------------
# 3-Stage Adaptive Cascade Router (Accept -> Light -> Deep + Net-Gain Abstain)
# ---------------------------------------------------------------------------
def build_stage0_features(rows: list[dict], vv_sim: np.ndarray, qf_max: np.ndarray,
                          jev_pca: np.ndarray, stat_temp: float, stat_k: int) -> np.ndarray:
    """Strictly pre-VLM features for Stage-0 Accept vs Verify decision."""
    feats = []
    for i, r in enumerate(rows):
        st = score_stats(r["scores"], stat_temp, stat_k)
        s = np.asarray(r["scores"][:K], dtype=np.float32)
        txt = r["text"]
        f_gap = float(qf_max[i, 0] - qf_max[i, 1])
        v01 = float(vv_sim[i, 0, 1])
        v0_mean = float(vv_sim[i, 0, 1:5].mean())
        row_f = [
            s[0], s[0] - s[1], s[0] - s[2], s[0] - s[4], float(s.std()),
            st["entropy"], st["p_top1"], len(txt.split()) / 20.0,
            float(bool(NEG_RE.search(txt))), float(bool(TEMP_RE.search(txt))), float(bool(COUNT_RE.search(txt))),
            v01, v0_mean, f_gap,
            *jev_pca[i],
        ]
        feats.append(row_f)
    return np.asarray(feats, dtype=np.float64)


def build_stage1_features(rows: list[dict], light_logits: np.ndarray, vv_sim: np.ndarray,
                          jev_pca: np.ndarray, stat_temp: float, stat_k: int) -> np.ndarray:
    """Strictly post-Light, pre-Deep features for Stage-1 Escalation decision."""
    p_rank = torch.from_numpy(light_logits).float().softmax(dim=-1).numpy()
    p_sorted = np.sort(p_rank, axis=1)
    top_idx = light_logits.argmax(axis=1)

    feats = []
    for i, r in enumerate(rows):
        st = score_stats(r["scores"], stat_temp, stat_k)
        s = np.asarray(r["scores"][:K], dtype=np.float32)
        ls = np.asarray(r["light_scores"], dtype=np.float32)
        ls_sorted = np.sort(ls)
        p = p_rank[i]
        ent = float(-(p * np.log(np.clip(p, 1e-8, 1.0))).sum() / math.log(K))
        has_cf = float(len(r.get("hyps", [])) > 0)
        n_hyps = len(r.get("hyps", [])) / 3.0
        txt = r["text"]
        # Key domain signals: (a) Top-5 all rejected -> GT likely in 6..16; (b) Multi-positive confirmation bias
        all_rejected = float(ls_sorted[-1] < 0.25)
        multi_yes = float((ls > 0.70).sum() >= 2)
        unanimous_top0 = float(ls[0] > 0.85 and ls_sorted[-2] < 0.25 and top_idx[i] == 0)

        row_f = [
            p_sorted[i, -1], p_sorted[i, -2], p_sorted[i, -1] - p_sorted[i, -2], ent,
            p[0], float(top_idx[i] == 0), float(top_idx[i] >= 5),
            ls[0], ls_sorted[-1], ls_sorted[-2], ls_sorted[-1] - ls_sorted[-2],
            ls_sorted[-1] - ls[0], float(ls.mean()), float(ls.std()),
            float(ls.argmax() == top_idx[i]), all_rejected, multi_yes, unanimous_top0,
            s[0] - s[1], st["entropy"], has_cf, n_hyps,
            float(bool(NEG_RE.search(txt))), float(bool(TEMP_RE.search(txt))), float(bool(COUNT_RE.search(txt))),
            float(vv_sim[i, top_idx[i], 0]),
            *jev_pca[i],
        ]
        feats.append(row_f)
    return np.asarray(feats, dtype=np.float64)


def fit_soft_hard_multinomial(
    X: np.ndarray, hard_y: np.ndarray, soft_probs: np.ndarray | None,
    fit_ids: np.ndarray, cal_ids: np.ndarray | None = None, l2_grid: tuple[float, ...] = (0.02, 0.1, 0.5)
) -> tuple[np.ndarray, dict]:
    """Fit regularized 3-class {harm, neutral, fix} model with optional soft GT-delta distillation + temp scaling."""
    z_all = torch.as_tensor(X, dtype=torch.float64)
    mu = z_all[fit_ids].mean(0)
    sd = z_all[fit_ids].std(0, unbiased=False).clamp_min(1e-6)
    z = (z_all - mu) / sd

    # 2-fold CV inside fit_ids to select L2 penalty cleanly
    n_fit = len(fit_ids)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_fit)
    folds = [fit_ids[perm[:n_fit // 2]], fit_ids[perm[n_fit // 2:]]]

    def train_once(tr_idx: np.ndarray, l2: float) -> tuple[torch.Tensor, torch.Tensor]:
        tx = z[tr_idx]
        ty_hard = torch.as_tensor(hard_y[tr_idx] + 1, dtype=torch.long)
        ty_soft = torch.as_tensor(soft_probs[tr_idx], dtype=torch.float64) if soft_probs is not None else None
        w = torch.zeros((z.shape[1], 3), dtype=torch.float64, requires_grad=True)
        b = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=120, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            lg = tx @ w + b
            ce = F.cross_entropy(lg, ty_hard)
            if ty_soft is not None:
                logp = F.log_softmax(lg, dim=-1)
                soft_ce = -(ty_soft * logp).sum(dim=-1).mean()
                loss = 0.5 * ce + 0.5 * soft_ce
            else:
                loss = ce
            loss = loss + l2 * w.square().mean()
            loss.backward()
            return loss

        opt.step(closure)
        return w.detach(), b.detach()

    best_l2, best_cv = l2_grid[0], float("inf")
    for l2 in l2_grid:
        cv_loss = 0.0
        for f_i in range(2):
            va, tr = folds[f_i], folds[1 - f_i]
            w, b = train_once(tr, l2)
            with torch.no_grad():
                cv_loss += float(F.cross_entropy(z[va] @ w + b, torch.as_tensor(hard_y[va] + 1, dtype=torch.long)))
        if cv_loss < best_cv:
            best_cv, best_l2 = cv_loss, l2

    w, b = train_once(fit_ids, best_l2)
    with torch.no_grad():
        logits = (z @ w + b).numpy()
    T = 1.0
    if cal_ids is not None and len(cal_ids) > 0:
        T, _ = fit_temperature(logits[cal_ids], hard_y[cal_ids] + 1)
    scaled = logits / T
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs, {"best_l2": best_l2, "temperature": T}


def soft_outcome_targets(light_logits: np.ndarray, deep_logits: np.ndarray, gt: np.ndarray,
                         hard_y: np.ndarray) -> np.ndarray:
    """Combine continuous GT probability delta p_deep(gt) - p_light(gt) with hard flip indicators."""
    pl = torch.from_numpy(light_logits).float().softmax(dim=-1).numpy()
    pd = torch.from_numpy(deep_logits).float().softmax(dim=-1).numpy()
    out = np.zeros((len(gt), 3), dtype=np.float64)
    for i, g in enumerate(gt):
        if g >= 0:
            delta = float(pd[i, g] - pl[i, g])
            sh = max(-delta, 0.0)
            sf = max(delta, 0.0)
            ss = max(0.0, 1.0 - sh - sf)
            soft = np.array([sh, ss, sf], dtype=np.float64)
            hard = np.eye(3, dtype=np.float64)[hard_y[i] + 1]
            out[i] = 0.6 * hard + 0.4 * soft
        else:
            out[i, hard_y[i] + 1] = 1.0
    return out


def allocate_three_stage(
    u_light: np.ndarray, u_deep: np.ndarray, costs: np.ndarray, budget: int,
    tau_accept: float = -1e9, tau_abstain: float = -1e9
) -> tuple[np.ndarray, int]:
    """Online Marginal-ROI Priority Queue over {0: accept -> 1: light -> 2: deep}.

    Initially only (0 -> 1: run Light) transitions are visible (strictly pre-VLM).
    Whenever query i executes Light, its post-Light (1 -> 2: escalate to Deep) transition
    is revealed and pushed into the marginal-gain-per-call priority queue.
    Transitions with expected net utility <= tau_abstain (or u_light <= tau_accept for 0->1)
    are abstained rather than burning budget on negative-expectation interventions.
    """
    n = len(u_light)
    action = np.zeros(n, dtype=np.int64)  # 0 = Accept (0 calls)
    spent = 0

    # Max-heap via (-roi_per_call, tie_breaker_idx, stage_target, query_idx)
    heap: list[tuple[float, int, int, int]] = []
    for i in range(n):
        if u_light[i] > tau_accept:
            c1 = max(int(costs[i, 1]), 1)
            heapq.heappush(heap, (-float(u_light[i]) / c1, int(i), 1, int(i)))

    while heap:
        neg_roi, _, target_stage, i = heapq.heappop(heap)
        u_val = float(u_light[i]) if target_stage == 1 else float(u_deep[i])
        if u_val <= tau_abstain:
            continue
        step_cost = int(costs[i, target_stage])
        if spent + step_cost > budget:
            continue
        spent += step_cost
        action[i] = target_stage
        if target_stage == 1 and u_deep[i] > tau_abstain:
            c2 = max(int(costs[i, 2]), 1)
            heapq.heappush(heap, (-float(u_deep[i]) / c2, int(i), 2, int(i)))

    return action, int(spent)


def eval_actions(
    action: np.ndarray, light_logits: np.ndarray, deep_logits: np.ndarray,
    gt: np.ndarray, orig_ranks: np.ndarray, costs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute final per-query ranks, effective logits, and retrieval/flip/cost summary."""
    n = len(action)
    r_l = np.where(gt >= 0, (np.argsort(-light_logits, 1, kind="stable") == gt[:, None]).argmax(1) + 1, orig_ranks)
    r_d = np.where(gt >= 0, (np.argsort(-deep_logits, 1, kind="stable") == gt[:, None]).argmax(1) + 1, orig_ranks)
    final_ranks = np.where(action == 0, orig_ranks, np.where(action == 1, r_l, r_d))

    # Construct synthetic logits for action==0 so candidate 0 is unchallenged
    accept_logits = np.full_like(light_logits, -20.0)
    accept_logits[:, 0] = 20.0
    eff_logits = np.where((action == 0)[:, None], accept_logits,
                          np.where((action == 1)[:, None], light_logits, deep_logits))

    calls = int(costs[action >= 1, 1].sum() + costs[action == 2, 2].sum())
    orig_hit = orig_ranks == 1
    hit = final_ranks == 1
    harms = int((orig_hit & ~hit).sum())
    fixes = int((~orig_hit & hit).sum())
    summary = {
        **metrics(final_ranks),
        "calls": calls,
        "calls_per_query": round(calls / max(n, 1), 3),
        "route_counts": {
            "accept": int((action == 0).sum()),
            "light": int((action == 1).sum()),
            "deep": int((action == 2).sum()),
        },
        "fixes": fixes,
        "harms": harms,
        "HFR": round(harms / max(int(orig_hit.sum()), 1) * 100.0, 2),
    }
    return final_ranks, eff_logits, summary


def tune_router_hyperparams_on_dev(
    prob0: np.ndarray, prob1: np.ndarray, light_logits: np.ndarray, deep_logits: np.ndarray,
    gt: np.ndarray, orig_ranks: np.ndarray, costs: np.ndarray, dev_ids: np.ndarray
) -> dict:
    """Select risk-aversion weights (lam0, lam1) and abstention threshold tau_abstain strictly on dev_ids."""
    best = (1.0, 1.0, 0.0, -1e9)
    eval_budgets = [round(b * len(dev_ids) / 1000) for b in (4000, 8000, 12000, 15000, 20000, BUDGET)]

    for lam0 in (0.5, 1.0, 1.5):
        u0_dev = prob0[dev_ids, 2] - lam0 * prob0[dev_ids, 0]
        for lam1 in (0.5, 1.0, 1.5):
            u1_dev = prob1[dev_ids, 2] - lam1 * prob1[dev_ids, 0]
            for tau_abs in (0.0, 0.002, 0.005, 0.01):
                tot_score = 0.0
                for b in eval_budgets:
                    act, sp = allocate_three_stage(u0_dev, u1_dev, costs[dev_ids], b, tau_abs, tau_abs)
                    r, _, _ = eval_actions(act, light_logits[dev_ids], deep_logits[dev_ids],
                                           gt[dev_ids], orig_ranks[dev_ids], costs[dev_ids])
                    tot_score += float((r == 1).mean() * 100.0) - 0.008 * (sp / len(dev_ids))
                if tot_score > best[3]:
                    best = (lam0, lam1, float(tau_abs), tot_score)

    u0_opt = prob0[dev_ids, 2] - best[0] * prob0[dev_ids, 0]
    u1_opt = prob1[dev_ids, 2] - best[1] * prob1[dev_ids, 0]
    act_full, _ = allocate_three_stage(
        u0_opt, u1_opt, costs[dev_ids], round(BUDGET * len(dev_ids) / 1000), best[2], best[2]
    )
    return {
        "lam0": best[0],
        "tau_accept": best[2],
        "dev_accepted_queries": int((act_full == 0).sum()),
        "lam1": best[1],
        "tau_abstain": best[2],
    }


# ---------------------------------------------------------------------------
# Neyman-Pearson Likelihood-Ratio Conformal Risk Control (CRC)
# ---------------------------------------------------------------------------
def evaluate_crc_methods(
    action_cal: np.ndarray, logits_cal: np.ndarray, ranks_cal: np.ndarray, orig_cal: np.ndarray,
    action_ev: np.ndarray, logits_ev: np.ndarray, ranks_ev: np.ndarray, orig_ev: np.ndarray,
    costs_ev: np.ndarray, gt_cal: np.ndarray | None = None, alphas: tuple[float, ...] = (0.03, 0.05, 0.08, 0.10)
) -> dict:
    """Compare old top1-top2 gap CRC vs Neyman-Pearson log-odds log(p_top / p_0) CRC."""
    # Separate temperature calibration on Light vs Deep logits using cal split if gt_cal provided
    T_map = {1: 1.0, 2: 1.0}
    if gt_cal is not None:
        for act_id in (1, 2):
            m = (action_cal == act_id) & (gt_cal >= 0)
            if m.sum() >= 20:
                T_map[act_id], _ = fit_temperature(logits_cal[m], gt_cal[m])

    def scaled_probs_and_signals(act: np.ndarray, lg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc = lg.copy().astype(np.float64)
        for act_id in (1, 2):
            m = act == act_id
            if m.any():
                sc[m] /= T_map[act_id]
        sc -= sc.max(axis=1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(axis=1, keepdims=True)
        p_sort = np.sort(p, axis=1)
        gap = p_sort[:, -1] - p_sort[:, -2]

        top = sc.argmax(axis=1)
        changed = (act != 0) & (top != 0)
        # Neyman-Pearson log-likelihood ratio against coarse top-1 (candidate 0)
        np_llr = sc[np.arange(len(sc)), top] - sc[:, 0]
        # Unchanged queries NEVER cause top-1 harm (loss=0 identically); set safety to +inf
        np_safe = np.where(changed, np_llr, 1e9)
        return gap, np_safe

    gap_cal, np_cal = scaled_probs_and_signals(action_cal, logits_cal)
    gap_ev, np_ev = scaled_probs_and_signals(action_ev, logits_ev)

    good_cal = orig_cal == 1
    loss_cal = (ranks_cal[good_cal] != 1).astype(np.float64)

    out = {"temperatures": T_map, "curves": {}}
    calls = int(costs_ev[action_ev >= 1, 1].sum() + costs_ev[action_ev == 2, 2].sum())
    orig_hit_ev = orig_ev == 1

    for a in alphas:
        key = f"alpha_{a:.2f}"
        out["curves"][key] = {}
        for name, s_c, s_e in [("old_top1_top2_gap", gap_cal, gap_ev), ("neyman_pearson_llr", np_cal, np_ev)]:
            tau = crc_threshold(s_c[good_cal], loss_cal, a)
            final_r = np.where(s_e >= tau, ranks_ev, orig_ev)
            hit = final_r == 1
            harms = int((orig_hit_ev & ~hit).sum())
            fixes = int((~orig_hit_ev & hit).sum())
            out["curves"][key][name] = {
                **metrics(final_r),
                "threshold": float(tau),
                "fixes": fixes,
                "harms": harms,
                "HFR": round(harms / max(int(orig_hit_ev.sum()), 1) * 100.0, 2),
                "calls": calls,
                "_ranks": final_r,
            }
    return out


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark(
    name: str, rows: list[dict], fold_ids: np.ndarray,
    ranker_tr: np.ndarray, router_fit: np.ndarray, ranker_dev: np.ndarray,
    router_dev: np.ndarray, cal_ids: np.ndarray, eval_ids: np.ndarray,
    costs: np.ndarray, vv_sim: np.ndarray, qf_max: np.ndarray,
    h_jev: torch.Tensor, v_clip: torch.Tensor, f_clip: torch.Tensor, f_mask: torch.Tensor,
    c_idx: torch.Tensor, stage_cfg, device: torch.device, out_dir: Path,
    frozen_router_hparams: dict | None = None, run_lora: bool = True
) -> tuple[dict, dict]:
    t0 = time.time()
    print(f"\n==================== Running Benchmark: {name} ====================", flush=True)
    gt_all = np.array([r["cands"].index(r["gt"]) if r["gt"] in r["cands"] else -1 for r in rows], dtype=np.int64)
    orig_ranks = np.array([int(r["gt_rank"]) for r in rows], dtype=np.int64)
    budget_eval = round(BUDGET * len(eval_ids) / 1000)

    # PCA of pre-VLM Qwen3-4B JEV states (fitted strictly on ranker_tr + router_fit)
    fit_union = np.unique(np.concatenate([ranker_tr, router_fit]))
    h_np = h_jev.cpu().numpy().astype(np.float64)
    h_mean = h_np[fit_union].mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(h_np[fit_union] - h_mean, full_matrices=False)
    jev_pca = (h_np - h_mean) @ vt[:16].T

    # 0. Untrained / Original Baselines
    coarse_ev = orig_ranks[eval_ids]
    # M1: Original D0 reproduction (23-dim numpy ListwiseFusion seed=1 + 100% light + top_gap fill_budget)
    d0_l_data = build(rows, True, False)
    d0_d_data = build(rows, True, True)
    d0_m_l = ListwiseFusion(seed=1).fit([d0_l_data[i] for i in ranker_tr])
    d0_m_d = ListwiseFusion(seed=1).fit([d0_d_data[i] for i in ranker_tr])
    d0_logits_l = np.stack([d0_m_l.score(x) for x, _ in d0_l_data]).astype(np.float32)
    d0_logits_d = np.stack([d0_m_d.score(x) for x, _ in d0_d_data]).astype(np.float32)
    d0_gap = torch.from_numpy(d0_logits_l).softmax(-1).topk(2).values.numpy()
    d0_conf = d0_gap[:, 0] - d0_gap[:, 1]
    d0_sel_ev, _ = fill_budget(d0_conf[eval_ids], costs[eval_ids, 2], int(costs[eval_ids, 1].sum()), budget_eval)
    d0_act_ev = np.where(d0_sel_ev, 2, 1)
    d0_ranks_ev, d0_eff_ev, d0_summary = eval_actions(
        d0_act_ev, d0_logits_l[eval_ids], d0_logits_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
    )
    print(f"[{name}] M1_D0_cascade R@1={d0_summary['R@1']:.2f}% calls={d0_summary['calls']}", flush=True)

    # 1. Enriched 38-dim features + Leak-Free K-fold OOF Base Ranker (M2)
    X_l = build_candidate_features(rows, vv_sim, qf_max, use_light=True, use_deep=False)
    X_d = build_candidate_features(rows, vv_sim, qf_max, use_light=True, use_deep=True)
    oof_l, dev_ce_m2_l = fit_oof_base_ranker(X_l, gt_all, ranker_tr, fold_ids, ranker_dev, device)
    oof_d, dev_ce_m2_d = fit_oof_base_ranker(X_d, gt_all, ranker_tr, fold_ids, ranker_dev, device)

    m2_gap = torch.from_numpy(oof_l).softmax(-1).topk(2).values.numpy()
    m2_conf = m2_gap[:, 0] - m2_gap[:, 1]
    m2_sel_ev, _ = fill_budget(m2_conf[eval_ids], costs[eval_ids, 2], int(costs[eval_ids, 1].sum()), budget_eval)
    m2_act_ev = np.where(m2_sel_ev, 2, 1)
    m2_ranks_ev, _, m2_summary = eval_actions(
        m2_act_ev, oof_l[eval_ids], oof_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
    )
    print(f"[{name}] M2_oof_enriched R@1={m2_summary['R@1']:.2f}% (dev CE l={dev_ce_m2_l:.4f}, d={dev_ce_m2_d:.4f})", flush=True)

    # 2. M2b (Set-Attention only, no visual PointerHead) & M3 (Full Multimodal SetRanker with Frozen Qwen-JEV)
    set_l, info_set_l = train_multimodal_ranker(
        X_l, oof_l, gt_all, h_jev, v_clip, f_clip, f_mask, c_idx, ranker_tr, ranker_dev, device, use_visual=False
    )
    set_d, info_set_d = train_multimodal_ranker(
        X_d, oof_d, gt_all, h_jev, v_clip, f_clip, f_mask, c_idx, ranker_tr, ranker_dev, device, use_visual=False
    )
    mm_l, info_mm_l = train_multimodal_ranker(
        X_l, oof_l, gt_all, h_jev, v_clip, f_clip, f_mask, c_idx, ranker_tr, ranker_dev, device, use_visual=True
    )
    mm_d, info_mm_d = train_multimodal_ranker(
        X_d, oof_d, gt_all, h_jev, v_clip, f_clip, f_mask, c_idx, ranker_tr, ranker_dev, device, use_visual=True
    )

    # Evaluate M2b & M3 under exact untuned heuristic cascade (isolating pure Ranker training gain!)
    mm_gap = torch.from_numpy(mm_l).softmax(-1).topk(2).values.numpy()
    mm_conf = mm_gap[:, 0] - mm_gap[:, 1]
    mm_sel_ev, _ = fill_budget(mm_conf[eval_ids], costs[eval_ids, 2], int(costs[eval_ids, 1].sum()), budget_eval)
    mm_heur_act_ev = np.where(mm_sel_ev, 2, 1)
    m2b_ranks_ev, _, m2b_summary = eval_actions(
        mm_heur_act_ev, set_l[eval_ids], set_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
    )
    m3_ranks_ev, m3_heur_logits_ev, m3_heur_summary = eval_actions(
        mm_heur_act_ev, mm_l[eval_ids], mm_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
    )
    print(f"[{name}] M3_multimodal_frozen (heuristic route) R@1={m3_heur_summary['R@1']:.2f}% "
          f"(dev CE l={info_mm_l['mean_seed_dev_ce']:.4f}, d={info_mm_d['mean_seed_dev_ce']:.4f})", flush=True)

    # Optional M3_lora: Clean Qwen3-4B LoRA ablation with counterfactual hypotheses text
    lora_summary = None
    lora_ranks_ev = None
    if run_lora:
        lora_l, lora_d, _, lora_info = train_lora_ablation_ranker(
            rows, X_l, X_d, oof_l, oof_d, gt_all, v_clip, f_clip, f_mask, c_idx,
            ranker_tr, ranker_dev, str(resolve(stage_cfg.router.base_model)), device, out_dir / f"{name}_lora"
        )
        lora_ranks_ev, _, lora_summary = eval_actions(
            mm_heur_act_ev, lora_l[eval_ids], lora_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
        )
        lora_summary["dev_ce"] = lora_info["best_dev_ce"]
        print(f"[{name}] M3_lora_with_hyps (heuristic route) R@1={lora_summary['R@1']:.2f}%", flush=True)

    # Select frozen vs LoRA ranker strictly by dev CE (never touching eval_ids!)
    dev_valid = ranker_dev[gt_all[ranker_dev] >= 0]
    frozen_dev_ce = 0.5 * float(
        F.cross_entropy(torch.as_tensor(mm_l[dev_valid]), torch.as_tensor(gt_all[dev_valid]))
        + F.cross_entropy(torch.as_tensor(mm_d[dev_valid]), torch.as_tensor(gt_all[dev_valid]))
    )
    if run_lora and lora_summary["dev_ce"] < frozen_dev_ce - 0.002:
        sel_l, sel_d, sel_ranker_name = lora_l, lora_d, "M3_lora_with_hyps"
    else:
        sel_l, sel_d, sel_ranker_name = mm_l, mm_d, "M3_multimodal_frozen"
    print(f"[{name}] Dev-selected ranker: {sel_ranker_name} (frozen_dev_ce={frozen_dev_ce:.4f})", flush=True)

    # 3. Train Stage-0 (Accept) & Stage-1 (Escalate) Routers strictly on out-of-ranker-fit `router_fit`
    r_l_all = np.where(gt_all >= 0, (np.argsort(-sel_l, 1, kind="stable") == gt_all[:, None]).argmax(1) + 1, orig_ranks)
    r_d_all = np.where(gt_all >= 0, (np.argsort(-sel_d, 1, kind="stable") == gt_all[:, None]).argmax(1) + 1, orig_ranks)
    y0_hard = (r_l_all == 1).astype(np.int64) - (orig_ranks == 1).astype(np.int64)
    y1_hard = (r_d_all == 1).astype(np.int64) - (r_l_all == 1).astype(np.int64)
    y1_soft = soft_outcome_targets(sel_l, sel_d, gt_all, y1_hard)

    X0 = build_stage0_features(rows, vv_sim, qf_max, jev_pca, stage_cfg.retriever.stat_temp, stage_cfg.retriever.stat_k)
    X1 = build_stage1_features(rows, sel_l, vv_sim, jev_pca, stage_cfg.retriever.stat_temp, stage_cfg.retriever.stat_k)

    prob0, info_r0 = fit_soft_hard_multinomial(X0, y0_hard, None, router_fit, cal_ids)
    prob1, info_r1 = fit_soft_hard_multinomial(X1, y1_hard, y1_soft, router_fit, cal_ids)

    if frozen_router_hparams is None:
        hparams = tune_router_hyperparams_on_dev(
            prob0, prob1, sel_l, sel_d, gt_all, orig_ranks, costs, router_dev
        )
        print(f"[{name}] Tuned router hparams on dev: {hparams}", flush=True)
    else:
        hparams = dict(frozen_router_hparams)
        print(f"[{name}] Using frozen router hparams from Gallery 6: {hparams}", flush=True)

    u0_all = prob0[:, 2] - hparams["lam0"] * prob0[:, 0]
    u1_all = prob1[:, 2] - hparams["lam1"] * prob1[:, 0]

    # Untrained heuristic signals on the EXACT SAME M3 ranker (fair routing ablation!)
    sel_gap = torch.from_numpy(sel_l).softmax(-1).topk(2).values.numpy()
    heur_conf = sel_gap[:, 0] - sel_gap[:, 1]

    # 4. Budget Pareto Curves on eval_ids: Untrained Heuristic vs Learned 3-Stage vs Learned + Abstain
    pareto = {}
    for b in BUDGET_GRID:
        b_scaled = round(b * len(eval_ids) / 1000)
        entry = {}
        # (a) Untrained post-light heuristic (only valid when b_scaled >= 5000; below 5000 use coarse margin for light)
        if b_scaled >= int(costs[eval_ids, 1].sum()):
            sel_h, _ = fill_budget(heur_conf[eval_ids], costs[eval_ids, 2], int(costs[eval_ids, 1].sum()), b_scaled)
            act_h = np.where(sel_h, 2, 1)
        else:
            c_marg = np.array([r["scores"][0] - r["scores"][1] for r in [rows[i] for i in eval_ids]])
            sel_h0, _ = fill_budget(c_marg, costs[eval_ids, 1], 0, b_scaled)
            act_h = sel_h0.astype(np.int64)
        _, _, entry["untrained_heuristic_route"] = eval_actions(
            act_h, sel_l[eval_ids], sel_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
        )

        # (b) M4: Learned 3-Stage Marginal-ROI Priority Queue (filling up to budget, no abstention)
        act_m4, _ = allocate_three_stage(
            u0_all[eval_ids], u1_all[eval_ids], costs[eval_ids], b_scaled, -1e9, -1e9
        )
        r_m4, _, entry["M4_learned_3stage_fill"] = eval_actions(
            act_m4, sel_l[eval_ids], sel_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
        )

        # (c) M5: Learned 3-Stage Marginal-ROI Priority Queue + Net-Gain Abstention (u > tau_abstain)
        act_m5, _ = allocate_three_stage(
            u0_all[eval_ids], u1_all[eval_ids], costs[eval_ids], b_scaled, hparams["tau_accept"], hparams["tau_abstain"]
        )
        r_m5, _, entry["M5_learned_3stage_abstain"] = eval_actions(
            act_m5, sel_l[eval_ids], sel_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
        )
        r_h = np.where(act_h == 0, orig_ranks[eval_ids],
                       np.where(act_h == 1, r_l_all[eval_ids], r_d_all[eval_ids]))
        entry["paired_M5_vs_heuristic"] = paired_bootstrap(r_m5 == 1, r_h == 1)
        entry["paired_M4_vs_heuristic"] = paired_bootstrap(r_m4 == 1, r_h == 1)
        pareto[str(b)] = entry

    # Full-budget M4 & M5 operating points for main ablation table & CRC
    act_m4_ev, _ = allocate_three_stage(
        u0_all[eval_ids], u1_all[eval_ids], costs[eval_ids], budget_eval, -1e9, -1e9
    )
    m4_ranks_ev, m4_logits_ev, m4_summary = eval_actions(
        act_m4_ev, sel_l[eval_ids], sel_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
    )

    act_m5_ev, _ = allocate_three_stage(
        u0_all[eval_ids], u1_all[eval_ids], costs[eval_ids], budget_eval, hparams["tau_accept"], hparams["tau_abstain"]
    )
    m5_ranks_ev, m5_logits_ev, m5_summary = eval_actions(
        act_m5_ev, sel_l[eval_ids], sel_d[eval_ids], gt_all[eval_ids], orig_ranks[eval_ids], costs[eval_ids]
    )

    # Calib actions/logits for CRC
    budget_cal = round(BUDGET * len(cal_ids) / 1000)
    act_m5_cal, _ = allocate_three_stage(
        u0_all[cal_ids], u1_all[cal_ids], costs[cal_ids], budget_cal, hparams["tau_accept"], hparams["tau_abstain"]
    )
    m5_ranks_cal, m5_logits_cal, _ = eval_actions(
        act_m5_cal, sel_l[cal_ids], sel_d[cal_ids], gt_all[cal_ids], orig_ranks[cal_ids], costs[cal_ids]
    )
    crc_results = evaluate_crc_methods(
        act_m5_cal, m5_logits_cal, m5_ranks_cal, orig_ranks[cal_ids],
        act_m5_ev, m5_logits_ev, m5_ranks_ev, orig_ranks[eval_ids],
        costs[eval_ids], gt_cal=gt_all[cal_ids]
    )

    # Strip internal _ranks arrays and compute paired bootstrap tests
    np_crc_05_ranks = crc_results["curves"]["alpha_0.05"]["neyman_pearson_llr"].pop("_ranks")
    old_crc_05_ranks = crc_results["curves"]["alpha_0.05"]["old_top1_top2_gap"].pop("_ranks")
    for k_a, methods_dict in crc_results["curves"].items():
        for m_dict in methods_dict.values():
            m_dict.pop("_ranks", None)

    ablation = {
        "coarse_accept_only": {**metrics(coarse_ev), "calls": 0, "HFR": 0.0},
        "M1_D0_original_cascade": d0_summary,
        "M2_oof_enriched_mlp": m2_summary,
        "M2b_oof_cross_cand_set_attn": m2b_summary,
        "M3_multimodal_frozen_jev_ptr": m3_heur_summary,
        "M3_lora_cf_hyps_ablation": lora_summary,
        "M4_multimodal_plus_3stage_fill": m4_summary,
        "M5_multimodal_plus_3stage_abstain": m5_summary,
        "M6_crc_alpha0.05_old_gap": crc_results["curves"]["alpha_0.05"]["old_top1_top2_gap"],
        "M6_crc_alpha0.05_neyman_pearson": crc_results["curves"]["alpha_0.05"]["neyman_pearson_llr"],
    }

    paired = {
        "M3_frozen_vs_M1_D0": paired_bootstrap(m3_ranks_ev == 1, d0_ranks_ev == 1),
        "M5_full_vs_M1_D0": paired_bootstrap(m5_ranks_ev == 1, d0_ranks_ev == 1),
        "M5_abstain_vs_M3_heur": paired_bootstrap(m5_ranks_ev == 1, m3_ranks_ev == 1),
        "CRC_NP_vs_old_gap_alpha0.05": paired_bootstrap(np_crc_05_ranks == 1, old_crc_05_ranks == 1),
    }
    if lora_ranks_ev is not None:
        paired["M3_lora_vs_M3_frozen"] = paired_bootstrap(lora_ranks_ev == 1, m3_ranks_ev == 1)

    result = {
        "benchmark": name,
        "selected_ranker": sel_ranker_name,
        "router_hparams": hparams,
        "router_fit_info": {"stage0": info_r0, "stage1": info_r1},
        "ablation": ablation,
        "pareto_by_budget": pareto,
        "crc": crc_results,
        "paired_bootstrap": paired,
        "elapsed_seconds": round(time.time() - t0, 2),
        "_m5_ranks": m5_ranks_ev,
        "_m6_np_ranks": np_crc_05_ranks,
    }
    print(f"[{name}] DONE in {result['elapsed_seconds']}s | "
          f"M1_D0={d0_summary['R@1']:.2f}% ({d0_summary['calls']} calls) -> "
          f"M5_full={m5_summary['R@1']:.2f}% ({m5_summary['calls']} calls, HFR={m5_summary['HFR']:.2f}%) | "
          f"M6_NP_CRC(0.05)={ablation['M6_crc_alpha0.05_neyman_pearson']['R@1']:.2f}% "
          f"(HFR={ablation['M6_crc_alpha0.05_neyman_pearson']['HFR']:.2f}%)", flush=True)
    return result, hparams


def write_markdown_summary(path: Path, report: dict) -> None:
    lines = ["# fanganD v2 完整消融与多预算帕累托实验报告\n"]
    for bench_key in ("gallery8_holdout", "msrvtt_jsfusion_test"):
        if bench_key not in report:
            continue
        b = report[bench_key]
        lines.append(f"## {b['benchmark']}\n")
        lines.append("### 1. 模块级逐步消融表（主预算上限 27,824 次 VLM 调用）\n")
        lines.append("| 方案 | R@1 | R@5 | R@10 | VLM 调用 | Accept/Light/Deep | 有益纠正 | 有害翻转 (HFR) |")
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
        for k, v in b["ablation"].items():
            if v is None:
                continue
            rc = v.get("route_counts", {})
            rc_str = f"{rc.get('accept', '-')}/{rc.get('light', '-')}/{rc.get('deep', '-')}" if rc else "—"
            fixes = v.get("fixes", "—")
            harms = v.get("harms", "—")
            hfr = f"{harms} ({v.get('HFR', 0.0):.2f}%)" if harms != "—" else "0 (0.00%)"
            lines.append(
                f"| `{k}` | **{v['R@1']:.2f}** | {v['R@5']:.2f} | {v['R@10']:.2f} | "
                f"{v['calls']} | {rc_str} | {fixes} | {hfr} |"
            )

        lines.append("\n### 2. 训练路由 vs 免训练启发式路由：全预算帕累托曲线（同一 M3 多模态排序器）\n")
        lines.append("| 预算上限 | 免训练启发式 R@1 (调用) | M4 训练三阶段填充 R@1 (调用) | M5 训练三阶段+净收益截断 R@1 (调用) | Δ(M5 - 免训练) [95% CI] |")
        lines.append("|---:|---:|---:|---:|---:|")
        for bud, row in b["pareto_by_budget"].items():
            h = row["untrained_heuristic_route"]
            m4 = row["M4_learned_3stage_fill"]
            m5 = row["M5_learned_3stage_abstain"]
            pb = row["paired_M5_vs_heuristic"]
            lines.append(
                f"| {bud} | {h['R@1']:.2f} ({h['calls']}) | {m4['R@1']:.2f} ({m4['calls']}) | "
                f"**{m5['R@1']:.2f}** ({m5['calls']}) | {pb['delta']:+.2f} [{pb['ci95'][0]:+.2f}, {pb['ci95'][1]:+.2f}] |"
            )

        lines.append("\n### 3. Conformal Risk Control (CRC) 统计对比：旧 `top1-top2 gap` vs `Neyman-Pearson log(p_top/p_0)`\n")
        lines.append("| 风险水平 α | 旧 Gap-CRC R@1 (HFR) | Neyman-Pearson CRC R@1 (HFR) |")
        lines.append("|---:|---:|---:|")
        for ak, cv in b["crc"]["curves"].items():
            og = cv["old_top1_top2_gap"]
            np_c = cv["neyman_pearson_llr"]
            lines.append(
                f"| `{ak}` | {og['R@1']:.2f}% ({og['HFR']:.2f}%, {og['harms']} harms) | "
                f"**{np_c['R@1']:.2f}%** ({np_c['HFR']:.2f}%, {np_c['harms']} harms) |"
            )
        lines.append("\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("fanganC/runs/aligned-full-20261122"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-lora", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Fast 2-second sanity check on tiny subset")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    device = torch.device(args.device)

    _, stage_cfg = snapshot_config(args.source)
    train_rows = read_jsonl(args.source / "snapshot/router_data.jsonl")
    test_rows = read_jsonl(args.source / "snapshot/test.jsonl")
    groups = read_json(args.source / "alignment/galleries.json")
    vid2gal = {vid: i for i, g in enumerate(groups) for vid in g}
    gal_train = np.array([vid2gal[r["gt"]] for r in train_rows], dtype=np.int64)

    all_rows = train_rows + test_rows
    costs_train = legacy().Replay.from_rows(train_rows, stage_cfg).calls
    pred_test = {x["qid"]: x for x in read_jsonl(args.source / "candidate/test_predictions.jsonl")}
    costs_test = np.array([pred_test[x["qid"]]["cached_call_costs"] for x in test_rows], dtype=np.int64)
    all_costs = np.concatenate([costs_train, costs_test], axis=0)

    archive = args.source / "features/clip.npz"
    if digest(archive) != read_json(args.source / "features/clip_manifest.json")["sha256"]:
        raise ValueError("CLIP archive checksum mismatch")
    with np.load(archive, allow_pickle=False) as z:
        q_clip = torch.as_tensor(z["query"], dtype=torch.float32, device=device)
        v_clip = torch.as_tensor(z["video"], dtype=torch.float32, device=device)
        f_clip = torch.as_tensor(z["frames"], dtype=torch.float32, device=device)
        f_mask = torch.as_tensor(z["frame_mask"], dtype=torch.bool, device=device)
        vmap = {v: i for i, v in enumerate(z["video_ids"].tolist())}

    h_jev_all = torch.as_tensor(
        np.array(np.load(args.source / "features/text.npy", mmap_mode="r")),
        dtype=torch.float32, device=device,
    )
    c_idx_all = torch.as_tensor([[vmap[c] for c in r["cands"][:K]] for r in all_rows], dtype=torch.long, device=device)

    # Precompute pairwise candidate video cosine similarity (N, 16, 16) and peak frame cosine similarity (N, 16)
    with torch.no_grad():
        qn = F.normalize(q_clip, dim=-1)
        vn = F.normalize(v_clip, dim=-1)
        fn = F.normalize(f_clip, dim=-1)
        vv_chunks, qf_chunks = [], []
        for st in range(0, len(all_rows), 256):
            cid = c_idx_all[st:st + 256]
            cv = vn[cid]
            cf = fn[cid]
            cfm = f_mask[cid]
            vv_chunks.append(torch.einsum("bkd,bjd->bkj", cv, cv).cpu().numpy())
            fsim = torch.einsum("bd,bktd->bkt", qn[st:st + 256], cf).masked_fill(~cfm, -1e9)
            qf_chunks.append(fsim.max(dim=-1).values.cpu().numpy())
        vv_sim_all = np.concatenate(vv_chunks, axis=0)
        qf_max_all = np.concatenate(qf_chunks, axis=0)

    if args.smoke:
        # Tiny 120-row smoke check across two folds
        sub = np.concatenate([np.flatnonzero(gal_train == g)[:20] for g in range(6)])
        f_sub = np.repeat(np.arange(6), 20)
        res, _ = run_benchmark(
            "smoke", [train_rows[i] for i in sub], f_sub,
            np.arange(0, 40), np.arange(40, 60), np.arange(60, 80),
            np.arange(60, 80), np.arange(80, 100), np.arange(100, 120),
            costs_train[sub], vv_sim_all[sub], qf_max_all[sub],
            h_jev_all[sub], v_clip, f_clip, f_mask, c_idx_all[sub],
            stage_cfg, device, args.out, run_lora=False,
        )
        res.pop("_m5_ranks", None)
        res.pop("_m6_np_ranks", None)
        atomic_json(args.out / "smoke_results.json", res)
        print("Smoke test passed!", flush=True)
        return

    report = {}

    # Benchmark 1: Strictly Disjoint 9-Gallery Holdout (Gallery 8, n=1000)
    res_g8, frozen_hparams = run_benchmark(
        name="Gallery-8 Disjoint Holdout (n=1000)",
        rows=train_rows,
        fold_ids=gal_train,
        ranker_tr=np.flatnonzero(gal_train < 4),
        router_fit=np.flatnonzero(np.isin(gal_train, [4, 5])),
        ranker_dev=np.flatnonzero(gal_train == 6),
        router_dev=np.flatnonzero(gal_train == 6),
        cal_ids=np.flatnonzero(gal_train == 7),
        eval_ids=np.flatnonzero(gal_train == 8),
        costs=costs_train,
        vv_sim=vv_sim_all[:9000],
        qf_max=qf_max_all[:9000],
        h_jev=h_jev_all[:9000],
        v_clip=v_clip,
        f_clip=f_clip,
        f_mask=f_mask,
        c_idx=c_idx_all[:9000],
        stage_cfg=stage_cfg,
        device=device,
        out_dir=args.out,
        frozen_router_hparams=None,
        run_lora=not args.skip_lora,
    )
    res_g8.pop("_m5_ranks", None)
    res_g8.pop("_m6_np_ranks", None)
    report["gallery8_holdout"] = res_g8
    atomic_json(args.out / "results.json", report)

    # Benchmark 2: Standard MSR-VTT 1K-A JSFusion Test Set (test.jsonl, n=1000)
    # Hyperparameters strictly frozen from Gallery 6 above; zero tuning on test.jsonl!
    all_folds = np.concatenate([gal_train, np.full(len(test_rows), 9, dtype=np.int64)])
    margin_act = np.array([pred_test[x["qid"]]["margin_action"] for x in test_rows])
    margin_ranks = np.where(
        margin_act == "deep",
        np.array([int(x["ranks"]["deep"]) for x in test_rows]),
        np.array([int(x["ranks"]["accept"]) for x in test_rows]),
    )
    orig_test = np.array([int(x["gt_rank"]) for x in test_rows])
    margin_harms = int(((orig_test == 1) & (margin_ranks != 1)).sum())
    margin_fixes = int(((orig_test != 1) & (margin_ranks == 1)).sum())

    res_test, _ = run_benchmark(
        name="MSR-VTT 1K-A JSFusion Test (n=1000)",
        rows=all_rows,
        fold_ids=all_folds,
        ranker_tr=np.flatnonzero(all_folds < 6),
        router_fit=np.flatnonzero(np.isin(all_folds, [6, 7])),
        ranker_dev=np.flatnonzero(all_folds == 6),
        router_dev=np.flatnonzero(all_folds == 6),
        cal_ids=np.flatnonzero(all_folds == 8),
        eval_ids=np.flatnonzero(all_folds == 9),
        costs=all_costs,
        vv_sim=vv_sim_all,
        qf_max=qf_max_all,
        h_jev=h_jev_all,
        v_clip=v_clip,
        f_clip=f_clip,
        f_mask=f_mask,
        c_idx=c_idx_all,
        stage_cfg=stage_cfg,
        device=device,
        out_dir=args.out,
        frozen_router_hparams=frozen_hparams,
        run_lora=not args.skip_lora,
    )
    res_test["ablation"] = {
        "coarse_accept_only": res_test["ablation"]["coarse_accept_only"],
        "M0_margin_baseline": {
            **metrics(margin_ranks),
            "calls": int(costs_test[margin_act == "deep", 2].sum()),
            "route_counts": {
                "accept": int((margin_act == "accept").sum()),
                "light": 0,
                "deep": int((margin_act == "deep").sum()),
            },
            "fixes": margin_fixes,
            "harms": margin_harms,
            "HFR": round(margin_harms / max(int((orig_test == 1).sum()), 1) * 100.0, 2),
        },
        **{k: v for k, v in res_test["ablation"].items() if k != "coarse_accept_only"},
    }
    # Add direct paired bootstrap vs Margin Baseline (50.6%)
    m5_t = res_test.pop("_m5_ranks")
    m6_t = res_test.pop("_m6_np_ranks")
    res_test["paired_bootstrap"]["M5_full_vs_M0_margin"] = paired_bootstrap(m5_t == 1, margin_ranks == 1)
    res_test["paired_bootstrap"]["M6_NP_CRC_vs_M0_margin"] = paired_bootstrap(m6_t == 1, margin_ranks == 1)
    report["msrvtt_jsfusion_test"] = res_test
    atomic_json(args.out / "results.json", report)
    write_markdown_summary(args.out / "SUMMARY.md", report)
    print(f"\nAll benchmarks completed! Summary written to {args.out / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
