"""ActivityNet Multi-Slot LoRA-JEV Router & Clause-Targeted GRPO Counterfactual Policy.

Method 1 (ClauseJevRouter):
  PyTrio-JEV restricted-slot causal LM router (Qwen3-4B + LoRA) predicting three slots
  in a single forward pass without free-text generation:
    1. action  : accept / light / deep
    2. clause  : clause_1 / clause_2 / clause_3 / clause_4plus  (masked to valid clause count)
    3. fragile : action / temporal / count / negation / attribute / interaction

Method 2 (ClauseCFGRPOTrainer):
  GRPO / DAPO policy optimization (Qwen2.5-3B-Instruct + LoRA) that rewrites ONLY the
  targeted fragile clause predicted by Method 1, splices it into the full paragraph,
  filters via clause-level DeBERTa-v3 NLI contradiction, and optimizes log-odds margin
  reward from the frozen Qwen3-VL-8B forced-choice verifier.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
from typing import Dict, List, Sequence

import numpy as np

from .counterfactual import (
    FRAGILE_TYPES,
    build_clause_cf_messages,
    parse_hypotheses,
    rule_fallback,
    splice_clause_hypotheses,
)
from .retriever import score_stats
from .router import ACTIONS, ACTION_DESC, LETTERS, LORA_TARGETS, action_classification, load_router
from .utils import log_softmax_np, softmax_np

CLAUSE_BINS = ["clause_1", "clause_2", "clause_3", "clause_4plus"]
ACTIVE_FRAGILE_TYPES = ["action", "temporal", "count", "negation", "attribute", "interaction"]

ANET_FIELDS = [
    ("action", "Which verification path achieves the best accuracy-cost trade-off for rank 1?", ACTIONS),
    ("clause", "Which event clause of the query is most vulnerable to near-miss video confusion?", CLAUSE_BINS),
    ("fragile", "Which semantic constraint in that clause is most likely confused?", ACTIVE_FRAGILE_TYPES),
]


def logit_array(p, eps: float = 1e-5) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def minmax_1d(xs: Sequence[float]) -> np.ndarray:
    arr = np.asarray(xs, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def score_light_candidates(row: dict, k_light: int = 5, beta: float = 0.7) -> List[str]:
    """Calibrated Light reranking over top-k_light using log-odds scaling."""
    cands = list(row["cands"])
    k = min(k_light, len(cands), len(row["yes_log_odds"]))
    if k <= 1:
        return cands
    v_mm = minmax_1d(row["yes_log_odds"][:k])
    c_mm = minmax_1d(row["scores"][:k])
    comb = beta * v_mm + (1.0 - beta) * c_mm
    order = np.argsort(-comb, kind="stable")
    return [cands[i] for i in order] + cands[k:]


def score_deep_candidates(
    row: dict,
    deep_probs: Sequence[float],
    k_deep: int = 16,
    beta: float = 0.85,
    gamma_yes: float = 0.35,
    use_light_evidence: bool = True,
) -> List[str]:
    """Calibrated Deep reranking in log-odds space (optionally incorporating Light Yes/No log-odds)."""
    cands = list(row["cands"])
    k = min(k_deep, len(cands), len(deep_probs))
    if k <= 1:
        return cands
    fc_lo = logit_array(deep_probs[:k])
    if use_light_evidence and "yes_log_odds" in row and len(row["yes_log_odds"]) >= k:
        yn_lo = np.clip(np.asarray(row["yes_log_odds"][:k], dtype=np.float64), -12.0, 12.0)
        v_signal = (1.0 - gamma_yes) * minmax_1d(fc_lo) + gamma_yes * minmax_1d(yn_lo)
    else:
        v_signal = minmax_1d(fc_lo)
    c_mm = minmax_1d(row["scores"][:k])
    comb = beta * v_signal + (1.0 - beta) * c_mm
    order = np.argsort(-comb, kind="stable")
    return [cands[i] for i in order] + cands[k:]


def rank_of_gt(gt: str, ranked_cands: Sequence[str], fallback_rank: int) -> int:
    try:
        return list(ranked_cands).index(gt) + 1
    except ValueError:
        return int(fallback_rank)


# ----------------------------------------------------------------------------- Method 1: 3-Slot JEV
def build_clause_state(row: dict, stat_temp: float = 0.05, stat_k: int = 10, n_show: int = 5) -> str:
    st = score_stats(row["scores"], temp=stat_temp, k=stat_k)
    clauses = row.get("clauses") or [row["text"]]
    c_sims = row.get("clause_top1_sim") or [0.0] * len(clauses)
    c_gaps = row.get("clause_top1_gap") or [0.0] * len(clauses)

    clause_lines = []
    for idx, c in enumerate(clauses[:6]):
        sim_v = c_sims[idx] if idx < len(c_sims) else 0.0
        gap_v = c_gaps[idx] if idx < len(c_gaps) else 0.0
        clause_lines.append(
            f'  [C{idx + 1}] (top1_align={sim_v:.3f}, margin_vs_runners={gap_v:+.3f}): "{c}"'
        )
    weakest_ci = int(np.argmin(c_gaps[: len(clauses)])) + 1 if c_gaps else 1

    return "\n".join([
        f"Paragraph words: {len(row['text'].split())} | Event clauses: {len(clauses)} | Weakest aligned clause: C{weakest_ci}",
        "Event clauses & first-stage frame alignment:",
        *clause_lines,
        f"Top-{n_show} retrieval scores: " + ", ".join(f"{s:.4f}" for s in st["topk"][:n_show]),
        f"Top-1 minus top-2 margin: {st['margin']:.4f}",
        f"Normalized entropy over top-{stat_k}: {st['entropy']:.4f}",
        f"Top-1 softmax probability (temp={stat_temp}): {st['p_top1']:.4f}",
    ])


class ClauseJevFormatter:
    def __init__(self, tokenizer, marker: str = "decision", max_len: int = 1024):
        self.tok = tokenizer
        self.max_len = max_len
        self.marker_id = tokenizer.encode(marker, add_special_tokens=False)[0]
        self.letter_ids = [tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS]
        self.cand_ids = [self.letter_ids[: len(opts)] for _, _, opts in ANET_FIELDS]

    def prompt_text(self, state: str) -> str:
        paths = "\n".join(f"- {a}: {ACTION_DESC[a]}" for a in ACTIONS)
        qs = []
        for name, q, opts in ANET_FIELDS:
            optline = " ".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
            qs.append(f"[{name}] {q} Options: {optline}")
        return (
            "<|im_start|>user\n### Retrieval & Clause State\n" + state
            + "\n\n### Verification Paths\n" + paths
            + "\n\n### Questions\n" + "\n".join(qs)
            + "\nAnswer each question with one option letter in the JSON below.<|im_end|>\n<|im_start|>assistant\n"
        )

    def encode(self, state: str):
        ids = self.tok.encode(self.prompt_text(state), add_special_tokens=False)
        tail_budget = 64
        if len(ids) > self.max_len - tail_budget:
            ids = ids[: self.max_len - tail_budget]
        positions = []
        for fi, (name, _, _) in enumerate(ANET_FIELDS):
            pre = ('{"' if fi == 0 else '", "') + name + '": "'
            ids += self.tok.encode(pre, add_special_tokens=False)
            positions.append(len(ids) - 1)
            ids.append(self.marker_id)
        ids += self.tok.encode('"}', add_special_tokens=False)
        return ids, positions


def _collate_three(encoded: Sequence[tuple], pad_id: int, device):
    import torch

    max_l = max(len(ids) for ids, _ in encoded)
    input_ids = torch.full((len(encoded), max_l), pad_id, dtype=torch.long)
    att = torch.zeros((len(encoded), max_l), dtype=torch.long)
    pos = torch.zeros((len(encoded), len(ANET_FIELDS)), dtype=torch.long)
    for i, (ids, p) in enumerate(encoded):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        att[i, : len(ids)] = 1
        pos[i] = torch.tensor(p, dtype=torch.long)
    return input_ids.to(device), att.to(device), pos.to(device)


def clause_field_logits(model, fmt: ClauseJevFormatter, encoded: Sequence[tuple], device):
    import torch

    input_ids, att, pos = _collate_three(encoded, fmt.tok.pad_token_id, device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=input_ids, attention_mask=att).last_hidden_state
    row_idx = torch.arange(hidden.size(0), device=hidden.device)[:, None]
    states = hidden[row_idx, pos]
    return [base.lm_head(states[:, slot]).float()[:, cands] for slot, cands in enumerate(fmt.cand_ids)]


def valid_clause_mask_np(rows: Sequence[dict]) -> np.ndarray:
    """Boolean mask (N, 4) ensuring JEV only places probability on existing clauses."""
    mask = np.zeros((len(rows), len(CLAUSE_BINS)), dtype=bool)
    for i, r in enumerate(rows):
        n_c = max(1, len(r.get("clauses") or [r["text"]]))
        max_bin = min(n_c, len(CLAUSE_BINS))
        mask[i, :max_bin] = True
    return mask


def mask_clause_logits_np(clause_logits: np.ndarray, rows: Sequence[dict]) -> np.ndarray:
    masked = np.array(clause_logits, dtype=np.float64, copy=True)
    valid = valid_clause_mask_np(rows)
    masked[~valid] = -1e9
    return masked


def extract_anet_labels(rows: Sequence[dict]):
    ya = np.asarray([ACTIONS.index(r["label_action"]) for r in rows], dtype=np.int64)
    yc = np.asarray(
        [CLAUSE_BINS.index(r["label_clause"]) if r.get("label_clause") in CLAUSE_BINS else 0 for r in rows],
        dtype=np.int64,
    )
    yf = np.asarray(
        [
            ACTIVE_FRAGILE_TYPES.index(r["label_fragile"])
            if r.get("label_fragile") in ACTIVE_FRAGILE_TYPES
            else 0
            for r in rows
        ],
        dtype=np.int64,
    )
    return ya, yc, yf


def predict_clause_jev(
    model,
    fmt: ClauseJevFormatter,
    rows: Sequence[dict],
    device,
    batch_size: int = 16,
    stat_temp: float = 0.05,
    stat_k: int = 10,
) -> Dict[str, np.ndarray]:
    import torch

    model.eval()
    outs = {name: [] for name, _, _ in ANET_FIELDS}
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            batch = rows[i: i + batch_size]
            enc = [fmt.encode(build_clause_state(r, stat_temp, stat_k)) for r in batch]
            for (name, _, _), lg in zip(ANET_FIELDS, clause_field_logits(model, fmt, enc, device)):
                outs[name].append(lg.cpu().numpy())
    res = {k: np.concatenate(v, axis=0) if v else np.zeros((0, 1)) for k, v in outs.items()}
    res["clause"] = mask_clause_logits_np(res["clause"], rows)
    return res


def resolve_predicted_clause_idx(row: dict, clause_bin_idx: int) -> int:
    clauses = row.get("clauses") or [row["text"]]
    if len(clauses) <= 1:
        return 0
    if clause_bin_idx < 3:
        return min(int(clause_bin_idx), len(clauses) - 1)
    if len(clauses) == 4:
        return 3
    # If >=5 clauses and bin is clause_4plus, pick the one among clauses[3:] with smallest alignment gap
    gaps = row.get("clause_top1_gap") or [0.0] * len(clauses)
    tail_gaps = gaps[3: len(clauses)]
    return 3 + int(np.argmin(tail_gaps)) if tail_gaps else min(3, len(clauses) - 1)


def train_clause_jev(
    cfg,
    train_rows: List[dict],
    dev_rows: List[dict],
    out_dir: str,
    stat_temp: float = 0.05,
    clause_weight: float = 0.6,
) -> tuple[str, dict]:
    import torch
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    rc = cfg.router
    device = torch.device(rc.device)
    tok, model = load_router(
        rc.base_model, device=rc.device, train=True, lora_r=rc.lora_r, lora_alpha=rc.lora_alpha
    )
    fmt = ClauseJevFormatter(tok, max_len=rc.max_len)
    st_k = cfg.retriever.stat_k

    # Evaluate zero-shot (untrained base model) on dev BEFORE any gradient step!
    with model.disable_adapter():
        zs_dev_pred = predict_clause_jev(model, fmt, dev_rows, device, rc.eval_batch_size, stat_temp, st_k)
    da, dc, df = extract_anet_labels(dev_rows)
    zs_metrics = {
        "action": action_classification(zs_dev_pred["action"], da),
        "clause_acc": float((zs_dev_pred["clause"].argmax(1) == dc).mean()),
        "fragile_acc": float((zs_dev_pred["fragile"].argmax(1) == df).mean()),
    }
    print(
        f"[jev-zeroshot] dev action_acc={zs_metrics['action']['accuracy']:.4f} "
        f"macro_f1={zs_metrics['action']['macro_f1']:.4f} "
        f"clause_acc={zs_metrics['clause_acc']:.4f} fragile_acc={zs_metrics['fragile_acc']:.4f}",
        flush=True,
    )

    enc = [fmt.encode(build_clause_state(r, stat_temp, st_k)) for r in train_rows]
    ya, yc, yf = extract_anet_labels(train_rows)
    c_valid_mask = torch.tensor(valid_clause_mask_np(train_rows), dtype=torch.bool, device=device)

    counts = np.bincount(ya, minlength=len(ACTIONS)).astype(np.float64)
    w = np.sqrt(counts.sum() / (len(ACTIONS) * np.maximum(counts, 1.0)))
    w_action = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    print("[jev-train] action counts:", dict(zip(ACTIONS, counts.astype(int).tolist())), flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rc.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(enc) / (rc.batch_size * rc.grad_accum))
    total_steps = max(1, steps_per_epoch * rc.epochs)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total_steps)), total_steps)

    os.makedirs(out_dir, exist_ok=True)
    best_dir = os.path.join(out_dir, "best")
    log_path = os.path.join(out_dir, "train_log.jsonl")
    best_key = None
    best_dev_metrics = None
    step = 0
    order = list(range(len(enc)))

    for ep in range(rc.epochs):
        model.train()
        random.Random(cfg.seed + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        for bi, i in enumerate(range(0, len(order), rc.batch_size)):
            idx = order[i: i + rc.batch_size]
            la, lc, lf = clause_field_logits(model, fmt, [enc[j] for j in idx], device)
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            lc_masked = lc.masked_fill(~c_valid_mask[idx_t], -1e4)
            ta = torch.tensor(ya[idx], dtype=torch.long, device=device)
            tc = torch.tensor(yc[idx], dtype=torch.long, device=device)
            tf = torch.tensor(yf[idx], dtype=torch.long, device=device)
            loss = (
                F.cross_entropy(la, ta, weight=w_action)
                + clause_weight * F.cross_entropy(lc_masked, tc)
                + rc.fragile_weight * F.cross_entropy(lf, tf)
            )
            (loss / rc.grad_accum).backward()
            if (bi + 1) % rc.grad_accum == 0 or i + rc.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 15 == 0:
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"epoch": ep, "step": step, "loss": float(loss.item())}) + "\n")

        pred = predict_clause_jev(model, fmt, dev_rows, device, rc.eval_batch_size, stat_temp, st_k)
        act_m = action_classification(pred["action"], da)
        c_acc = float((pred["clause"].argmax(1) == dc).mean())
        f_acc = float((pred["fragile"].argmax(1) == df).mean())
        sel_key = (act_m["macro_f1"] + 0.5 * c_acc, -act_m["balanced_nll"], f_acc)
        ep_metrics = {
            "epoch": ep,
            "action": act_m,
            "clause_acc": c_acc,
            "fragile_acc": f_acc,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ep_metrics) + "\n")
        print(
            f"[jev-train] epoch {ep}: dev action_acc={act_m['accuracy']:.4f} "
            f"macro_f1={act_m['macro_f1']:.4f} clause_acc={c_acc:.4f} fragile_acc={f_acc:.4f}",
            flush=True,
        )
        if best_key is None or sel_key > best_key:
            best_key = sel_key
            best_dev_metrics = ep_metrics
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)

    return best_dir, {"zeroshot_dev": zs_metrics, "best_lora_dev": best_dev_metrics}


# ----------------------------------------------------------------------------- Method 2: Clause-Targeted GRPO
def build_clause_grpo_rows(router_rows: Sequence[dict], n_neg: int = 3, max_gt_rank: int = 16) -> List[dict]:
    """Select informative training queries where GT is in top-16 and counterfactual discrimination matters."""
    rows = []
    for r in router_rows:
        if r.get("split") != "train" or r["gt"] not in r["cands"][:max_gt_rank]:
            continue
        negs = [v for v in r["cands"][:max_gt_rank] if v != r["gt"]][:n_neg]
        if not negs:
            continue
        # Focus RL compute on queries that are not already trivial gap>0.08 coarse hits
        margin = r["scores"][0] - r["scores"][1] if len(r["scores"]) >= 2 else 0.0
        if r["gt_rank"] == 1 and margin > 0.06 and r.get("rank_light", 1) == 1:
            continue
        clauses = r.get("clauses") or [r["text"]]
        ci = min(int(r.get("pred_clause_idx", r.get("label_clause_idx", 0))), len(clauses) - 1)
        fragile = r.get("pred_fragile", r.get("label_fragile", "action"))
        rows.append({
            "qid": r["qid"],
            "text": r["text"],
            "clauses": clauses,
            "target_clause_idx": ci,
            "fragile": fragile if fragile in FRAGILE_TYPES else "action",
            "videos": [r["gt"]] + negs,
        })
    return rows


class ClauseCFGRPOTrainer:
    def __init__(self, cfg, verifier, nli, out_dir: str):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, get_constant_schedule_with_warmup

        self.torch = torch
        self.cfg = cfg
        self.g = cfg.grpo
        g = self.g
        self.verifier = verifier
        self.nli = nli
        self.out_dir = out_dir
        self.device = torch.device(g.device)

        self.tok = AutoTokenizer.from_pretrained(g.policy_model)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        base = AutoModelForCausalLM.from_pretrained(g.policy_model, torch_dtype=torch.bfloat16).to(self.device)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        base.config.use_cache = False
        self.model = get_peft_model(
            base,
            LoraConfig(
                r=g.lora_r, lora_alpha=g.lora_alpha, lora_dropout=0.0,
                target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
            ),
        )
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=float(g.lr), betas=(0.9, 0.99), weight_decay=0.0)
        self.sched = get_constant_schedule_with_warmup(self.opt, g.warmup_steps)

        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        eos = [e for e in eos + [self.tok.eos_token_id] if e is not None]
        self.eos_ids = torch.tensor(sorted(set(eos)), device=self.device)
        self.loop = asyncio.new_event_loop()
        os.makedirs(out_dir, exist_ok=True)

    def _prompt(self, row: dict) -> str:
        clauses = row.get("clauses") or [row["text"]]
        ci = min(int(row.get("target_clause_idx", 0)), len(clauses) - 1)
        fragile = row.get("fragile", "action")
        return self.tok.apply_chat_template(
            build_clause_cf_messages(clauses, ci, fragile, self.g.m),
            tokenize=False,
            add_generation_prompt=True,
        )

    def parse_and_filter_clause_edits(self, rows: Sequence[dict], raw_texts: Sequence[str], group_size: int) -> List[List[str]]:
        target_clauses = []
        raw_edits_list = []
        for idx, txt in enumerate(raw_texts):
            r = rows[idx // group_size]
            clauses = r.get("clauses") or [r["text"]]
            ci = min(int(r.get("target_clause_idx", 0)), len(clauses) - 1)
            tc = clauses[ci]
            target_clauses.append(tc)
            raw_edits_list.append(parse_hypotheses(txt, self.g.m, tc))

        valid_clause_edits = self.nli.filter_many(target_clauses, raw_edits_list)
        spliced = []
        for idx, edits in enumerate(valid_clause_edits):
            r = rows[idx // group_size]
            clauses = r.get("clauses") or [r["text"]]
            ci = min(int(r.get("target_clause_idx", 0)), len(clauses) - 1)
            spliced.append(splice_clause_hypotheses(clauses, ci, edits[: self.g.m]))
        return spliced

    def rollout(self, rows: Sequence[dict], max_new_tokens: int = 112):
        torch = self.torch
        g = self.g
        enc = self.tok(
            [self._prompt(r) for r in rows], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.device)
        self.model.eval()
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                do_sample=True,
                temperature=g.temperature,
                top_p=g.top_p,
                max_new_tokens=max_new_tokens,
                num_return_sequences=g.group_size,
                pad_token_id=self.tok.pad_token_id,
                use_cache=True,
            )
        self.model.train()
        p_len = enc["input_ids"].shape[1]
        prompt_ids = enc["input_ids"].repeat_interleave(g.group_size, 0)
        prompt_mask = enc["attention_mask"].repeat_interleave(g.group_size, 0)
        comp = out[:, p_len:]
        is_eos = torch.isin(comp, self.eos_ids)
        has_eos = is_eos.any(1)
        first = torch.where(
            has_eos, is_eos.int().argmax(1), torch.full_like(has_eos, comp.size(1) - 1, dtype=torch.long)
        )
        comp_mask = (torch.arange(comp.size(1), device=comp.device)[None, :] <= first[:, None]).long()
        texts = self.tok.batch_decode(
            comp * comp_mask + self.tok.pad_token_id * (1 - comp_mask), skip_special_tokens=True
        )
        return prompt_ids, prompt_mask, comp, comp_mask, texts

    def compute_rewards(self, rows: Sequence[dict], texts: Sequence[str], step: int):
        g = self.g
        G = g.group_size
        spliced_hyps = self.parse_and_filter_clause_edits(rows, texts, G)

        async def _score_rollout(i: int):
            if not spliced_hyps[i]:
                return None
            r = rows[i // G]
            ps = await asyncio.gather(
                *[self.verifier.forced_choice(r["text"], spliced_hyps[i], v, n_perm=1, seed=step) for v in r["videos"]]
            )
            lo = np.clip(logit_array(ps), -8.0, 8.0)
            margin_lo = float(lo[0] - np.max(lo[1:])) / 4.0
            hit = 0.5 if ps[0] > max(ps[1:]) else 0.0
            return margin_lo + hit

        async def _run_all():
            return await asyncio.gather(*[_score_rollout(i) for i in range(len(texts))])

        raw_scores = self.loop.run_until_complete(_run_all())
        rewards = []
        for sc, hyps in zip(raw_scores, spliced_hyps):
            if sc is None:
                rewards.append(-2.0)
            else:
                # Mild completeness bonus up to m=3 valid diverse counterfactuals
                rewards.append(sc + 0.08 * min(len(hyps), g.m))

        valid_vals = [s for s in raw_scores if s is not None]
        info = {
            "valid_rate": float(np.mean([len(h) > 0 for h in spliced_hyps])),
            "mean_valid_hyps": float(np.mean([len(h) for h in spliced_hyps])),
            "mean_disc_score": float(np.mean(valid_vals)) if valid_vals else 0.0,
        }
        return np.asarray(rewards, dtype=np.float64), info

    def _logps(self, prompt_ids, prompt_mask, comp, comp_mask):
        torch = self.torch
        ids = torch.cat([prompt_ids, comp], 1)
        att = torch.cat([prompt_mask, comp_mask], 1)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        logits = self.model(input_ids=ids, attention_mask=att, position_ids=pos).logits
        p_len = prompt_ids.size(1)
        logits = logits[:, p_len - 1: -1].float()
        return torch.log_softmax(logits, -1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)

    def step(self, rows: Sequence[dict], step: int, updates_per_rollout: int = 2, beta_kl: float = 0.01) -> dict:
        torch = self.torch
        g = self.g
        prompt_ids, prompt_mask, comp, comp_mask, texts = self.rollout(rows, max_new_tokens=112)
        rewards, info = self.compute_rewards(rows, texts, step)
        r_mat = rewards.reshape(len(rows), g.group_size)
        mean, std = r_mat.mean(1, keepdims=True), r_mat.std(1, keepdims=True)
        keep_group = std[:, 0] > 1e-5
        adv = ((r_mat - mean) / (std + 1e-4)).reshape(-1)
        sel = [i for i in range(len(texts)) if keep_group[i // g.group_size]]
        stats = {
            "step": step,
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),
            "kept_groups": int(keep_group.sum()),
            **info,
        }
        if not sel:
            stats["skipped"] = True
            return stats

        total_tokens = float(comp_mask[sel].sum().item())
        adv_t = torch.tensor(adv, dtype=torch.float32, device=self.device)
        old_logps = {}
        ref_logps = {}
        clipped_tokens = 0.0
        mb_size = max(4, int(g.micro_batch))

        for upd in range(updates_per_rollout):
            self.opt.zero_grad(set_to_none=True)
            loss_sum, kl_sum = 0.0, 0.0
            for j in range(0, len(sel), mb_size):
                mb = torch.tensor(sel[j: j + mb_size], device=self.device)
                mask = comp_mask[mb].float()
                logp = self._logps(prompt_ids[mb], prompt_mask[mb], comp[mb], comp_mask[mb])
                if upd == 0:
                    old_logps[j] = logp.detach()
                    if beta_kl > 0:
                        with torch.no_grad(), self.model.disable_adapter():
                            ref_logps[j] = self._logps(prompt_ids[mb], prompt_mask[mb], comp[mb], comp_mask[mb])
                old = old_logps[j]
                ratio = torch.exp(logp - old)
                clipped_tokens += float(
                    (((ratio < 1.0 - g.eps_low) | (ratio > 1.0 + g.eps_high)) * mask).sum().detach()
                )
                a = adv_t[mb][:, None]
                pg = -torch.min(ratio * a, ratio.clamp(1.0 - g.eps_low, 1.0 + g.eps_high) * a)
                if beta_kl > 0:
                    d = ref_logps[j] - logp
                    kl = torch.exp(d) - d - 1.0
                    pg = pg + beta_kl * kl
                    kl_sum += float((kl * mask).sum().item())
                loss = (pg * mask).sum() / total_tokens
                loss.backward()
                loss_sum += float(loss.item())
            torch.nn.utils.clip_grad_norm_(self.params, g.max_grad_norm)
            self.opt.step()
            self.sched.step()

        stats.update({
            "loss": loss_sum,
            "kl": kl_sum / max(total_tokens, 1.0),
            "clip_fraction": clipped_tokens / max(total_tokens * updates_per_rollout, 1.0),
        })
        return stats

    def generate_spliced_greedy(self, rows: Sequence[dict], batch_size: int = 16, disable_lora: bool = False) -> List[List[str]]:
        torch = self.torch
        from contextlib import nullcontext

        self.model.eval()
        all_hyps = []
        ctx = self.model.disable_adapter() if disable_lora else nullcontext()
        with torch.no_grad(), ctx:
            for start in range(0, len(rows), batch_size):
                batch = rows[start: start + batch_size]
                enc = self.tok(
                    [self._prompt(r) for r in batch], return_tensors="pt", padding=True, add_special_tokens=False
                ).to(self.device)
                out = self.model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=112,
                    use_cache=True,
                    pad_token_id=self.tok.pad_token_id,
                )
                texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                spliced = self.parse_and_filter_clause_edits(batch, texts, group_size=1)
                for r, sh in zip(batch, spliced):
                    if not sh:
                        clauses = r.get("clauses") or [r["text"]]
                        ci = min(int(r.get("target_clause_idx", 0)), len(clauses) - 1)
                        fb = rule_fallback(clauses[ci])
                        sh = splice_clause_hypotheses(clauses, ci, fb) if fb else []
                    all_hyps.append(sh)
        return all_hyps

    def save(self, name: str) -> str:
        path = os.path.join(self.out_dir, name)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        return path

    def log(self, stats: dict) -> None:
        with open(os.path.join(self.out_dir, "grpo_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")
