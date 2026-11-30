"""Stage 15: Collect offline 3-path VLM verification scores on the 3,000 ActivityNet
training/dev/calib gallery queries and build exact router action supervision.

Paths evaluated on each query:
- accept : first-stage CLIP4Clip ranking (0 VLM calls)
- light  : calibrated Yes/No log-odds verification on top-k_light (5 VLM calls)
- deep   : clause-targeted counterfactual forced-choice verification on top-16
           (n_perm=1 on train for speed, n_perm=2 on dev/calib matching test)
"""
import argparse
import asyncio
import gc
import os
import sys
from collections import Counter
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

from cvr.anet_jev import rank_of_gt, score_deep_candidates, score_light_candidates
from cvr.counterfactual import build_clause_cf_messages, parse_hypotheses, rule_fallback, splice_clause_hypotheses
from cvr.factory import make_nli, make_verifier
from cvr.utils import add_common_args, gather_progress, load_config, read_jsonl, set_seed, work_path, write_json, write_jsonl
from temp.run_activitynet_pilot import _start_vlm_server, _wait_vlm_ready


@torch.inference_mode()
def generate_clause_targeted_hyps_offline(rows, model_path: str, nli_cfg, m: int, device: str, batch_size: int = 24):
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device).eval()

    target_clauses = []
    raw_edits = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start: start + batch_size]
        prompts = []
        for r in batch:
            clauses = r.get("clauses") or [r["text"]]
            ci = min(int(r.get("label_clause_idx", 0)), len(clauses) - 1)
            prompts.append(
                tok.apply_chat_template(
                    build_clause_cf_messages(clauses, ci, r.get("label_fragile", "action"), m),
                    tokenize=False, add_generation_prompt=True,
                )
            )
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(
            **enc, do_sample=False, max_new_tokens=112, use_cache=True, pad_token_id=tok.pad_token_id
        )
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            clauses = r.get("clauses") or [r["text"]]
            ci = min(int(r.get("label_clause_idx", 0)), len(clauses) - 1)
            tc = clauses[ci]
            target_clauses.append(tc)
            raw_edits.append(parse_hypotheses(t, m, tc))
        if (start + batch_size) % 240 == 0 or start + batch_size >= len(rows):
            print(f"[offline-cf] {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    nli = make_nli(nli_cfg)
    valid_edits = nli.filter_many(target_clauses, raw_edits)
    del nli
    gc.collect()
    torch.cuda.empty_cache()

    out_hyps = []
    for r, edits in zip(rows, valid_edits):
        clauses = r.get("clauses") or [r["text"]]
        ci = min(int(r.get("label_clause_idx", 0)), len(clauses) - 1)
        spliced = splice_clause_hypotheses(clauses, ci, edits[:m])
        if not spliced:
            fb = rule_fallback(clauses[ci])
            spliced = splice_clause_hypotheses(clauses, ci, fb) if fb else []
        out_hyps.append(spliced)
    return out_hyps


async def collect_three_path_vlm(cfg, rows: list[dict], hyps_list: list[list[str]], k_deep: int, progress_path: str):
    done = read_jsonl(progress_path) if os.path.exists(progress_path) else []
    if len(done) == len(rows) and [r["qid"] for r in done] == [r["qid"] for r in rows]:
        print(f"[vlm-3path] Loaded complete cached 3-path data ({len(done)} rows)", flush=True)
        return done
    if done and [r["qid"] for r in done] != [r["qid"] for r in rows[: len(done)]]:
        done = []

    verifier = make_verifier(cfg)
    async with verifier.client:
        for start in range(len(done), len(rows), 250):
            stop = min(start + 250, len(rows))
            # Skip VLM scoring on train queries whose GT is outside top-16 (no reranker can put GT at rank 1)
            active_indices = [
                i for i in range(start, stop)
                if not (rows[i]["split"] == "train" and rows[i]["gt"] not in rows[i]["cands"][:k_deep])
            ]
            jobs = sorted(
                (v, i, j)
                for i in active_indices
                for j, v in enumerate(rows[i]["cands"][:k_deep])
            )

            yes_vals = await gather_progress(
                [verifier.yes_log_odds(rows[i]["text"], v) for v, i, j in jobs],
                f"3path yes/no {start + 1}-{stop}/{len(rows)}",
            )
            yes_by_pos = {(i, j): float(val) for (_, i, j), val in zip(jobs, yes_vals)}

            async def _fc_job(i: int, j: int, video: str) -> float:
                hyps = hyps_list[i]
                if not hyps:
                    lo = yes_by_pos[i, j]
                    return float(1.0 / (1.0 + np.exp(-np.clip(lo, -60.0, 60.0))))
                n_perm = 1 if rows[i]["split"] == "train" else cfg.vlm.n_perm
                return await verifier.forced_choice(rows[i]["text"], hyps, video, n_perm=n_perm, seed=cfg.seed)

            fc_vals = await gather_progress(
                [_fc_job(i, j, v) for v, i, j in jobs],
                f"3path fc {start + 1}-{stop}/{len(rows)}",
            )
            fc_by_pos = {(i, j): float(val) for (_, i, j), val in zip(jobs, fc_vals)}

            for i in range(start, stop):
                r = dict(rows[i])
                n = len(r["cands"][:k_deep])
                if i in set(active_indices):
                    lo = [yes_by_pos[i, j] for j in range(n)]
                    yes_p = (1.0 / (1.0 + np.exp(-np.clip(lo, -60.0, 60.0)))).tolist()
                    fc_p = [fc_by_pos[i, j] for j in range(n)]
                else:
                    lo = [0.0] * n
                    yes_p = [0.5] * n
                    fc_p = [0.5] * n

                r["hyps"] = hyps_list[i]
                r["yes_log_odds"] = lo
                r["light_scores"] = yes_p
                r["deep_scores"] = fc_p

                rank_acc = int(r["gt_rank"])
                rank_lgt = rank_of_gt(r["gt"], score_light_candidates(r, cfg.rerank.k_light, cfg.rerank.beta), rank_acc)
                rank_dep = rank_of_gt(r["gt"], score_deep_candidates(r, fc_p, k_deep), rank_acc)

                if rank_acc == 1:
                    label_act = "accept"
                elif rank_lgt == 1:
                    label_act = "light"
                elif rank_dep == 1:
                    label_act = "deep"
                else:
                    best_r = min(rank_acc, rank_lgt, rank_dep)
                    if rank_acc == best_r:
                        label_act = "accept"
                    elif rank_lgt == best_r:
                        label_act = "light"
                    else:
                        label_act = "deep"

                r["ranks"] = {"accept": rank_acc, "light": rank_lgt, "deep": rank_dep}
                r["label_action"] = label_act
                done.append(r)

            write_jsonl(progress_path + ".part", done)
            os.replace(progress_path + ".part", progress_path)
    return done


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--cf_model", default="data/models/qwen2.5-3b-instruct")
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
    base_rows = read_jsonl(work_path(cfg, "router_data", "train_galleries_base.jsonl"))
    out_dir = work_path(cfg, "router_data", "")
    os.makedirs(out_dir, exist_ok=True)

    vlm_proc, vlm_log = None, None
    if args.autostart_vlm:
        vlm_log_path = os.path.join(out_dir, "vlm_collect.log")
        vlm_proc, vlm_log = _start_vlm_server(cfg.vlm.model, args.vlm_port, vlm_log_path, args.vlm_gpu)

    try:
        hyp_cache = os.path.join(out_dir, "offline_clause_hyps.jsonl")
        if os.path.exists(hyp_cache):
            hyps_list = [r["hyps"] for r in read_jsonl(hyp_cache)]
        else:
            hyps_list = generate_clause_targeted_hyps_offline(
                base_rows, args.cf_model, cfg, cfg.cf.m, args.gpu_local, batch_size=24
            )
            write_jsonl(
                hyp_cache + ".part",
                [{"qid": r["qid"], "hyps": h} for r, h in zip(base_rows, hyps_list)],
            )
            os.replace(hyp_cache + ".part", hyp_cache)
        print(
            f"[offline-cf] Valid clause-spliced CF coverage: "
            f"{sum(bool(h) for h in hyps_list)}/{len(hyps_list)}",
            flush=True,
        )

        if vlm_proc is not None:
            _wait_vlm_ready(vlm_proc, args.vlm_port)

        progress_path = os.path.join(out_dir, "router_data_3000.jsonl")
        done_rows = asyncio.run(collect_three_path_vlm(cfg, base_rows, hyps_list, cfg.rerank.k_deep, progress_path))
    finally:
        if vlm_proc is not None:
            vlm_proc.terminate()
            try:
                vlm_proc.wait(timeout=15)
            except Exception:
                vlm_proc.kill()
        if vlm_log is not None:
            vlm_log.close()

    by_split = {}
    for sp in ("train", "dev", "calib"):
        sub = [r for r in done_rows if r["split"] == sp]
        by_split[sp] = {
            "n": len(sub),
            "action_counts": dict(Counter(r["label_action"] for r in sub)),
            "accept_r1": float(100.0 * np.mean([r["ranks"]["accept"] == 1 for r in sub])),
            "light_r1": float(100.0 * np.mean([r["ranks"]["light"] == 1 for r in sub])),
            "deep_r1": float(100.0 * np.mean([r["ranks"]["deep"] == 1 for r in sub])),
            "oracle_r1": float(100.0 * np.mean([min(r["ranks"].values()) == 1 for r in sub])),
        }
    write_json(os.path.join(out_dir, "router_data_3000_summary.json"), by_split)
    print("3-path summary:", by_split, flush=True)


if __name__ == "__main__":
    main()
