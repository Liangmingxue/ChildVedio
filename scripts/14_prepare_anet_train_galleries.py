"""Stage 14: Build 3 disjoint 1,000-video training galleries on ActivityNet Captions,
extract 16 uniform frames, run CLIP4Clip coarse retrieval + per-clause visual alignment
features, and label fragile clauses + fragile constraint types.

Gallery layout (zero overlap with val_1 test):
- gallery_0 (n=1000): split = "train"
- gallery_1 (n=1000): split = "train"
- gallery_2 (n=1000): first 500 split = "dev", next 500 split = "calib"

Also enriches test retrieval rows with the exact same zero-cost CLIP4Clip per-clause
alignment statistics so train/dev/calib/test share identical input representations.
"""
import argparse
import gc
import os
import random
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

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
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from cvr.counterfactual import build_fragile_messages, parse_fragile
from cvr.data import extract_frames
from cvr.retriever import rank_topk
from cvr.utils import add_common_args, load_config, read_json, read_jsonl, set_seed, work_path, write_json, write_jsonl
from temp.activitynet_clip4clip import SimpleTokenizer, encode_gallery_frames, encode_strings, load_clip4clip

CLAUSE_BINS = ["clause_1", "clause_2", "clause_3", "clause_4plus"]


def _extract_job(row, frames_dir: str, n_frames: int, max_side: int):
    out = os.path.join(frames_dir, row["video_id"])
    if os.path.isdir(out) and len([f for f in os.listdir(out) if f.endswith(".jpg")]) >= n_frames:
        return row["video_id"], n_frames
    return row["video_id"], extract_frames(row["path"], out, n_frames, max_side)


def run_gallery_clip4clip(model, tokenizer, queries: list[dict], gallery_ids: list[str],
                          frames_dir: str, topk: int, device: str,
                          cached_vid_emb=None, cached_frame_emb=None) -> list[dict]:
    if cached_vid_emb is not None and cached_frame_emb is not None:
        vid_emb, frame_emb = cached_vid_emb, cached_frame_emb
    else:
        vid_emb, frame_emb = encode_gallery_frames(model, gallery_ids, frames_dir, device, batch_size=32, workers=8)

    para_emb = encode_strings(model, tokenizer, [q["text"] for q in queries], device)
    flat_clauses = []
    for q in queries:
        flat_clauses.extend(q.get("clauses") or [q["text"]])
    clause_raw = encode_strings(model, tokenizer, flat_clauses, device)

    clause_mean = np.zeros_like(para_emb)
    sim_clause_frame = np.zeros((len(queries), len(gallery_ids)), dtype=np.float32)
    per_query_clause_embs = []
    ptr = 0
    for qi, q in enumerate(queries):
        n_c = len(q.get("clauses") or [q["text"]])
        ce = clause_raw[ptr: ptr + n_c]
        ptr += n_c
        per_query_clause_embs.append(ce)
        cm = ce.mean(axis=0)
        cm /= np.linalg.norm(cm) + 1e-12
        clause_mean[qi] = cm
        sim_clause_frame[qi] = np.einsum("cd,gfd->cgf", ce, frame_emb).max(axis=-1).mean(axis=0)

    para_clause = 0.5 * para_emb + 0.5 * clause_mean
    para_clause /= np.linalg.norm(para_clause, axis=-1, keepdims=True) + 1e-12
    sim = 0.5 * (para_clause @ vid_emb.T) + 0.5 * sim_clause_frame

    rows = rank_topk(sim, queries, gallery_ids, topk)
    gid_to_idx = {g: i for i, g in enumerate(gallery_ids)}
    q_meta = {q["qid"]: q for q in queries}

    for qi, row in enumerate(rows):
        q = q_meta[row["qid"]]
        clauses = q.get("clauses") or [q["text"]]
        ce = per_query_clause_embs[qi]
        cand_indices = [gid_to_idx[cid] for cid in row["cands"][:topk]]
        # Shape: (n_clauses, topk) max frame similarity per clause & candidate
        cand_frames = frame_emb[cand_indices]  # (K, F, D)
        c_cand_sim = np.einsum("cd,kfd->ckf", ce, cand_frames).max(axis=-1)  # (C, K)
        c_top1 = c_cand_sim[:, 0].tolist()
        c_runner_max = c_cand_sim[:, 1:5].max(axis=1).tolist() if c_cand_sim.shape[1] > 1 else c_top1
        c_gap = [round(float(a - b), 5) for a, b in zip(c_top1, c_runner_max)]

        row["clauses"] = clauses
        row["timestamps"] = q.get("timestamps", [])
        row["duration"] = q.get("duration", 0.0)
        row["clause_top1_sim"] = [round(float(x), 5) for x in c_top1]
        row["clause_top1_gap"] = c_gap
        row["clause_cand_sim_top5"] = [[round(float(v), 5) for v in c_cand_sim[ci, :5]] for ci in range(len(clauses))]
    return rows


@torch.inference_mode()
def label_fragile_clauses_nli(rows: list[dict], captions: dict, nli_model_path: str, device: str):
    """Identify which clause C_k of Q is least entailed / most contradicted by the top hard-negative's GT caption."""
    tok = AutoTokenizer.from_pretrained(nli_model_path)
    model = AutoModelForSequenceClassification.from_pretrained(nli_model_path).to(device).eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    contra_idx = next(i for i, l in id2label.items() if "contra" in l)
    entail_idx = next(i for i, l in id2label.items() if "entail" in l)

    premises, hyps, mapping = [], [], []
    for ri, r in enumerate(rows):
        negs = [v for v in r["cands"] if v != r["gt"]]
        neg_vid = negs[0]
        neg_cap = captions[neg_vid][0]
        r["hard_neg_vid"] = neg_vid
        for ci, clause in enumerate(r["clauses"]):
            premises.append(neg_cap)
            hyps.append(clause)
            mapping.append((ri, ci))

    mismatch_scores = [{} for _ in rows]
    for start in range(0, len(premises), 128):
        enc = tok(
            premises[start: start + 128],
            hyps[start: start + 128],
            padding=True, truncation=True, max_length=512, return_tensors="pt",
        ).to(device)
        probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
        for offset, p in enumerate(probs):
            ri, ci = mapping[start + offset]
            # Higher mismatch = stronger contradiction + lower entailment in the hard-negative video
            mismatch_scores[ri][ci] = float(p[contra_idx] - p[entail_idx])

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    for ri, r in enumerate(rows):
        n_c = len(r["clauses"])
        scores = [mismatch_scores[ri].get(ci, 0.0) for ci in range(n_c)]
        best_ci = int(np.argmax(scores))
        bin_idx = min(best_ci, 3)
        r["label_clause_idx"] = best_ci
        r["label_clause"] = CLAUSE_BINS[bin_idx]
        r["clause_mismatch_scores"] = [round(s, 4) for s in scores]


@torch.inference_mode()
def label_fragile_types_llm(rows: list[dict], captions: dict, llm_path: str, device: str, batch_size: int = 32):
    tok = AutoTokenizer.from_pretrained(llm_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(llm_path, torch_dtype=torch.bfloat16).to(device).eval()

    for start in tqdm(range(0, len(rows), batch_size), desc="Label fragile types (7B)"):
        batch = rows[start: start + batch_size]
        prompts = []
        for r in batch:
            ci = min(r["label_clause_idx"], len(r["clauses"]) - 1)
            target_clause = r["clauses"][ci]
            neg_cap = captions[r["hard_neg_vid"]][0]
            prompts.append(
                tok.apply_chat_template(
                    build_fragile_messages(target_clause, neg_cap),
                    tokenize=False, add_generation_prompt=True,
                )
            )
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(
            **enc, do_sample=False, max_new_tokens=6, use_cache=True, pad_token_id=tok.pad_token_id
        )
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, txt in zip(batch, texts):
            ft = parse_fragile(txt)
            r["label_fragile"] = ft if ft != "none" else "action"

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--n_galleries", type=int, default=3)
    ap.add_argument("--gallery_size", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = load_config(args.config, args.set)
    set_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    d = cfg.paths.data_dir
    all_train_q = read_jsonl(os.path.join(d, "queries_train.jsonl"))
    test_q = read_jsonl(os.path.join(d, "queries_test.jsonl"))
    all_videos = {v["video_id"]: v for v in read_jsonl(os.path.join(d, "videos.jsonl"))}
    captions = read_json(os.path.join(d, "captions.json"))

    test_vids = {q["video_id"] for q in test_q}
    total_needed = args.n_galleries * args.gallery_size
    sampled_q = rng.sample(all_train_q, total_needed)

    galleries = []
    for g in range(args.n_galleries):
        sub = sampled_q[g * args.gallery_size: (g + 1) * args.gallery_size]
        sub = sorted(sub, key=lambda x: x["video_id"])
        galleries.append(sub)

    sampled_vids = {q["video_id"] for g in galleries for q in g}
    if len(sampled_vids) != total_needed or (sampled_vids & test_vids):
        raise ValueError("Gallery video overlap or test leakage detected!")

    # 1. Extract 16 frames for the 3,000 sampled training videos
    video_rows = [all_videos[vid] for g in galleries for vid in [q["video_id"] for q in g]]
    fn = partial(_extract_job, frames_dir=cfg.paths.frames_dir, n_frames=cfg.frames.n_frames, max_side=cfg.frames.store_side)
    bad = []
    with Pool(args.workers) as pool:
        for vid, saved in tqdm(pool.imap_unordered(fn, video_rows, chunksize=8), total=len(video_rows), desc="Extract train frames"):
            if saved == 0:
                bad.append(vid)
    if bad:
        raise RuntimeError(f"Failed to extract frames for {len(bad)} videos: {bad[:5]}")
    print(f"[frames] All {len(video_rows)} training gallery videos extracted cleanly (0 failed).", flush=True)

    # 2. Run CLIP4Clip per disjoint 1,000-video gallery + enrich test retrieval rows with identical clause stats
    clip_model = load_clip4clip(args.device)
    clip_tok = SimpleTokenizer()

    all_gallery_rows = []
    for g_idx, g_queries in enumerate(galleries):
        g_vids = [q["video_id"] for q in g_queries]
        g_rows = run_gallery_clip4clip(
            clip_model, clip_tok, g_queries, g_vids, cfg.paths.frames_dir, cfg.retriever.topk, args.device
        )
        for i, r in enumerate(g_rows):
            r["gallery_id"] = g_idx
            if g_idx < args.n_galleries - 1:
                r["split"] = "train"
            else:
                r["split"] = "dev" if i < (args.gallery_size // 2) else "calib"
        ranks = np.asarray([r["gt_rank"] for r in g_rows])
        print(
            f"[gallery_{g_idx}] n={len(g_rows)} R@1={(ranks<=1).mean()*100:.2f}% "
            f"R@5={(ranks<=5).mean()*100:.2f}% R@16={(ranks<=16).mean()*100:.2f}%",
            flush=True,
        )
        all_gallery_rows.extend(g_rows)

    # Also enrich test.jsonl with the exact same zero-cost clause alignment features
    test_gallery_ids = [v["video_id"] for v in read_jsonl(os.path.join(d, "videos.jsonl")) if v["split"] == "test"]
    v_emb_test = np.load(work_path(cfg, "retrieval", "video_emb_test.npy"))
    f_emb_test = np.load(work_path(cfg, "retrieval", "frame_emb_test.npy"))
    enriched_test = run_gallery_clip4clip(
        clip_model, clip_tok, test_q, test_gallery_ids, cfg.paths.frames_dir, cfg.retriever.topk, args.device,
        cached_vid_emb=v_emb_test, cached_frame_emb=f_emb_test,
    )
    old_test = read_jsonl(work_path(cfg, "retrieval", "test.jsonl"))
    if [r["cands"] for r in enriched_test] != [r["cands"] for r in old_test]:
        raise RuntimeError("Enriched test candidates diverged from pilot test.jsonl!")
    write_jsonl(work_path(cfg, "retrieval", "test_enriched.jsonl"), enriched_test)

    del clip_model
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Label fragile clauses (DeBERTa NLI) and fragile types (Qwen2.5-7B-Instruct) on train/dev/calib
    label_fragile_clauses_nli(all_gallery_rows, captions, cfg.cf.nli_model, args.device)
    label_fragile_types_llm(all_gallery_rows, captions, cfg.llm.model, args.device, batch_size=32)

    out_path = work_path(cfg, "router_data", "train_galleries_base.jsonl")
    write_jsonl(out_path, all_gallery_rows)

    summary = {
        "total_rows": len(all_gallery_rows),
        "splits": dict(Counter(r["split"] for r in all_gallery_rows)),
        "label_clause_counts": dict(Counter(r["label_clause"] for r in all_gallery_rows)),
        "label_fragile_counts": dict(Counter(r["label_fragile"] for r in all_gallery_rows)),
    }
    write_json(work_path(cfg, "router_data", "train_galleries_summary.json"), summary)
    print("Saved base gallery supervision ->", out_path)
    print("Summary:", summary, flush=True)


if __name__ == "__main__":
    main()
