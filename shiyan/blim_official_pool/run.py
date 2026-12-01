"""Replay Stage 22 V5 on the BLiM ActivityNet zero-shot candidate matrix."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = HERE / "run"
OLD = ROOT / "outputs/internvideo2_1b_16f_benchmark/activitynet"
AUDIT = HERE.parent / "blim_audit"
sys.path.insert(0, str(HERE.parent))
from activitynet import stage
from blim_baseline import evaluate_blim, required_scores
from pm_fusion import combine, fit_on_dev, signals_for

s18 = stage("s18", "18")
s22 = stage("s22", "22")
s16 = stage("s16", "16")
s20 = stage("s20", "20")
s21 = stage("s21", "21")
from cvr.utils import read_json, write_json
from cvr.metrics import summarize_ranks

SHORTLISTS = "shortlists_iv2_anet_16f.json"
HYPS = "hyps_iv2_anet.json"


def prepare(source):
    annotations = read_json(str(AUDIT / "official_annotations.json"))
    ids = [Path(r["video"]).stem for r in annotations]
    matrix = torch.load(AUDIT / "official_scores.pth", weights_only=True, map_location="cpu")["t2v"].numpy()
    local = {r["gt"]: r for r in source["test"]}
    assert matrix.shape == (4917, 4917) and len(ids) == len(set(ids)) == len(local) == 4917
    assert set(ids) == set(local)
    official_index = {v: i for i, v in enumerate(ids)}
    manifest = read_json(str(OLD / "iv2_manifest.json"))
    video_index = {vid: i for i, vid in enumerate(manifest["video_ids"])}
    with np.load(OLD / "iv2_anet_16f_emb.npz") as archive:
        video, clauses = archive["video"], archive["clauses"]
    offset = len(clauses) - sum(len(r["clauses"]) for r in source["test"])
    assert offset >= 0
    rows = []
    for r in source["test"]:
        i = official_index[r["gt"]]
        score_row = torch.from_numpy(matrix[i])
        top = score_row.topk(16).indices.numpy()
        candidates = [ids[j] for j in top]
        positions = np.flatnonzero(top == i)
        gt_rank = int(positions[0])+1 if len(positions) else max(17, int(np.sum(matrix[i] > matrix[i, i]))+1)
        n = len(r["clauses"])
        assert manifest["clauses"][offset:offset+n] == r["clauses"]
        sim = clauses[offset:offset+n] @ video[[video_index[v] for v in candidates]].T
        offset += n
        updated = {k: v for k, v in r.items() if not k.startswith("pred_") and k not in ("target_clause_idx", "fragile")}
        updated.update(cands=candidates, scores=matrix[i, top].astype(float).tolist(),
                       gt_rank=gt_rank,
                       clause_top1_sim=np.round(sim[:, 0], 5).tolist(),
                       clause_top1_gap=np.round(sim[:, 0]-sim[:, 1:5].max(1), 5).tolist())
        rows.append(updated)
    hits1 = sum(r["gt_rank"] == 1 for r in rows)
    hits16 = sum(r["gt_rank"] <= 16 for r in rows)
    assert abs(hits16 - 4593) <= 16 and abs(hits1 - 2864) <= 16, (hits1, hits16)
    write_json(str(RUN / SHORTLISTS), {**source, "test": rows})
    print(f"Official torch.topk candidate validation: {hits1} R@1 hits, {hits16} R@16 hits.", flush=True)


def hypotheses(row, cache):
    return cache[f"{row['qid']}|c{row['target_clause_idx']}|{row['fragile']}"]["v4"]


def features(rows, hyps, cache):
    evidence, targets = [], []
    for row in rows:
        q, vids = row["text"], row["cands"]
        h = tuple(hypotheses(row, hyps))
        yes = np.array([cache.yes[q, v] for v in vids])
        fc = [cache.fc[q,h,v] for v in vids] if h else 1/(1+np.exp(-np.clip(yes,-60,60)))
        evidence.append(signals_for(row["scores"], yes, fc))
        targets.append(vids.index(row["gt"]) if row["gt"] in vids else -1)
    return np.asarray(evidence), np.asarray(targets)


def fit_on_original_dev(rows, hyps, cache):
    signals, target = features(rows, hyps, cache)
    return fit_on_dev(signals, target)


def evaluate(rows, hyps, cache, weights):
    signals, _ = features(rows, hyps, cache)
    return ranks_from_scores(rows, combine(signals, weights))


def ranks_from_scores(rows, scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.asarray([s18.rank_of_gt(r["gt"], [r["cands"][j] for j in ids], r["gt_rank"])
                       for r, ids in zip(rows, order, strict=True)])


def align_candidates(source, raw_rows, mode):
    """Map scores to the local cosine scale before they reach JEV or fusion."""
    dev_scores = np.asarray([r["scores"] for r in source["dev"]], dtype=np.float64)
    scores = np.asarray([r["scores"] for r in raw_rows], dtype=np.float64)
    dev_std = float(dev_scores.std(axis=1).mean())
    official_std = float(scores.std(axis=1).mean())
    reference_mean = float(dev_scores.mean())
    if not np.isfinite(scores).all() or dev_std <= 0 or official_std <= 0:
        raise ValueError("Cannot align non-finite or constant score matrices")
    if mode == "std":
        scale = dev_std / official_std
    else:
        row_std = scores.std(axis=1, keepdims=True)
        scale = np.divide(dev_std, row_std, out=np.zeros_like(row_std), where=row_std > 0)
    aligned = (scores - scores.mean(axis=1, keepdims=True)) * scale + reference_mean
    metadata = dict(method=mode, dev_mean=reference_mean, dev_mean_within_query_std=dev_std,
                    official_mean_within_query_std=official_std,
                    global_scale=float(scale) if mode == "std" else None,
                    official_scores_used_without_labels=True)
    return [dict(r, scores=sc.tolist()) for r, sc in zip(raw_rows, aligned, strict=True)], metadata


async def score(jobs, model, folder):
    yes, fc, qle, video_prior = jobs
    await asyncio.gather(*(s22._score_all_missing_on_gpu(
        gpu, 18064+gpu, "data/activitynet_captions/cvr/frames", True,
        folder / f"vlm_aligned_{gpu}.jsonl", folder / f"blim_shared_{gpu}.jsonl", model,
        yes[gpu::2], fc[gpu::2], qle[gpu::2], [], video_prior[gpu::2], [], s21)
        for gpu in range(2)))


def artifacts(folder, stem):
    return [folder / f"{stem}_{i}.jsonl" for i in range(2)]


def baseline_cache():
    existing = ROOT / "outputs/rerank_baselines_16f"
    return s21.RerankBaselineCache(
        [existing / f"anet_4917_16f_baselines_gpu{i}.jsonl" for i in range(2)]
        + [OLD / f"base_iv2_gpu{i}.jsonl" for i in range(2)]
        + artifacts(RUN, "blim_shared")
    )


def verification_jobs(rows, hyps, cache):
    yes, fc = set(), set()
    for row in rows:
        q = row["text"]
        h = tuple(hypotheses(row, hyps))
        for vid in row["cands"]:
            if (q, vid) not in cache.yes:
                yes.add((q, vid))
            if h and (q, h, vid) not in cache.fc:
                fc.add((q, h, vid))
    return [sorted(items, key=lambda key: (key[-1], key)) for items in (yes, fc)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true",
                        help="prepare aligned candidates and report BLiM cache coverage without GPU inference")
    parser.add_argument("--alignment", choices=("std", "zscore"), default="std")
    args = parser.parse_args()
    os.chdir(ROOT)
    RUN.mkdir(exist_ok=True)
    source = read_json(str(OLD / SHORTLISTS))
    if not (RUN / SHORTLISTS).exists():
        prepare(source)
    raw = read_json(str(RUN / SHORTLISTS))["test"]
    assert [r["qid"] for r in raw] == [r["qid"] for r in source["test"]]
    aligned, alignment = align_candidates(source, raw, args.alignment)
    folder = RUN / f"aligned_{args.alignment}"
    folder.mkdir(exist_ok=True)
    if not (folder / SHORTLISTS).exists():
        write_json(str(folder / SHORTLISTS), {**source, "test": aligned})
    actual = read_json(str(folder / SHORTLISTS))["test"]
    assert len(actual) == len(aligned) == 4917
    assert all((a["qid"], a["cands"], a["scores"]) == (b["qid"], b["cands"], b["scores"])
               for a, b in zip(actual, aligned, strict=True)), "Aligned candidate manifest differs"
    blim = baseline_cache()
    qle, video_prior, total_pairs = required_scores(source["dev"] + aligned, blim)
    print(f"Alignment {alignment}; missing BLiM QLE {len(qle)}/{total_pairs}, "
          f"video priors {len(video_prior)}", flush=True)
    if args.prepare_only:
        return

    old_hyps = read_json(str(OLD / HYPS))
    if not (folder / "router_complete").exists():
        hyps = {**old_hyps, **read_json(str(RUN / HYPS))} if (RUN / HYPS).exists() else old_hyps
        if (folder / HYPS).exists():
            hyps.update(read_json(str(folder / HYPS)))
        write_json(str(folder / HYPS), hyps)
        subprocess.run([sys.executable, "-Bu", s22.__file__, "--router_cf_worker", "--dataset_kind",
                        "activitynet", "--worker_out_dir", str(folder)], check=True, env=s22._gpu_env(0))
        (folder / "router_complete").touch()
    new_rows = read_json(str(folder / SHORTLISTS))["test"]
    new_hyps = read_json(str(folder / HYPS))

    ab = ROOT / "outputs/activitynet_1k_qwen3vl8b/backbone_ablation_4917"
    cache = s18.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
    cache.seed_from_existing_runs(s18.load_config("configs/activitynet.yaml"))
    iv2 = s20.GlobalVLMCache16F([OLD / f"vlm_iv2_gpu{i}.jsonl" for i in range(2)])
    cache.yes.update(iv2.yes)
    cache.fc.update(iv2.fc)
    weights = fit_on_original_dev(source["dev"], old_hyps, cache)
    old_ranks = evaluate(source["test"], old_hyps, cache, weights)
    reference = read_json(str(OLD.parent / "activitynet_internvideo2_1b_16f.json"))
    expected = reference["Ours_V5_Full_Witness"]["preserve_margin_fused"]["new"]["R@1"]
    assert np.isclose(100 * (old_ranks == 1).mean(), expected), "Original V5 replay mismatch"
    verify_paths = artifacts(RUN, "vlm") + artifacts(RUN, "vlm_aligned")

    def merge_verification():
        new = s20.GlobalVLMCache16F(verify_paths)
        cache.yes.update(new.yes)
        cache.fc.update(new.fc)

    merge_verification()
    yes, fc = verification_jobs(new_rows, new_hyps, cache)
    print(f"Original V5 replay {expected:.2f}%, weights {weights}; "
          f"missing Yes/No {len(yes)}, FC {len(fc)}", flush=True)
    if yes or fc or qle or video_prior:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(s22.VLM_MODEL_PATH, trust_remote_code=True)
        asyncio.run(score((yes, fc, qle, video_prior), tokenizer, RUN))
        merge_verification()
        blim = baseline_cache()
    ranks = evaluate(new_rows, new_hyps, cache, weights)
    base = [r["gt_rank"] for r in new_rows]
    baseline = evaluate_blim(source["dev"], new_rows, blim)
    per_query = [dict(qid=r["qid"], original_rank=int(a), official_rank=int(b))
                 for r, a, b in zip(new_rows, old_ranks, ranks, strict=True)]
    for method, result in baseline.items():
        baseline_ranks = ranks_from_scores(new_rows, result.pop("scores"))
        result["metrics"] = summarize_ranks(base, baseline_ranks)
        result["v5_minus_blim"] = s16.paired_bootstrap_r1(ranks == 1, baseline_ranks == 1)
        for row, rank in zip(per_query, baseline_ranks, strict=True):
            row[f"blim_{method}_rank"] = int(rank)
    wc, wf, wy = weights
    report = dict(score_alignment=alignment, frozen_weights=dict(w_coarse=wc, w_fc=wf, w_yes=wy),
                  original_r1=expected, official_top16_hits=sum(r <= 16 for r in base),
                  official_v5=summarize_ranks(base, ranks), blim_qwen3_adaptation=baseline,
                  paired=s16.paired_bootstrap_r1(ranks == 1, old_ranks == 1), queries=per_query)
    output = folder / "results.json"
    tmp = output.with_suffix(".part")
    write_json(str(tmp), report)
    tmp.replace(output)
    print(json.dumps({k: v for k, v in report.items() if k != "queries"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
