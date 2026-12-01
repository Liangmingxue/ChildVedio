"""Check score compatibility while holding candidates and verification evidence fixed."""
import os

from run import (
    OLD, ROOT, RUN, HYPS, SHORTLISTS, evaluate, features, fit_on_original_dev,
    np, read_json, s16, s18, s20, summarize_ranks, write_json,
)


def local_cosine_scores(rows):
    """Evaluate the original Stage 22 coarse score on the official candidates."""
    manifest = read_json(str(OLD / "iv2_manifest.json"))
    lookup = {video_id: i for i, video_id in enumerate(manifest["video_ids"])}
    with np.load(OLD / "iv2_anet_16f_emb.npz") as archive:
        video, paragraphs, clauses = (archive[k] for k in ("video", "para", "clauses"))
    assert manifest["texts"][-len(rows):] == [r["text"] for r in rows]
    start = len(clauses) - sum(len(r["clauses"]) for r in rows)
    means = []
    for row in rows:
        end = start + len(row["clauses"])
        assert manifest["clauses"][start:end] == row["clauses"]
        mean = clauses[start:end].mean(axis=0)
        means.append(mean / (np.linalg.norm(mean) + 1e-12))
        start = end
    embedding = s18.F.normalize(s18.torch.tensor(
        .75 * paragraphs[-len(rows):] + .25 * np.stack(means)), dim=-1).numpy()
    return np.stack([np.round(q @ video[[lookup[v] for v in r["cands"]]].T, 6)
                     for q, r in zip(embedding, rows, strict=True)])


def main():
    os.chdir(ROOT)
    local = read_json(str(OLD / SHORTLISTS))
    official = read_json(str(RUN / SHORTLISTS))["test"]
    assert [r["qid"] for r in official] == [r["qid"] for r in local["test"]]
    old_hyps = read_json(str(OLD / HYPS))
    new_hyps = read_json(str(RUN / HYPS))
    ab = ROOT / "outputs/activitynet_1k_qwen3vl8b/backbone_ablation_4917"
    cache = s18.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
    cache.seed_from_existing_runs(s18.load_config("configs/activitynet.yaml"))
    iv2 = s20.GlobalVLMCache16F([OLD / f"vlm_iv2_gpu{i}.jsonl" for i in range(2)])
    cache.yes.update(iv2.yes)
    cache.fc.update(iv2.fc)
    weights = fit_on_original_dev(local["dev"], old_hyps, cache)
    old = evaluate(local["test"], old_hyps, cache, weights)
    extra = s20.GlobalVLMCache16F([RUN / f"vlm_{i}.jsonl" for i in range(2)])
    cache.yes.update(extra.yes)
    cache.fc.update(extra.fc)
    raw = evaluate(official, new_hyps, cache, weights)
    prior = read_json(str(RUN / "results.json"))
    assert np.array_equal(raw, [r["official_rank"] for r in prior["queries"]])
    assert np.array_equal(old, [r["original_rank"] for r in prior["queries"]])

    original_cosine = local_cosine_scores(local["test"])
    stored = np.array([r["scores"] for r in local["test"]])
    assert np.max(np.abs(original_cosine - stored)) <= 2e-6
    cosine = local_cosine_scores(official).tolist()
    rescored = [dict(r, scores=s) for r, s in zip(official, cosine, strict=True)]
    aligned = evaluate(rescored, new_hyps, cache, weights)
    base = [r["gt_rank"] for r in official]
    coarse = np.array([r["scores"] for r in official])
    # The checkpoint temperature supplies a fixed scale for this sensitivity
    # check. The official score provenance does not establish that it inverts
    # the published matrix's score transformation.
    temperature = float(np.load(OLD / "temp_scale.npy").item())
    reduced = [dict(r, scores=s.tolist()) for r, s in zip(official, coarse * temperature, strict=True)]
    reduced_ranks = evaluate(reduced, new_hyps, cache, weights)
    wc, wf, wy = weights
    # Clipped evidence is in [-8, 8], so even the best possible evidence
    # cannot overturn Top-1 if the weighted coarse gap exceeds this bound.
    locked = wc * (coarse[:, 0] - coarse[:, 1]) > 16 * (wf + wy)
    report = {
        "n": len(base),
        "weights": list(weights),
        "official_raw_replayed": summarize_ranks(base, raw),
        "official_candidates_local_cosine_cached_jev": summarize_ranks(base, aligned),
        "official_scores_scaled_by_local_checkpoint_temperature": {
            "scale": temperature,
            "metrics": summarize_ranks(base, reduced_ranks),
            "paired_vs_raw": s16.paired_bootstrap_r1(reduced_ranks == 1, raw == 1),
        },
        "local_cosine_vs_raw_same_pool": s16.paired_bootstrap_r1(aligned == 1, raw == 1),
        "local_cosine_vs_original_pool": s16.paired_bootstrap_r1(aligned == 1, old == 1),
        "official_top1_unflippable_by_any_clipped_evidence": int(locked.sum()),
        "official_top1_unflippable_and_wrong": int((locked & (np.asarray(base) != 1)).sum()),
        "local_coarse_gap_median": float(np.median(stored[:, 0] - stored[:, 1])),
        "official_coarse_gap_median": float(np.median(coarse[:, 0] - coarse[:, 1])),
    }
    write_json(str(RUN / "fusion_audit.json"), report)


if __name__ == "__main__":
    main()
