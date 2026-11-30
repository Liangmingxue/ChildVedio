"""Refit margin-preserving fusion on dev after removing one verification signal."""
from pathlib import Path

import numpy as np

from activitynet import HERE, ab, cfg, previous, r16, s, save, tag, weights, work

GRID_COARSE = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
GRID_SIGNAL = [0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.50, 0.70, 1.0]


def dev_rows():
    data = Path(cfg.paths.data_dir)
    source = s.read_jsonl(str(work / "router_data/router_data_3000.jsonl"))
    g2 = [r for r in source if r["split"] in ("dev", "calib")]
    vid2 = sorted({r["gt"] for r in g2})
    val = s.read_jsonl(str(data / "queries_val1_full.jsonl"))
    with np.load(ab / tag / (tag + "_embeddings.npz")) as emb:
        video, para, retr, clauses = [emb[k] for k in ("video", "para_default", "para_retr", "clauses")]
    cuts = np.cumsum([0] + [len(r.get("clauses") or [r["text"]]) for r in g2 + val])
    segments = [clauses[a:b] for a, b in zip(cuts, cuts[1:])]
    idx = [i for i, r in enumerate(g2) if r["split"] == "dev"]
    rows, _ = s.build_shortlist_rows([dict(g2[i], video_id=g2[i]["gt"]) for i in idx], para[idx], retr[idx],
                                     [segments[i] for i in idx], vid2, video[:len(vid2)], 16,
                                     previous["coarse_prompt_ablation"]["selected_on_dev"])
    assert len(rows) == 500
    return rows


def rank(row, score):
    order = np.argsort(-score, kind="stable")
    return s.rank_of_gt(row["gt"], [row["cands"][i] for i in order] + list(row["cands"][16:]), row["gt_rank"])


def main():
    cache = s.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
    cache.seed_from_existing_runs(cfg)
    hyps = s.read_json(str(ab / "clause_hyps_2b_8b.json"))

    dev = dev_rows()
    dev_yes = [np.clip([cache.yes[r["text"], v] for v in r["cands"][:16]], -8, 8) for r in dev]
    best = (-1.0, None, None)
    for wc in GRID_COARSE:
        for wy in GRID_SIGNAL:
            hit = np.mean([rank(r, wc * np.array(r["scores"][:16]) + wy * y) == 1 for r, y in zip(dev, dev_yes)])
            if hit > best[0]:
                best = (float(hit), wc, wy)
    print("dev coarse+yes refit", best, flush=True)

    val = s.read_json(str(HERE / "val_rows.json"))
    joint, direct = weights["preserve_margin_joint_weights"], weights["preserve_margin_direct_weights"]
    ranks = {k: [] for k in ("full", "without_yes_frozen", "without_yes_refit",
                             "without_grpo_frozen", "without_grpo_refit", "coarse")}
    for r in val:
        h = tuple(hyps[f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"]["v4"])
        yes = np.array([cache.yes[r["text"], v] for v in r["cands"]])
        if h:
            p = np.clip([cache.fc[r["text"], h, v] for v in r["cands"]], 1e-5, 1 - 1e-5)
            fc = np.clip(np.log(p / (1 - p)), -8, 8)
        else:
            fc = np.clip(yes, -8, 8)
        yes = np.clip(yes, -8, 8)
        coarse = np.array(r["scores"])
        variants = {
            "full": joint["w_coarse"] * coarse + joint["w_fc"] * fc + joint["w_yes"] * yes,
            "without_yes_frozen": joint["w_coarse"] * coarse + joint["w_fc"] * fc,
            "without_yes_refit": direct["w_coarse"] * coarse + direct["w_fc"] * fc,
            "without_grpo_frozen": joint["w_coarse"] * coarse + joint["w_yes"] * yes,
            "without_grpo_refit": best[1] * coarse + best[2] * yes,
            "coarse": coarse,
        }
        for k, v in variants.items():
            ranks[k].append(rank(r, v))
    base = [r["gt_rank"] for r in val]
    full_hit = np.array(ranks["full"]) == 1
    report = {"weights": {"joint_stage18": joint, "direct_stage18_refit_without_yes": direct,
                          "refit_without_grpo": {"w_coarse": best[1], "w_yes": best[2], "dev_r1": 100 * best[0]}},
              "empty_hypothesis_queries": sum(not hyps[f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"]["v4"]
                                              for r in val)}
    for k, v in ranks.items():
        report[k] = s.summarize_ranks(base, v)
        if k != "full":
            report[k]["full_minus_variant"] = r16.paired_bootstrap_r1(full_hit, np.array(v) == 1)
        print(k, report[k]["new"]["R@1"], flush=True)
    save("fusion_refit.json", report)


if __name__ == "__main__":
    main()
