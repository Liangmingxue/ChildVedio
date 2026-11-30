"""Remove one signal at a time without re-fitting dev-frozen V5 weights."""
import numpy as np

from activitynet import HERE, ab, cfg, previous, r16, s, save, weights

rows = s.read_json(str(HERE / "val_rows.json"))
hyps = s.read_json(str(ab / "clause_hyps_2b_8b.json"))
cache = s.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
cache.seed_from_existing_runs(cfg)
w = weights["preserve_margin_joint_weights"]
base = [r["gt_rank"] for r in rows]
variants = {"full":[], "without_yes":[], "without_grpo":[], "coarse":[]}
for r in rows:
    q, vids = r["text"], r["cands"]
    h = tuple(hyps[f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"]["v4"])
    yes = np.array([cache.yes[q,v] for v in vids])
    if h:
        p = np.clip([cache.fc[q,h,v] for v in vids], 1e-5, 1-1e-5)
        logit = np.log(p/(1-p))
    else:
        logit = yes
    coarse = w["w_coarse"]*np.array(r["scores"])
    direct = w["w_fc"]*np.clip(logit,-8,8)
    light = w["w_yes"]*np.clip(yes,-8,8)
    for name, scores in (("full", coarse+direct+light), ("without_yes", coarse+direct),
                         ("without_grpo", coarse+light), ("coarse", coarse)):
        order = np.argsort(-scores, kind="stable")
        variants[name].append(s.rank_of_gt(r["gt"], [vids[i] for i in order], r["gt_rank"]))
report = {k:s.summarize_ranks(base,r) for k,r in variants.items()}
ref = previous["verification_ablation"]["V5_calibrated_light_plus_grpo_cf"]["preserve_margin_log_odds"]
print("Replay full",report["full"]["new"]["R@1"],ref["new"]["R@1"])
report["reference_r1"] = ref["new"]["R@1"]
for key in ("without_yes","without_grpo"):
    report[key]["full_minus_variant"] = r16.paired_bootstrap_r1(
        np.array(variants["full"])==1, np.array(variants[key])==1)
save("fusion_8b.json",report)
