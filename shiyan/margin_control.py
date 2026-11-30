"""Allocate exactly the published JEV action mix by top-1/top-2 margin."""
import numpy as np

from activitynet import HERE, ab, cfg, previous, r16, s, save, weights

rows = s.read_json(str(HERE / "val_rows.json"))
hyps = s.read_json(str(ab / "clause_hyps_2b_8b.json"))
cache = s.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
cache.seed_from_existing_runs(cfg)
ranks = []
for r in rows:
    h = tuple(hyps[f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"]["v4"])
    yes = [cache.yes[r["text"],v] for v in r["cands"]]
    r["yes_log_odds"] = yes
    fc = [cache.fc[r["text"],h,v] for v in r["cands"]] if h else 1/(1+np.exp(-np.clip(yes,-60,60)))
    ranks.append([r16.compute_np_log_odds(r,a,fc,weights["direct_beta"])[0] for a in range(3)])
ranks = np.array(ranks)
order = np.argsort([r["scores"][0]-r["scores"][1] for r in rows],kind="stable")
report = {}
for budget, published in previous["routing_ablation"]["lora_jev_calibrated"]["pareto"].items():
    counts = [published["action_counts"][a] for a in ("accept","light","deep")]
    actions = np.empty(len(rows),dtype=int)
    actions[order] = np.repeat([2,1,0],counts[::-1])
    assert np.choose(actions,[0,5,32]).sum() == published["calls"]
    chosen = ranks[np.arange(len(rows)),actions]
    report[budget] = dict(calls=published["calls"],published_jev=published["new"]["R@1"],
                          margin=s.summarize_ranks(ranks[:,0],chosen),
                          random_expected_r1=float(np.average((ranks==1).mean(0),weights=counts)*100))
save("margin_control.json",report)
