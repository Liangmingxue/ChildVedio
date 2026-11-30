"""Exact expected R@1 after permuting the action counts published by Stage 18."""
from pathlib import Path
import json

here = Path(__file__).resolve().parent
ab = here.parent / "outputs/activitynet_1k_qwen3vl8b/backbone_ablation_4917"
source = json.loads((ab / "final_backbone_ablation_4917.json").read_text())["qwen3vl_emb_8b"]
replay = json.loads((here / "routing_8b.json").read_text())
verification = source["verification_ablation"]
base = verification["V0_coarse"]["R@1"]
deep = verification["V4_grpo_3b_plus_jev_clause"]["calibrated_log_odds"]["new"]["R@1"]
light_row = next(v for v in replay.values() if v["actions"] == [0,4917,0])
hits = [base,light_row["jev"]["new"]["R@1"],deep]
report = {}
for budget, row in source["routing_ablation"]["lora_jev_calibrated"]["pareto"].items():
    counts = [row["action_counts"][name] for name in ("accept","light","deep")]
    assert sum(counts)==4917 and 5*counts[1]+32*counts[2]==row["calls"]
    expectation = sum(n*r1 for n,r1 in zip(counts,hits))/sum(counts)
    report[budget] = dict(published_jev=row["new"]["R@1"], matched_random_expected=expectation,
                          delta_pp=row["new"]["R@1"]-expectation, actions=counts, calls=row["calls"])
(here / "historical_budget.json").write_text(json.dumps(report,indent=2))
