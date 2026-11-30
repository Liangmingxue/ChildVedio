"""Extract matched gate controls and generator ablations from the frozen reports."""
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
work = here.parent / "outputs/activitynet_1k_qwen3vl8b"
stage18 = json.loads((work / "backbone_ablation_4917/final_backbone_ablation_4917.json").read_text())
out = {}
for tag, result in stage18.items():
    methods = result["verification_ablation"]
    if tag.startswith("clip"):
        # Stage 17 did not store the paired interval for calibrated V4 vs V3.
        # Its calibrated Deep branch min-max normalizes log odds and coarse scores.
        folder = work / "val1_full_4917"
        rows = {r["qid"]:r for line in (folder / "retrieval_val1_full_enriched.jsonl").read_text().splitlines()
                if (r := json.loads(line))}
        success = []
        beta = result["dev_frozen_fusion"]["direct_beta"]
        def mm(x):
            return np.zeros_like(x) if np.ptp(x) < 1e-9 else (x-x.min())/np.ptp(x)
        for line in (folder / "vlm_scores_4917.jsonl").read_text().splitlines():
            scores = json.loads(line)
            row = rows[scores["qid"]]
            hit = []
            for key in ("v3_fc_scores", "v4_fc_scores"):
                p = np.clip(scores[key], 1e-5, 1-1e-5)
                idx = np.argmax(beta*mm(np.log(p/(1-p))) + (1-beta)*mm(np.array(row["scores"][:16])))
                hit.append(row["cands"][idx] == row["gt"])
            success.append(hit)
        success = np.array(success, dtype=int)
        assert len(success) == len(rows) == 4917
        for col, name in enumerate(("V3_zeroshot_3b_plus_jev_clause","V4_grpo_3b_plus_jev_clause")):
            assert np.isclose(success[:,col].mean()*100, methods[name]["calibrated_log_odds"]["new"]["R@1"])
        diff = success[:,1]-success[:,0]
        rng = np.random.default_rng(42)
        paired = {"delta_R@1":100*diff.mean(),"ci95":np.percentile(
            [100*rng.choice(diff,len(diff)).mean() for _ in range(5000)], [2.5,97.5]).tolist()}
    else:
        paired = methods["bootstrap_significance"]["V4_vs_V3_pm"]
    gate = result["routing_ablation"]["lora_jev_calibrated"]["crc"]
    controls = {"off":gate["unconstrained_decision"], **gate["np_crc_safety"]}
    assert len({g["calls"] for g in controls.values()}) == 1
    out[tag] = {"paired_V4_minus_V3":paired, "gate_same_routes":{
        key:dict(calls=g["calls"], r1=g["new"]["R@1"], **g["flips"]) for key,g in controls.items()}}
(here / "components.json").write_text(json.dumps(out,indent=2))
