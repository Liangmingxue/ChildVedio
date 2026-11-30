"""Compare inherited labels and Stage 18 backbone-specific calibration labels."""
from collections import Counter
from hashlib import sha256
import numpy as np

from activitynet import HERE, ab, adapters, cfg, previous, r16, s, save


def audit_labels(cal, val, preds, old_temp):
    scores = s.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
    scores.seed_from_existing_runs(cfg)
    hs = s.read_json(str(ab / "clause_hyps_2b_8b.json"))
    audit = []
    save("cost_calib_margins.json",[{"scores":r["scores"][:2]} for r in cal])
    for i,r in enumerate(cal):
        clause = s.resolve_predicted_clause_idx(r,int(preds[0]["clause"][i].argmax()))
        fragile = s.ACTIVE_FRAGILE_TYPES[preds[0]["fragile"][i].argmax()]
        h = tuple(hs[f"{r['qid']}|c{clause}|{fragile}"]["v4"])
        yes = [scores.yes[r["text"],v] for v in r["cands"]]
        r["yes_log_odds"] = yes
        fc = [scores.fc[r["text"],h,v] for v in r["cands"]] if h else 1/(1+np.exp(-np.clip(yes,-60,60)))
        ranks = [r["gt_rank"]] + [s.rank_of_gt(r["gt"],order,r["gt_rank"]) for order in
            (r16.score_light_candidates(r,5,0.7), s.score_deep_candidates(r,fc,16,beta=0.75,use_light_evidence=False))]
        new = ("accept","light","deep")[np.argmin(ranks)]
        audit.append(dict(qid=r["qid"], inherited=r["label_action"], recomputed=new,ranks=ranks))
        r["label_action"] = new
    temp,_ = s.fit_temperature(preds[0]["action"], s.extract_anet_labels(cal)[0])
    reports = {}
    for label,T in (("inherited",old_temp),("recomputed",temp)):
        probs = s.softmax_np(preds[1]["action"]/T)
        actions,spent = r16.allocate_three_stage_budget(probs,5*len(val))
        reports[label] = dict(temp=T,counts=np.bincount(actions,minlength=3).tolist(),calls=spent)
    old = previous["routing_ablation"]["lora_jev_calibrated"]["pareto"][str(5*len(val))]
    expected = [old["action_counts"][k] for k in ("accept","light","deep")]
    adapter = adapters/"lora_jev_router/best/adapter_model.safetensors"
    np.savez_compressed(HERE/"cost_logits.npz",qid=[r["qid"] for r in val],calib_qid=[r["qid"] for r in cal],
                        calib_logits=preds[0]["action"],val_logits=preds[1]["action"])
    result = dict(n_calib=len(cal), n_val=len(val), label_changes=sum(r["inherited"]!=r["recomputed"] for r in audit),
                  historical_counts=expected,reproduced_counts=reports["recomputed"]["counts"]==expected,
                  calibration=reports, adapter_sha256=sha256(adapter.read_bytes()).hexdigest(), rows=audit)
    save("cost_calibration.json",result)
    return result
