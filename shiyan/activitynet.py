"""Replay Stage 18 on 8B and vary only action allocation or target clause."""
import asyncio
import gc
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def stage(name, prefix):
    path = next((ROOT / "scripts").glob(prefix + "_*.py"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s = stage("backbone", "18")
r16 = stage("training", "16")
cfg = s.load_config(str(ROOT / "configs/activitynet.yaml"), ["vlm.base_url=http://127.0.0.1:18026/v1"])
work = Path(cfg.paths.work_dir)
ab = work / "backbone_ablation_4917"
tag = "qwen3vl_emb_8b"
previous = s.read_json(str(ab / "final_backbone_ablation_4917.json"))[tag]
weights = previous["dev_frozen_fusion"]
adapters = work / "choice1_jev_grpo"


def save(name, value):
    path = HERE / name
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def prepare(audit=False):
    data = Path(cfg.paths.data_dir)
    source = s.read_jsonl(str(work / "router_data/router_data_3000.jsonl"))
    g2 = [r for r in source if r["split"] in ("dev", "calib")]
    vid2 = sorted({r["gt"] for r in g2})
    gallery = [v["video_id"] for v in s.read_jsonl(str(data / "videos_val1_full.jsonl"))]
    val = s.read_jsonl(str(data / "queries_val1_full.jsonl"))
    manifest = s.read_json(str(ab / tag / "embed_manifest.json"))
    assert manifest["video_ids"] == vid2 + gallery
    with np.load(ab / tag / (tag + "_embeddings.npz")) as emb:
        video, para, retr, clauses = [emb[k] for k in ("video", "para_default", "para_retr", "clauses")]
    cuts = np.cumsum([0] + [len(r.get("clauses") or [r["text"]]) for r in g2 + val])
    segments = [clauses[a:b] for a, b in zip(cuts, cuts[1:])]
    assert cuts[-1] == len(clauses)
    val_rows, _ = s.build_shortlist_rows(val, para[len(g2):], retr[len(g2):], segments[len(g2):],
        gallery, video[len(vid2):], 16, previous["coarse_prompt_ablation"]["selected_on_dev"])
    idx = [i for i, r in enumerate(g2) if r["split"] == "calib"]
    cal, _ = s.build_shortlist_rows([dict(g2[i], video_id=g2[i]["gt"]) for i in idx],
        para[idx], retr[idx], [segments[i] for i in idx], vid2, video[:len(vid2)], 16,
        previous["coarse_prompt_ablation"]["selected_on_dev"])
    for row, i in zip(cal, idx):
        for key in ("label_action", "label_clause", "label_fragile"):
            row[key] = g2[i][key]
    device = s.torch.device("cuda:0")
    tok, model = s.load_router(cfg.router.base_model, adapter=str(adapters / "lora_jev_router/best"),
                               device="cuda:0", train=False)
    fmt = s.ClauseJevFormatter(tok, max_len=cfg.router.max_len)
    preds = [s.predict_clause_jev(model, fmt, rows, device, 24, 0.05, cfg.retriever.stat_k)
             for rows in (cal, val_rows)]
    temp, _ = s.fit_temperature(preds[0]["action"], s.extract_anet_labels(cal)[0])
    if audit:
        from route_calibration import audit_labels
        return audit_labels(cal, val_rows, preds, temp)
    for row, cb, fb, probs in zip(val_rows, preds[1]["clause"].argmax(1), preds[1]["fragile"].argmax(1),
                                    s.softmax_np(preds[1]["action"] / temp)):
        row["target_clause_idx"] = s.resolve_predicted_clause_idx(row, int(cb))
        row["fragile"] = s.ACTIVE_FRAGILE_TYPES[int(fb)]
        row["route_probs"] = probs.tolist()
    save("val_rows.json", val_rows)
    return val_rows


def main():
    s.set_seed(cfg.seed)
    path = HERE / "val_rows.json"
    rows = json.loads(path.read_text()) if path.exists() else prepare()
    original = s.read_json(str(ab / "clause_hyps_2b_8b.json"))
    cache = s.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
    cache.seed_from_existing_runs(cfg)
    cache.path = HERE / "rule_verification.jsonl"
    if cache.path.exists():
        cache.fc.update(s.GlobalVLMCache(cache.path).fc)
    for row in rows:
        key = f"{row['qid']}|c{row['target_clause_idx']}|{row['fragile']}"
        row["jev_h"] = original[key]["v4"]
        row["yes_log_odds"] = [cache.yes[row["text"], v] for v in row["cands"]]
    def evidence(row, hyps):
        if hyps:
            return [cache.fc[row["text"], tuple(hyps), v] for v in row["cands"]]
        return (1 / (1 + np.exp(-np.clip(row["yes_log_odds"], -60, 60)))).tolist()

    base = np.array([r["gt_rank"] for r in rows])
    deep = [evidence(r, r["jev_h"]) for r in rows]
    ranks = np.array([[r16.compute_np_log_odds(r, a, fc, weights["direct_beta"])[0]
                       for a in range(3)] for r, fc in zip(rows, deep)])
    probs = np.array([r["route_probs"] for r in rows])
    rng = np.random.default_rng(42)
    budgets = {}
    for budget, old in previous["routing_ablation"]["lora_jev_calibrated"]["pareto"].items():
        act, spent = r16.allocate_three_stage_budget(probs, int(budget))
        selected = ranks[np.arange(len(rows)), act]
        report = s.summarize_ranks(base, selected)
        print("Replay", budget, spent, old["calls"], report["new"]["R@1"], old["new"]["R@1"], flush=True)
        assert spent <= int(budget)
        counts = np.bincount(act, minlength=3)
        random_hits = (ranks == 1) @ (counts / len(rows))
        perm = [100 * np.mean(ranks[np.arange(len(rows)), rng.permutation(act)] == 1) for _ in range(1000)]
        order = np.argsort([r["scores"][0] - r["scores"][1] for r in rows], kind="stable")
        margin = np.empty_like(act)
        margin[order] = np.sort(act)[::-1]
        margin_ranks = ranks[np.arange(len(rows)), margin]
        assert np.array_equal(counts, np.bincount(margin, minlength=3))
        budgets[budget] = dict(calls=spent, actions=counts.tolist(), jev=report,
            same_count_margin=s.summarize_ranks(base,margin_ranks),
            jev_minus_margin=r16.paired_bootstrap_r1(selected==1,margin_ranks==1),
            historical_jev=old,
            random_expected_r1=100*random_hits.mean(), random_permutation_interval=np.percentile(perm,[2.5,97.5]).tolist(),
            margin=previous["routing_ablation"]["margin_threshold"]["pareto"][budget])
    save("routing_8b.json", budgets)
    rules_path = HERE / "rule_hypotheses.json"
    if rules_path.exists():
        rules = json.loads(rules_path.read_text())
    else:
        rules, missing = {}, []
        for row in rows:
            idx = int(np.argmin(row["clause_top1_gap"]))
            key = f"{row['qid']}|c{idx}|{row['fragile']}"
            if key in original:
                rules[row["qid"]] = original[key]["v4"]
            else:
                missing.append(dict(row, target_clause_idx=idx))
        trainer = s.ClauseCFGRPOTrainer(cfg, None, s.make_nli(cfg), str(HERE / "tmp"))
        s.set_peft_model_state_dict(trainer.model, s.load_file(str(adapters / "clause_grpo_3b/best/adapter_model.safetensors")))
        rules.update(zip([r["qid"] for r in missing], trainer.generate_spliced_greedy(missing, batch_size=24)))
        save("rule_hypotheses.json", rules)
        del trainer
        gc.collect()
        s.torch.cuda.empty_cache()
    needed = {(r["text"], tuple(rules[r["qid"]]), v) for r in rows if rules[r["qid"]] for v in r["cands"]}
    second_path = HERE / "rule_verification_gpu0.jsonl"
    if second_path.exists():
        cache.fc.update(s.GlobalVLMCache(second_path).fc)
    missing_scores = sorted(needed.difference(cache.fc), key=lambda x: (x[2],x[0],x[1]))
    if missing_scores:
        # Contiguous video groups preserve server-side image-prefix cache locality.
        mid = len(missing_scores)//2
        async def score_half(gpu, port, keys, path):
            worker = s.GlobalVLMCache(path)
            local_cfg = s.load_config(
                str(ROOT/"configs/activitynet.yaml"), [f"vlm.base_url=http://127.0.0.1:{port}/v1"])
            proc, log = s._start_vlm_server(local_cfg.vlm.model,port,str(HERE/f"vlm_gpu{gpu}.log"),gpu)
            try:
                await asyncio.to_thread(s._wait_vlm_ready,proc,port)
                await worker.score_missing(local_cfg,set(),set(keys))
                cache.fc.update(worker.fc)
            finally:
                proc.terminate()
                await asyncio.to_thread(proc.wait)
                log.close()

        async def score_both():
            async with asyncio.TaskGroup() as group:
                group.create_task(score_half(1,18026,missing_scores[:mid],cache.path))
                group.create_task(score_half(0,18027,missing_scores[mid:],second_path))
        asyncio.run(score_both())
    def hits(scores):
        w = weights["preserve_margin_direct_weights"]
        result = []
        for row, fc in zip(rows, scores):
            logits = np.clip(np.log(np.clip(fc,1e-5,1-1e-5)/(1-np.clip(fc,1e-5,1-1e-5))),-8,8)
            best = np.argmax(w["w_coarse"]*np.array(row["scores"]) + w["w_fc"]*logits)
            result.append(row["cands"][best] == row["gt"])
        return np.asarray(result)
    jev = hits(deep)
    rule = hits([evidence(r, rules[r["qid"]]) for r in rows])
    assert len(rule) == len(jev) == 4917
    save("clause_8b.json", dict(n=len(rows), jev_r1=100*jev.mean(), rule_r1=100*rule.mean(),
        changed_clause=sum(int(np.argmin(r["clause_top1_gap"])) != r["target_clause_idx"] for r in rows),
        paired=r16.paired_bootstrap_r1(jev,rule)))


if __name__ == "__main__":
    main()
