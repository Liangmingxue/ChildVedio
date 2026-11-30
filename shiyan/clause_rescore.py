"""Re-score JEV and rule clause counterfactuals on one VLM server instance (GPU 1)."""
import asyncio
import json
from collections import ChainMap

import numpy as np

from activitynet import HERE, ROOT, ab, cfg, r16, s, save, weights

PORT = 18028


def key(r):
    return f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"


def logit(fc):
    p = np.clip(np.asarray(fc, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.clip(np.log(p / (1 - p)), -8, 8)


def main():
    rows = json.loads((HERE / "val_rows.json").read_text())
    hyps = s.read_json(str(ab / "clause_hyps_2b_8b.json"))
    rules = json.loads((HERE / "rule_hypotheses.json").read_text())
    old = s.GlobalVLMCache(ab / "global_vlm_cache.jsonl")
    old.seed_from_existing_runs(cfg)
    prev_rule = s.GlobalVLMCache(HERE / "rule_verification.jsonl")
    prev_rule.fc.update(s.GlobalVLMCache(HERE / "rule_verification_gpu0.jsonl").fc)
    # The GPU files contain only scores missing from the seeded historical cache.
    previous_rule_fc = ChainMap(prev_rule.fc, old.fc)
    jev_h = {r["qid"]: tuple(hyps[key(r)]["v4"]) for r in rows}
    rule_h = {q: tuple(h) for q, h in rules.items()}
    changed = [r for r in rows if int(np.argmin(r["clause_top1_gap"])) != r["target_clause_idx"]]
    need = set()
    for r in changed:
        for h in (jev_h[r["qid"]], rule_h[r["qid"]]):
            if h:
                need.update((r["text"], h, v) for v in r["cands"])
    print(f"changed={len(changed)} tuples={len(need)}", flush=True)

    new = s.GlobalVLMCache(HERE / "clause_rescore.jsonl")  # resumes from an existing file
    if need.difference(new.fc):
        local = s.load_config(str(ROOT / "configs/activitynet.yaml"), [f"vlm.base_url=http://127.0.0.1:{PORT}/v1"])
        proc, log = s._start_vlm_server(local.vlm.model, PORT, str(HERE / "vlm_rescore_gpu1.log"), 1)
        try:
            s._wait_vlm_ready(proc, PORT)
            asyncio.run(new.score_missing(local, set(), need))
        finally:
            proc.terminate()
            proc.wait()
            log.close()
    assert not need.difference(new.fc)

    w = weights["preserve_margin_direct_weights"]

    def evidence(r, h, fc_scores):
        if h:
            return [fc_scores[r["text"], h, v] for v in r["cands"]]
        return (1 / (1 + np.exp(-np.clip([old.yes[r["text"], v] for v in r["cands"]], -60, 60)))).tolist()

    def hit(r, fc):
        return r["cands"][int(np.argmax(w["w_coarse"] * np.array(r["scores"]) + w["w_fc"] * logit(fc)))] == r["gt"]

    changed_ids = {r["qid"] for r in changed}
    jev, rule = [], []
    for r in rows:
        src = new.fc if r["qid"] in changed_ids else old.fc  # unchanged queries share one key and one score
        jev.append(hit(r, evidence(r, jev_h[r["qid"]], src)))
        rule.append(hit(r, evidence(r, rule_h[r["qid"]], src)))
    jev, rule = np.array(jev), np.array(rule)

    def drift(h_of, a, b):
        d = [abs(x - y) for r in changed if h_of[r["qid"]]
             for x, y in zip(logit(evidence(r, h_of[r["qid"]], a)), logit(evidence(r, h_of[r["qid"]], b)))]
        return dict(mean_abs_logit=float(np.mean(d)), p95_abs_logit=float(np.percentile(d, 95)))

    sub = lambda h_of, c: 100 * np.mean([hit(r, evidence(r, h_of[r["qid"]], c)) for r in changed])
    result = dict(
        n=len(rows), changed_clause=len(changed), rescored_tuples=len(need),
        same_server=dict(jev_r1=100 * jev.mean(), rule_r1=100 * rule.mean(),
                         paired=r16.paired_bootstrap_r1(jev, rule)),
        changed_subset_r1=dict(jev_historical=sub(jev_h, old.fc), jev_rescored=sub(jev_h, new.fc),
                               rule_previous_run=sub(rule_h, previous_rule_fc), rule_rescored=sub(rule_h, new.fc)),
        drift=dict(jev_historical_vs_rescored=drift(jev_h, old.fc, new.fc),
                   rule_previous_vs_rescored=drift(rule_h, previous_rule_fc, new.fc)),
    )
    save("clause_8b_same_server.json", result)
    print(json.dumps({k: v for k, v in result.items()}, indent=1), flush=True)
    write_report(result)


def write_report(c):
    f = json.loads((HERE / "fusion_refit.json").read_text())
    p = c["same_server"]["paired"]
    lines = ["# 补充修正实验（GPU 1）", "",
             "## JEV 与最小分差选句：同一 VLM 服务实例重打分", "",
             f"两种方案选句不同的 {c['changed_clause']:,} 条查询，两套假设共 {c['rescored_tuples']:,} 个 FC 元组在同一服务实例上重新打分；"
             "其余查询两方案使用同一键与同一历史分数。融合系数为 Stage 18 dev 冻结的 direct 权重。", "",
             "|方案|R@1 (%)|", "|---|---:|",
             f"|JEV|{c['same_server']['jev_r1']:.2f}|", f"|最小分差规则|{c['same_server']['rule_r1']:.2f}|", "",
             f"JEV − 规则：{p['delta_R@1']:+.2f} 个百分点，95% 区间 [{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}]，单侧 p={p['p_one_sided']:.3f}。", "",
             "选句不同子集上的 R@1 与打分漂移：", "",
             "|项目|值|", "|---|---:|"]
    for k, v in c["changed_subset_r1"].items():
        lines.append(f"|子集 R@1 {k}|{v:.2f}|")
    for k, v in c["drift"].items():
        lines.append(f"|{k} 平均/P95 绝对 logit 差|{v['mean_abs_logit']:.3f} / {v['p95_abs_logit']:.3f}|")
    lines += ["", "## 融合信号消融：冻结系数与 dev 重拟合", "",
              "|变体|R@1 (%)|完整 − 变体（百分点）|95% 区间|", "|---|---:|---:|---:|",
              f"|完整 V5|{f['full']['new']['R@1']:.2f}|—|—|"]
    names = {"without_yes_frozen": "去 Yes/No（冻结）", "without_yes_refit": "去 Yes/No（dev 重拟合）",
             "without_grpo_frozen": "去 GRPO（冻结）", "without_grpo_refit": "去 GRPO（dev 重拟合）", "coarse": "仅粗排"}
    for k, label in names.items():
        d = f[k]["full_minus_variant"]
        lines.append(f"|{label}|{f[k]['new']['R@1']:.2f}|{d['delta_R@1']:+.2f}|[{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]|")
    rg = f["weights"]["refit_without_grpo"]
    lines += ["", f"去 GRPO 重拟合系数：w_coarse={rg['w_coarse']}, w_yes={rg['w_yes']}（dev R@1 {rg['dev_r1']:.2f}%）。"
              f"去 Yes/No 重拟合即 Stage 18 已在 dev 拟合的 direct 权重。{f['empty_hypothesis_queries']} 条查询无有效假设，FC 位置回退为 Yes/No log-odds。"]
    (HERE / "FIX.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
