"""Build the compact experiment table after the live verification finishes."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent


def read(name):
    return json.loads((here / name).read_text())


component = read("components.json")
budget = read("margin_control.json")["24585"]
clause = read("clause_8b.json")
fusion = read("fusion_8b.json")
msr = read("msrvtt.json")
text = [
    "# 固定候选、核验器与预算的补充消融",
    "",
    "ActivityNet 使用完整 val_1，4,917 条段落查询对应 4,917 个视频。每一行方法比较使用相同的 Top-16 候选。",
    "",
    "|固定 JEV 子句，比较 GRPO 与免训练生成器|R@1 差值（百分点）|配对 95% 区间|",
    "|---|---:|---:|",
]
for label, item in zip(("150M","2B","8B"),component.values()):
    pair = item["paired_V4_minus_V3"]
    lo, hi = pair["ci95"]
    text.append(f"|{label}|{pair['delta_R@1']:+.2f}|[{lo:.2f}, {hi:.2f}]|")
lo,hi = clause["paired"]["ci95"]
text.extend([
    "",
    "## 8B 子句选择与核验信号",
    "",
    f"固定 GRPO 后，最小分差规则的 R@1 为 {clause['rule_r1']:.2f}%，JEV 为 {clause['jev_r1']:.2f}%。"
    f"两者在 {clause['changed_clause']:,} 条查询上选句不同，全测试集配对差值为 "
    f"{clause['paired']['delta_R@1']:+.2f} 个百分点，95% 区间 [{lo:.2f}, {hi:.2f}]。",
    "",
    f"相同联合融合系数下，完整重放为 {fusion['full']['new']['R@1']:.2f}%，"
    f"移除 Yes/No 分支为 {fusion['without_yes']['new']['R@1']:.2f}%，"
    f"移除 GRPO 分支为 {fusion['without_grpo']['new']['R@1']:.2f}%。",
    "",
    "## 相同预算的路由",
    "",
    f"按旧报告的 24,581 次动作预算，旧 JEV 为 {budget['published_jev']:.2f}%，"
    f"本次匹配动作数量的分差分配为 {budget['margin']['new']['R@1']:.2f}%，"
    f"随机分配的期望为 {budget['random_expected_r1']:.2f}%。"
    "旧路由的逐查询动作没有保存。本次从权重独立重放在 5 次预算下全部执行 Light，R@1 为 68.19%。",
    "",
    "在 8B 的原始路由中，关门控和两档 NP 风险阈值均得到 66.12% R@1、误伤 100 条；两档拟合阈值都为零。",
    "",
    "## MSR-VTT 1K-A",
    "",
    f"固定本数据集的 prompt 核验分支和 {msr['learned']['calls']:,} 次调用，"
    f"已有路由为 {msr['learned']['r1']:.2f}%，分差规则为 {msr['margin']['r1']:.2f}%，"
    f"随机分配期望为 {msr['random_expected_r1']:.2f}%。固定原 D3 路由时，"
    "3B 生成器训练前后 R@1 均为 53.50%。这组使用 MSR-VTT 原有模型，单句数据没有段落选句对照。",
    "",
    "输入、重放偏差与调用计价见同目录 README.md。"
])
(here / "RESULTS.md").write_text("\n".join(text)+"\n")
