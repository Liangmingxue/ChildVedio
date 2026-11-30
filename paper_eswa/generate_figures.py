"""Generate all 6 vector PDF figures (Fig.1.pdf .. Fig.6.pdf) for the Chinese ESWA manuscript."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_eswa_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper_eswa/components/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NAVY = "#1F4E79"
TEAL = "#2A9D8F"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
SLATE = "#5C6B73"
LIGHT_BG = "#F7F9FC"
SOFT_RED = "#FDEDEC"
SOFT_GREEN = "#EAFAF1"
SOFT_BLUE = "#EBF5FB"


def _draw_box(ax, x, y, w, h, text, fc="#FFFFFF", ec=NAVY, lw=1.3, fontsize=8.5, weight="normal", tc="#1A1A1A", pad=0.012):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color=tc, linespacing=1.28)


def _draw_arrow(ax, x1, y1, x2, y2, color="#34495E", lw=1.3, style="-|>", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=11,
        linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def make_fig1_paradigm():
    """Fig.1: Single-column paradigm comparison (a) Conventional vs (b) Proposed."""
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Panel (a)
    _draw_box(ax, 0.02, 0.56, 0.96, 0.41, "", fc=SOFT_RED, ec="#E6B0AA", lw=1.1)
    ax.text(0.04, 0.935, "(a) 传统无路由全量 VLM 二阶段重排范式", fontsize=9.3, fontweight="bold", color=CRIMSON, va="center")

    _draw_box(ax, 0.04, 0.69, 0.22, 0.18, "一阶段检索器\nTop-K 候选视频池\n(抹平原始边幅量纲)", fc="#FFFFFF", ec=SLATE, fontsize=7.9)
    _draw_box(ax, 0.33, 0.69, 0.28, 0.18, "全部查询无差别重排\n朴素 Yes/No 或整段盲改\n(48 次请求 / 查询)", fc="#FFFFFF", ec=CRIMSON, fontsize=7.9)
    _draw_box(ax, 0.68, 0.69, 0.28, 0.18, "确认偏置与高误伤输出\n• HFR 随骨干变强升至 28.1%\n• 吞吐仅 0.23 查询/秒", fc="#FADBD8", ec=CRIMSON, fontsize=7.6, weight="bold", tc="#78281F")
    _draw_arrow(ax, 0.27, 0.78, 0.32, 0.78, CRIMSON)
    _draw_arrow(ax, 0.62, 0.78, 0.67, 0.78, CRIMSON)
    ax.text(0.50, 0.605, "痛点：强检索骨干原本排第 1 的正确样本被冻结 VLM 感知噪声大量误翻，且算力开销高昂", ha="center", va="center", fontsize=7.6, color="#922B21")

    # Panel (b)
    _draw_box(ax, 0.02, 0.03, 0.96, 0.49, "", fc=SOFT_BLUE, ec="#AED6F1", lw=1.1)
    ax.text(0.04, 0.49, "(b) 本文：校准决策路由与局部反事实强化学习核验专家系统", fontsize=9.3, fontweight="bold", color=NAVY, va="center")

    _draw_box(ax, 0.04, 0.16, 0.19, 0.21, "多尺度冻结骨干\n(150M / 2B / 8B)\n保留原始余弦边幅", fc="#FFFFFF", ec=NAVY, fontsize=7.6)
    _draw_box(ax, 0.27, 0.16, 0.20, 0.21, "温度校准决策路由\nAccept (0次)\nLight (5次)\nDeep (靶向多选)", fc="#FFFFFF", ec=TEAL, fontsize=7.6, weight="bold")
    _draw_box(ax, 0.51, 0.23, 0.22, 0.14, "脆弱子句靶向 GRPO\nNLI 矛盾 + 词重叠门控", fc="#E8F8F5", ec=TEAL, fontsize=7.3)
    _draw_box(ax, 0.51, 0.055, 0.22, 0.13, "保边幅多证据融合\nw_c·cos + w_f·fc + w_y·yes", fc="#FFFFFF", ec=NAVY, fontsize=7.1)
    _draw_box(ax, 0.77, 0.14, 0.19, 0.23, "NP-CRC 风险门控\n• 7.6× 实测吞吐加速\n• HFR 严格受控 ≤ α\n• 全尺度显著涨点", fc=SOFT_GREEN, ec="#1E8449", fontsize=7.4, weight="bold", tc="#145A32")

    _draw_arrow(ax, 0.24, 0.265, 0.265, 0.265, NAVY)
    _draw_arrow(ax, 0.475, 0.29, 0.505, 0.30, TEAL)
    _draw_arrow(ax, 0.475, 0.21, 0.505, 0.12, NAVY)
    _draw_arrow(ax, 0.62, 0.225, 0.62, 0.19, TEAL)
    _draw_arrow(ax, 0.735, 0.12, 0.765, 0.22, "#1E8449")
    _draw_arrow(ax, 0.37, 0.38, 0.86, 0.38, "#1E8449", rad=-0.12)
    ax.text(0.615, 0.435, "高把握查询直接 Accept (0 次 VLM 请求，零翻转风险)", ha="center", va="center", fontsize=7.2, color="#145A32", fontweight="bold")

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "Fig.1.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Fig.1.png", dpi=220)
    plt.close(fig)


def make_fig2_architecture():
    """Fig.2: Full-width two-column system architecture diagram."""
    fig, ax = plt.subplots(figsize=(12.8, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _draw_box(ax, 0.015, 0.05, 0.465, 0.90, "", fc="#FBFCEE", ec="#B7950B", lw=1.2)
    ax.text(0.03, 0.915, "阶段 I：离线轻量纯文本策略学习与无泄漏统计标定（冻结全部视觉/VLM 权重）", fontsize=9.5, fontweight="bold", color="#7D6608", va="center")

    _draw_box(ax, 0.03, 0.64, 0.20, 0.21, "训练查询与不相交图库\n• 多事件子句切分 [C1..CL]\n• 三路径神谕动作标注\n• 脆弱约束类型诊断", fc="#FFFFFF", ec=SLATE, fontsize=7.9)
    _draw_box(ax, 0.26, 0.64, 0.20, 0.21, "多槽位 LoRA-JEV 路由器\n(Qwen3-4B 受限词元解码)\n单次前向联合预测：\n{Action, Clause, Fragile}", fc="#EBF5FB", ec=NAVY, fontsize=7.9, weight="bold")
    _draw_arrow(ax, 0.235, 0.745, 0.255, 0.745, NAVY)

    _draw_box(ax, 0.03, 0.35, 0.20, 0.22, "局部子句 GRPO 策略网络\n(Qwen2.5-3B + LoRA)\n仅改写脆弱子句 c_i* 并拼接\nDAPO 动态采样 + 非对称裁剪", fc="#E8F8F5", ec=TEAL, fontsize=7.6, weight="bold")
    _draw_box(ax, 0.26, 0.35, 0.20, 0.22, "双重语义门控与边幅奖励\n1) DeBERTa-v3 NLI 矛盾过滤\n2) 词重叠率 ≥ 0.45 最小编辑\n3) logit p(q|v+) - max logit p(q|v-)", fc="#FFFFFF", ec=TEAL, fontsize=7.4)
    _draw_arrow(ax, 0.235, 0.46, 0.255, 0.46, TEAL)
    _draw_arrow(ax, 0.36, 0.345, 0.13, 0.345, CORAL, rad=-0.14)
    ax.text(0.245, 0.285, "组相对优势梯度更新", ha="center", va="center", fontsize=7.3, color=CORAL, fontweight="bold")

    _draw_box(ax, 0.03, 0.08, 0.43, 0.16, "严格三分无泄漏标定：\ndev 集冻结保边幅融合系数 (w_c, w_f, w_y)  |  calib 集拟合温度 T_cal 与 NP-CRC 阈值 τ_α", fc="#FEF9E7", ec="#B7950B", fontsize=7.5, weight="bold")

    _draw_box(ax, 0.50, 0.05, 0.485, 0.90, "", fc=LIGHT_BG, ec=NAVY, lw=1.2)
    ax.text(0.515, 0.915, "阶段 II：在线零生成首词元核验级联与共形风险受控推理", fontsize=9.5, fontweight="bold", color=NAVY, va="center")

    _draw_box(ax, 0.515, 0.64, 0.14, 0.21, "在线查询 Q\n冻结一阶段检索\n(150M / 2B / 8B)\nTop-16 候选池", fc="#FFFFFF", ec=NAVY, fontsize=7.7)
    _draw_box(ax, 0.68, 0.64, 0.14, 0.21, "校准三阶段路由\np = softmax(z/T)\n边际净收益分配\n或 CRC 决策", fc="#EBF5FB", ec=NAVY, fontsize=7.7, weight="bold")
    _draw_box(ax, 0.845, 0.72, 0.125, 0.13, "Path 0: Accept\n0 次 VLM 请求\n直出粗排首位", fc=SOFT_GREEN, ec="#1E8449", fontsize=7.5, weight="bold")
    _draw_arrow(ax, 0.66, 0.745, 0.675, 0.745, NAVY)
    _draw_arrow(ax, 0.825, 0.785, 0.84, 0.785, "#1E8449")

    _draw_box(ax, 0.515, 0.35, 0.21, 0.22, "Path 1: Light 二元核验\nTop-5 视频帧前缀 KV 缓存\n首词元对数几率 s_yes(q, v)\n(5 次单 token 请求)", fc="#FFFFFF", ec=TEAL, fontsize=7.6)
    _draw_box(ax, 0.755, 0.35, 0.215, 0.22, "Path 2: Deep 靶向反事实多选\n定位脆弱子句 (JEV / 最小分差)\n生成 m=3 局部反事实 + 循环置换去偏\n首词元受限选项概率 p_fc(q | v, H)", fc="#E8F8F5", ec=TEAL, fontsize=7.4, weight="bold")
    _draw_arrow(ax, 0.72, 0.635, 0.62, 0.575, TEAL)
    _draw_arrow(ax, 0.78, 0.635, 0.86, 0.575, TEAL)

    _draw_box(ax, 0.515, 0.08, 0.225, 0.20, "保边幅多证据对数几率融合\nS = w_c·sim + w_f·logit(p_fc)\n    + w_y·clip(s_yes)", fc="#FFFFFF", ec=NAVY, fontsize=7.5, weight="bold")
    _draw_box(ax, 0.765, 0.08, 0.205, 0.20, "NP-CRC 似然比安全门控\nΛ(q) = log P(v_top) - log P(v_1)\n若 σ(Λ) < τ_α 则安全回退 v_1\n输出最终风险受控排序", fc=SOFT_GREEN, ec="#1E8449", fontsize=7.3, weight="bold", tc="#145A32")
    _draw_arrow(ax, 0.62, 0.345, 0.62, 0.285, NAVY)
    _draw_arrow(ax, 0.86, 0.345, 0.68, 0.285, NAVY)
    _draw_arrow(ax, 0.745, 0.18, 0.76, 0.18, "#1E8449")
    _draw_arrow(ax, 0.48, 0.48, 0.50, 0.48, "#7D6608", lw=1.6)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "Fig.2.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Fig.2.png", dpi=220)
    plt.close(fig)


def make_fig3_backbone_laws():
    """Fig.3: Dual-panel empirical laws across 150M -> 2B -> 8B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.0))

    tiers = ["150M\n(CLIP4Clip)", "2B\n(Qwen3-Emb)", "8B\n(Qwen3-Emb)"]
    x = np.arange(len(tiers))
    w = 0.24

    anet_yes_hfr = [14.30, 16.70, 18.21]
    anet_zs_hfr = [14.30, 18.27, 20.21]
    ms_yes_hfr = [26.26, 27.85, 28.11]

    b1 = ax1.bar(x - w, anet_yes_hfr, width=w, color="#5DADE2", edgecolor=NAVY, linewidth=0.7, label="ANet 纯 Yes/No")
    b2 = ax1.bar(x, anet_zs_hfr, width=w, color=CORAL, edgecolor="#873600", linewidth=0.7, label="ANet 免训练反事实")
    b3 = ax1.bar(x + w, ms_yes_hfr, width=w, color=CRIMSON, edgecolor="#641E16", linewidth=0.7, label="MSR-VTT 纯 Yes/No")

    for bars in (b1, b2, b3):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}",
                     ha="center", va="bottom", fontsize=6.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers, fontsize=7.6)
    ax1.set_ylabel("有害翻转率 HFR (%) ↑恶化", fontsize=8.0)
    ax1.set_ylim(0, 38.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_title("(a) 骨干越强，盲目重排误伤越严重", fontsize=8.4, fontweight="bold", pad=6)
    ax1.legend(fontsize=6.4, loc="upper left", frameon=True)

    anet_c = [30.45, 53.33, 60.08]
    anet_v5 = [60.32, 69.33, 69.66]
    ms_c = [39.60, 53.50, 55.50]
    ms_v5 = [53.70, 57.70, 57.90]

    ax2.plot(x, anet_c, "o--", color="#85929E", lw=1.4, markersize=4.8, label="ANet 粗排 (V0)")
    ax2.plot(x, anet_v5, "s-", color=NAVY, lw=2.0, markersize=5.2, label="ANet 本文 (V5)")
    ax2.plot(x, ms_c, "^--", color="#F5B041", lw=1.4, markersize=4.8, label="MSR-VTT 粗排 (V0)")
    ax2.plot(x, ms_v5, "D-", color=TEAL, lw=2.0, markersize=5.0, label="MSR-VTT 本文")

    offsets_anet = [(0.0, 2.5), (-0.18, 2.5), (-0.22, 2.5)]
    for xi, (c_val, v_val), (dx, dy) in zip(range(3), zip(anet_c, anet_v5), offsets_anet):
        ax2.text(xi + dx, v_val + dy, f"+{v_val - c_val:.1f}%", fontsize=6.7, fontweight="bold", color=NAVY)

    offsets_ms = [(0.06, -4.6), (-0.26, 1.9), (-0.28, -5.2)]
    for xi, v_val, (dx, dy) in zip(range(3), ms_v5, offsets_ms):
        ax2.text(xi + dx, v_val + dy, f"{v_val:.1f}%", fontsize=6.5, fontweight="bold", color="#117864")

    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers, fontsize=7.6)
    ax2.set_ylabel("检索精度 R@1 (%) ↑", fontsize=8.0)
    ax2.set_ylim(26, 77)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(b) 双数据集三档骨干一致性增益", fontsize=8.4, fontweight="bold", pad=6)
    ax2.legend(fontsize=6.3, loc="lower right", frameon=True)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / "Fig.3.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Fig.3.png", dpi=220)
    plt.close(fig)


def make_fig4_pareto_and_cost():
    """Fig.4: Monotonic Pareto curve + Warm online throughput speedup."""
    sens = json.load(open(ROOT / "results/ESWA_TABLES_AND_SENSITIVITY.json"))
    p_data = sens["activitynet_8b_monotonic_pareto"]
    cpq = [0, 3, 5, 8, 12, 16, 20, 25, 48]
    jev_r1 = [p_data[str(c)]["jev_R@1"] for c in cpq]
    mar_r1 = [p_data[str(c)]["margin_R@1"] for c in cpq]
    rnd_r1 = [p_data[str(c)].get("random_expected_R@1", p_data[str(c)].get("random_R@1")) for c in cpq]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.32, 1.0]})

    ax1.plot(cpq, jev_r1, "o-", color=NAVY, lw=2.0, markersize=4.6, label="校准 LoRA-JEV 路由")
    ax1.plot(cpq, mar_r1, "s--", color=TEAL, lw=1.5, markersize=4.0, label="粗排边幅分配")
    ax1.plot(cpq, rnd_r1, "^:", color=SLATE, lw=1.3, markersize=3.8, label="同预算随机期望")
    ax1.scatter([5], [67.52], color=CRIMSON, zorder=6, s=34)
    ax1.annotate("5次/查询: 67.52%\n(节省89.6%请求)", xy=(5, 67.52), xytext=(10.0, 63.3),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
                 fontsize=6.5, fontweight="bold", color=CRIMSON)
    ax1.set_xlabel("平均 VLM 请求数 / 查询", fontsize=7.9)
    ax1.set_ylabel("ActivityNet 8B R@1 (%)", fontsize=7.9)
    ax1.set_ylim(59.5, 70.6)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.set_title("(a) 预算-精度单调帕累托曲线", fontsize=8.4, fontweight="bold", pad=6)
    ax1.legend(fontsize=6.5, loc="lower right", frameon=True)

    arms = ["全量 V5\n(48次)", "Light\n(5次)", "边幅路由\n(4.98次)", "LoRA-JEV\n(4.98次)"]
    qps = [0.226, 1.725, 1.732, 1.717]
    colors = [SLATE, "#5DADE2", TEAL, NAVY]
    bars = ax2.bar(np.arange(len(arms)), qps, width=0.54, color=colors, edgecolor="#1C2833", linewidth=0.7)
    for b, v in zip(bars, qps):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f} q/s\n({1.0/v:.2f}s)",
                 ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax2.text(1.5, 2.28, "路由方案实测吞吐提升 7.6× (0.58s vs 4.43s)", ha="center", va="center",
             fontsize=6.7, fontweight="bold", color=CRIMSON,
             bbox=dict(boxstyle="round,pad=0.22", facecolor=SOFT_RED, edgecolor=CRIMSON, lw=0.8))
    ax2.set_xticks(np.arange(len(arms)))
    ax2.set_xticklabels(arms, fontsize=6.8)
    ax2.set_ylabel("在线吞吐量 (查询/秒) ↑", fontsize=7.9)
    ax2.set_ylim(0, 2.58)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(b) 预热在线服务吞吐实测", fontsize=8.4, fontweight="bold", pad=6)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / "Fig.4.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Fig.4.png", dpi=220)
    plt.close(fig)


def make_fig5_sensitivity():
    """Fig.5: Candidate pool K sensitivity & NP-CRC alpha safety verification."""
    sens = json.load(open(ROOT / "results/ESWA_TABLES_AND_SENSITIVITY.json"))
    ks = [5, 8, 10, 12, 16]
    ak = sens["activitynet_8b_k_sensitivity"]
    y_r1 = [ak[str(k)]["yesno_refit_R@1"] for k in ks]
    g_r1 = [ak[str(k)]["grpo_v4_R@1"] for k in ks]
    j_r1 = [ak[str(k)]["joint_v5_R@1"] for k in ks]

    al_dict = sens["msrvtt_8b_np_crc_alpha_sensitivity"]
    alphas = [1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
    keys_a = ["0.01", "0.02", "0.03", "0.05", "0.08", "0.10"]
    emp_hfr = [al_dict[k]["empirical_HFR_pct"] for k in keys_a]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.85))

    ax1.plot(ks, j_r1, "o-", color=NAVY, lw=2.0, markersize=5, label="完整联合校准 (V5)")
    ax1.plot(ks, g_r1, "s--", color=TEAL, lw=1.6, markersize=4.5, label="仅靶向 GRPO (V4)")
    ax1.plot(ks, y_r1, "^:", color=CORAL, lw=1.5, markersize=4.5, label="重拟合 Yes/No (V1)")
    ax1.set_xticks(ks)
    ax1.set_xlabel("重排候选池规模 K", fontsize=7.9)
    ax1.set_ylabel("ActivityNet 8B R@1 (%)", fontsize=7.9)
    ax1.set_ylim(66.8, 70.1)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.set_title("(a) 候选池大小 K 敏感性分析", fontsize=8.4, fontweight="bold", pad=6)
    ax1.legend(fontsize=6.5, loc="lower right", frameon=True)

    ax2.plot([0, 10.5], [0, 10.5], "--", color=CRIMSON, lw=1.3, label="理论风险上界 (HFR = α)")
    ax2.fill_between([0, 10.5], [0, 0], [0, 10.5], color=SOFT_GREEN, alpha=0.65, label="有限样本安全满足域")
    ax2.plot(alphas, emp_hfr, "o-", color="#1E8449", lw=2.0, markersize=5, label="实测经验 HFR (%)")
    ax2.annotate("α=1%: HFR=0.00%\n(R@1=55.90%)", xy=(1.0, 0.0), xytext=(1.8, 0.35),
                 arrowprops=dict(arrowstyle="->", color="#145A32", lw=0.8), fontsize=6.3, fontweight="bold", color="#145A32")
    ax2.annotate("α=3%: HFR=1.44% ≤ 3%\n(R@1=56.30%, 仅8条误伤)", xy=(3.0, 1.44), xytext=(4.3, 2.7),
                 arrowprops=dict(arrowstyle="->", color="#145A32", lw=0.8), fontsize=6.3, fontweight="bold", color="#145A32")
    ax2.set_xlim(0.5, 10.5)
    ax2.set_ylim(-0.4, 10.5)
    ax2.set_xlabel("预设风险水平 α (%)", fontsize=7.9)
    ax2.set_ylabel("测试集实测 HFR (%)", fontsize=7.9)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_title("(b) NP-CRC 风险上界验证 (MSR-VTT 8B)", fontsize=8.4, fontweight="bold", pad=6)
    ax2.legend(fontsize=6.3, loc="upper left", frameon=True)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / "Fig.5.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Fig.5.png", dpi=220)
    plt.close(fig)


def make_fig6_qualitative_cases():
    """Fig.6: Full-width qualitative & boundary case study using actual extracted video frames."""
    frames_root = ROOT / "data/activitynet_captions/cvr/frames"
    cases = [
        (
            "v_0hdwFR5qWz4",
            ["02.jpg", "05.jpg", "08.jpg", "12.jpg"],
            "案例 A (val1_0131)：路由直接 Accept 拦截二元 Yes/No 误伤翻转",
            "查询摘要 (13 子句蒙太奇)：城市日夜切换 → 室内看台合影 → 男孩对着镜头做鬼脸 →\n"
            "桌上足球与人群欢呼拥抱 → 片尾字幕。\n"
            "• 8B 粗排：Rank #1 (余弦分差 0.1008)  |  • 无路由 Yes/No：误降为 Rank #3 (均匀帧漏瞬时镜头)\n"
            "• 本文决策：LoRA-JEV 识别高置信边幅 → 路由至 Accept (0 次调用)，零成本守住 Rank #1。",
            SOFT_GREEN, "#1E8449",
        ),
        (
            "v_-2VzSMAdzl4",
            ["00.jpg", "05.jpg", "11.jpg", "14.jpg"],
            "案例 B (val1_0005)：局部脆弱子句靶向 GRPO 反事实消除近邻混淆",
            "查询摘要 (7 子句滑水长视频)：汽车拖船 → 男子滑水落水再起 → 草地野餐 →\n"
            "[C6: 一对男女坐在充气圈上滑水] → 圆板滑水。\n"
            "• 8B 粗排：Rank #4  |  • 朴素 Yes/No：Rank #5 (多个湖面滑水硬负样本同获高 Yes 概率)\n"
            "• 本文靶向 [C6] 生成 3 条最小编辑反事实假设 → 多选对数几率精准将其拉回 Rank #1。",
            SOFT_BLUE, NAVY,
        ),
        (
            "v_1oM26-0yFcM",
            ["01.jpg", "06.jpg", "10.jpg", "14.jpg"],
            "案例 C (val1_0207)：代表性失败边界分析（粗排落出 Top-16 候选池）",
            "查询摘要 (3 子句田径投掷)：男子在田径场投掷球体 → 佩戴奖牌向观众挥手 →\n"
            "再次投掷且裁判在草地测量距离。\n"
            "• 8B 粗排：Rank #22 (超出 K=16 截断池；远景小目标投掷物被大量田径赛场视频稀释)\n"
            "• 边界启示：二阶段重排受限于候选召回上限 (95.40%)，后续可引入动态扩容 K 机制。",
            SOFT_RED, CRIMSON,
        ),
    ]

    fig = plt.figure(figsize=(12.8, 5.7))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 3.85], hspace=0.32, wspace=0.08)

    for row_i, (vid, fnames, title, body, bg_c, border_c) in enumerate(cases):
        for col_j, fn in enumerate(fnames):
            ax = fig.add_subplot(gs[row_i, col_j])
            img_p = frames_root / vid / fn
            im = Image.open(img_p).convert("RGB").resize((224, 148))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_c)
                sp.set_linewidth(1.1)
            ax.set_title(f"{vid} (f{fn[:2]})", fontsize=6.7, pad=2, color="#2C3E50")

        ax_txt = fig.add_subplot(gs[row_i, 4])
        ax_txt.set_xlim(0, 1)
        ax_txt.set_ylim(0, 1)
        ax_txt.axis("off")
        _draw_box(ax_txt, 0.005, 0.03, 0.99, 0.94, "", fc=bg_c, ec=border_c, lw=1.2)
        ax_txt.text(0.025, 0.83, title, fontsize=8.4, fontweight="bold", color=border_c, va="center")
        ax_txt.text(0.025, 0.39, body, fontsize=7.25, color="#1C2833", va="center", linespacing=1.34)

    fig.subplots_adjust(left=0.012, right=0.992, top=0.96, bottom=0.03)
    fig.savefig(FIG_DIR / "Fig.6.pdf", dpi=300)
    fig.savefig(FIG_DIR / "Fig.6.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_paradigm()
    make_fig2_architecture()
    make_fig3_backbone_laws()
    make_fig4_pareto_and_cost()
    make_fig5_sensitivity()
    make_fig6_qualitative_cases()
    print("Regenerated Fig.1.pdf .. Fig.6.pdf cleanly!")
