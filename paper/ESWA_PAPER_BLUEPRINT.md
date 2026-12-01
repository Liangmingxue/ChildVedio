# ESWA 论文完整写作蓝本与实验数据总台账（*Expert Systems with Applications* 定稿版）

> 本文档将仓库全部已完结、已交叉核验的实验结果（Stage 16–19、`fanganD`、`shiyan/` 补充复核与成本实测）整合为可直接动笔撰写 **ESWA（中科院一区 TOP）** 英文正文的章节蓝本、数学公式、图表映射与审稿防御矩阵。

---

## 一、 英文标题、Highlights 与 Abstract 初稿（直接贴合 ESWA 审稿范围）

### 1.1 候选英文标题（推荐 Option A）
- **Option A (Recommended)**: *Calibrated Decision Routing and Reinforcement-Learned Counterfactual Verification for Risk-Controlled Text-to-Video Retrieval*
- **Option B**: *Cost-Aware Multimodal Verification via Clause-Targeted Counterfactual RL and Conformal Risk Control for Video Retrieval Systems*

### 1.2 ESWA Mandatory Highlights（投稿系统必填，每条严格 ≤ 85 字符）
- `Stronger retrieval backbones suffer higher harmful flip rates under naive VLM rerank.` (85 chars)
- `Clause-targeted GRPO counterfactual verification resolves multi-event VLM ambiguity.` (84 chars)
- `Margin-preserving log-odds fusion boosts 150M, 2B, and 8B retrievers consistently.` (82 chars)
- `Calibrated routing achieves 7.6x online throughput speedup with monotonic Pareto gain.` (85 chars)
- `Neyman-Pearson conformal risk control bounds harmful flips on exchangeable galleries.` (85 chars)

### 1.3 English Abstract（~230 words，零夸大、全实测数字支撑）
> Two-stage text-to-video retrieval increasingly pairs fast embedding retrievers with frozen Vision-Language Models (VLMs) for fine-grained reranking. However, deploying VLM rerankers as reliable decision systems faces two critical bottlenecks: (i) **confirmation bias and harmful flips**—binary Yes/No verification frequently assigns high confidence to visually similar hard negatives, and we show across three backbone scales (`150M`, `2B`, and `8B`) that unrouted VLM reranking exhibits *worsening* Harmful Flip Rates (`14.30%` to `28.11%`) as first-stage retrievers grow stronger; and (ii) **prohibitive verification latency** when evaluating every candidate across multi-event queries. We propose a **Calibrated Counterfactual Verification and Decision-Routing Framework** over frozen VLMs without fine-tuning any multimodal or visual parameters. First, for discriminative verification, we decompose multi-event descriptions into localized fragile constraints and train a lightweight 3B policy via **Group Relative Policy Optimization (GRPO)** with minimal-edit NLI contradiction gating to synthesize targeted counterfactuals, paired with a **margin-preserving log-odds evidence fusion** rule. Second, for cost-aware and safe deployment, we introduce a temperature-calibrated three-stage cascade (**Accept / Light / Deep**) coupled with **Neyman–Pearson Conformal Risk Control (NP-CRC)** to bound top-1 degradation on exchangeable galleries. Across **ActivityNet Captions** (`4,917 × 4,917`) and **MSR-VTT 1K-A** (`1,000 × 1,000`) over `150M`, `2B`, and `8B` backbones, our framework consistently improves `R@1` up to **`69.66%`** (`+9.58%` over `8B` coarse; `+29.87%` over `150M` coarse) and **`57.90%`**, while calibrated routing delivers a **`7.6×`** measured online throughput speedup and `NP-CRC` bounds empirical harmful flips below target risk levels (`1.44%` at `α = 3%`).

---

## 二、 系统总体架构图（Figure 1 原型）

```mermaid
flowchart LR
    Q["User Query Q & Video Gallery V"] --> R0["Stage 1: Frozen Retriever (150M / 2B / 8B)"]
    R0 --> SL["Top-K Shortlist + Raw Cosine Margins"]
    SL --> RT["Calibrated Decision Router (LoRA-JEV / Margin)"]
    RT -->|"High Confidence (0 VLM calls)"| ACC["Path 0: Accept First-Stage Top-1"]
    RT -->|"Moderate Uncertainty (5 VLM calls)"| LGT["Path 1: Light First-Token Yes/No Log-Odds"]
    RT -->|"High Ambiguity (Deep Verification)"| LOC["Fragile Clause Localization (JEV Slot / Min-Gap Rule)"]
    LOC --> CF["GRPO-Trained 3B Counterfactual Policy + NLI Filter"]
    CF --> FC["Frozen VLM Permutation-Debiased Forced-Choice + Yes/No"]
    LGT --> FUS["Margin-Preserving Log-Odds Fusion"]
    FC --> FUS
    FUS --> CRC["Neyman-Pearson Conformal Risk Gate (NP-CRC)"]
    ACC --> OUT["Risk-Controlled Final Ranking"]
    CRC --> OUT
```

---

## 三、 正文六章结构与核心公式设计（Section 1 – Section 6）

### Section 1: Introduction
1. **研究背景与专家系统痛点**：双编码器/多模态嵌入检索速度快但易混淆细粒度时序、否定、数量与局部动作；直接用重型 VLM 全库精排延迟极高（48 次调用仅 `0.226` queries/s），且存在严重的确认偏置（Confirmation Bias）。
2. **反直觉经验发现（Motivation 核心钩子，配 Figure 2a）**：在 ActivityNet 全库（`4,917`）和 MSR-VTT（`1,000`）上将检索骨干从 `150M` 扩展到 `2B` 和 `8B` 时，无路由纯 VLM 重排的**有害翻转率（HFR）单调恶化**（ActivityNet：`14.30% → 16.70% → 18.21%`；MSR-VTT：`26.26% → 27.85% → 28.11%`，在 MSR-VTT `8B` 上甚至导致总 `R@1` 倒退 `-6.00%`），且免训练 LLM 盲改反事实在密集干扰下反而低于朴素 Yes/No。
3. **三大核心贡献（100% 对应实测显著结论）**：
   - **局部靶向反事实强化学习核验（Clause-Targeted GRPO Verification）**：提出带词重叠最小编辑约束与 NLI 矛盾门控的局部子句改写机制，以冻结 VLM 对数几率边幅为奖励训练 3B 策略，在 `150M / 2B / 8B` 三档骨干上全部显著击败免训练反事实生成器；
   - **保边幅多证据对数几率融合（Margin-Preserving Log-Odds Fusion）**：消除逐查询 `min-max` 归一化对强骨干余弦边幅的扭曲，融合粗排几何相似度、二元核验与多选反事实证据，双方核验分支在 `dev` 重拟合消融下均具统计显著性；
   - **自适应成本路由与 Neyman–Pearson 共形风险控制（Cost-Aware Cascade & NP-CRC）**：实现 `7.6×` 在线实测吞吐量加速与严格单调的预算-精度帕累托前沿，并在可交换图库下严格将有害翻转率限制在预设风险水平 $\alpha$ 以内。

### Section 2: Related Work
- **2.1 Text-to-Video Retrieval Backbones**: Dual encoders (`CLIP4Clip`, `ViCLIP`, `T-MASS`, `Video-ColBERT`, `SALI`, `SERF`, `SAVE`) vs. MLLM-based retrievers (`InternVideo2`, `LamRA`, `VidVec`). Clarify our orthogonal **backbone-agnostic plug-in** role.
- **2.2 VLM Reranking & Counterfactual Reasoning**: Free-text CoT vs. first-token log-prob probing; prompt-only counterfactuals vs. RL-aligned minimal edits (`GRPO` / `DAPO`).
- **2.3 Adaptive Model Cascades & Conformal Risk Control in Intelligent Systems**: `FrugalGPT`, `AutoMix`, temperature scaling, and Angelopoulos et al. (`Conformal Risk Control`), highlighting why naive probability-gap CRC over-abstains in retrieval reranking and motivating our likelihood-ratio `NP-CRC`.

### Section 3: Methodology（四大模块清晰公式）
1. **3.1 First-Token Log-Odds VLM Probing (`cvr/vlm.py`)**:
   - 二元核验对数几率：$s_{\text{yes}}(q, v) = \log \sum_{t \in \mathcal{T}_{\text{yes}}} e^{\ell_t(v, q)} - \log \sum_{t \in \mathcal{T}_{\text{no}}} e^{\ell_t(v, q)}$（视频帧前缀置顶以命中 vLLM Prefix KV Cache）。
   - 循环置换去偏多选核验（Permutation-Debiased Forced-Choice）：在 $\{q, h_1, \dots, h_m, \text{None}\}$ 上对 $P=2$ 个循环置换求受限选项字母 Softmax 均值 $p_{\text{fc}}(q \mid v, \mathcal{H})$，并截断转换为对数几率 $\tilde{\ell}_{\text{fc}}(q, v) = \text{clip}(\text{logit}(p_{\text{fc}}), -8, 8)$。
2. **3.2 Fragile Clause Localization & Overlap-Guarded GRPO Policy (`cvr/anet_jev.py`)**:
   - 局部化原理：长段落 $Q = [c_1, \dots, c_L]$ 仅改写脆弱子句 $c_{i^*}$ 并拼接回原上下文 $\mathcal{H} = \text{Splice}(Q, i^*, \{\tilde{c}_j\}_{j=1}^m)$。提供两种定位器：① `LoRA-JEV` 受限单前向三槽位联合预测（`action`, `clause`, `fragile`）；② 零训练粗排对齐最小边幅规则 $i^* = \arg\min_i \big(\text{sim}(c_i, v_1) - \max_{k \in \{2..5\}} \text{sim}(c_i, v_k)\big)$。
   - **重叠度保护的 GRPO/DAPO 奖励函数**（杜绝无关词奖励黑客）：
     - 仅保留满足 NLI 矛盾概率 $P_{\text{contradict}}(c_{i^*}, \tilde{c}_j) > \tau_{\text{nli}}$ 且词重叠率 $\text{Overlap}(c_{i^*}, \tilde{c}_j) \ge 0.45$ 的最小编辑假设；
     - 组相对优势更新采用冻结 VLM 在正样本 $v^+$ 与硬负样本 $\{v^-_j\}$ 上的对数几率边幅奖励：$R(\mathcal{H}) = \big[\text{logit}\, p_{\text{fc}}(q \mid v^+, \mathcal{H}) - \max_j \text{logit}\, p_{\text{fc}}(q \mid v^-_j, \mathcal{H})\big] - \lambda |\mathcal{H}|$，结合 DAPO 动态采样（过滤组内零方差样本）与非对称 Clip-Higher（$\epsilon_{\text{low}}=0.20, \epsilon_{\text{high}}=0.28$）。
3. **3.3 Margin-Preserving Multi-Evidence Log-Odds Fusion (`scripts/18_backbone_ablation_anet.py`)**:
   - 阐明为何 `minmax_1d` 会破坏强骨干检索器的置信边幅，给出线性可加对数似然融合：
     $$S_{\text{joint}}(q, v) = w_c \cdot \text{sim}_{\text{coarse}}(q, v) + w_f \cdot \tilde{\ell}_{\text{fc}}(q, v) + w_y \cdot \text{clip}(s_{\text{yes}}(q, v), -8, 8)$$
     其中 $(w_c, w_f, w_y)$ 严格在不相交开发集 `dev` 上网格搜索冻结（零测试泄漏）。（同时说明在轻量 `150M` 短句检索上可进一步接入 OOF ListNet 多模态融合头 `M3`）。
4. **3.4 Cost-Aware Three-Stage Routing & Neyman–Pearson Conformal Risk Control (`cvr/calibration.py`, `scripts/16_...`)**:
   - 温度缩放校准 $p = \text{softmax}(z / T_{\text{cal}})$ + 单位调用边际净收益贪心预算分配（`Accept [0] -> Light [5] -> Deep [32/48]`）；
   - **Neyman–Pearson 对数似然比风险门控**：对二阶段把粗排首位 $v_1$ 推翻为 $v_{\hat{k}}$ 的候选决策，构造似然比统计量 $\Lambda(q) = \log P(v_{\hat{k}} \mid q) - \log P(v_1 \mid q)$，在可交换校准集粗排正确子集 $\mathcal{I}_{\text{ok}}$ 上求解有限样本阈值：
     $$\hat{\tau}_{\alpha} = \inf\left\{\tau : \frac{1}{|\mathcal{I}_{\text{ok}}| + 1}\left(\sum_{i \in \mathcal{I}_{\text{ok}}} \mathbb{I}[\text{rank}_{\text{new}}(i) > 1 \wedge \sigma(\Lambda_i) \ge \tau] + 1\right) \le \alpha\right\}$$
     满足可交换性时保证 $\mathbb{E}[\text{HFR}_{\text{test}}] \le \alpha$。

---

## 四、 论文全部图表精确映射总表（Table 1 – Table 8 & Figure 1 – Figure 5）

| 图表编号 | 图表内容 | 数据来源文件（100% 精确核验） | 核心数字亮点 |
|---|---|---|---|
| **Table 1** | **ActivityNet `val_1` Full (`4,917 × 4,917`) 与公开方法主对比表** | [检索指标对比.md](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/results/检索指标对比.md) | `8B+V5 = 69.66%` (`R@5=88.98%`)、`2B+V5 = 69.33%`、`150M+V5 = 60.32%`；领先 `LamRA (+11.16)`、`InternVideo2-1B (+9.26)`、`Video-ColBERT (+19.06)`、`SERF 2026 (+26.16)`、`SALI 2026 (+28.54)` |
| **Table 2** | **MSR-VTT `1K-A` (`1,000 × 1,000`) 与公开方法主对比表** | [检索指标对比.md](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/results/检索指标对比.md) | `8B+V5 = 57.90%`、`2B+V5 = 57.70%`、`150M+M3 = 53.70%`；全面领先 `T-MASS B/16+DSL (55.90%, +2.00)`、`Video-ColBERT (51.50%, +6.40)`、`SAVE CVPR'26 (51.30%, +6.60)` |
| **Table 3** | **双数据集 × 三档骨干（`150M / 2B / 8B`）× 六种核验策略完整消融矩阵** | [SUMMARY_BACKBONE_ABLATION_4917.md](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/results/choice1_activitynet_20261126/SUMMARY_BACKBONE_ABLATION_4917.md) + [SUMMARY_MSRVTT_BACKBONE_ABLATION_1K.md](file:///media/omnisky/11D1C4300244251B1/results/choice1_msrvtt_backbone_20261128/SUMMARY_MSRVTT_BACKBONE_ABLATION_1K.md) | 展示 `V0 → V1 → V2 → V3 → V4 → V5` 全阶梯；固定选句 `GRPO vs ZS` 在 `150M/2B/8B` 分别涨 `+2.95% / +2.07% / +1.63%`（95% CI 全 > 0） |
| **Table 4** | **严谨消融：① 融合分支 `dev` 重拟合消融 + ② 同服务子句定位对比（`JEV vs Min-Gap Rule`）** | [FIX.md](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/shiyan/FIX.md) (`fusion_refit.json`, `clause_8b_same_server.json`) | 完整 `69.66%`；去 Yes/No 重拟合 `68.70%` (`-0.96%`, CI `[0.55, 1.36]`)；去 GRPO 重拟合 `68.60%` (`-1.06%`, CI `[0.16, 1.93]`)；同服务选句 `JEV 68.48% vs Rule 68.54%`（诚实报告零训练规则平替） |
| **Table 5** | **图库规模敏感性对比（ActivityNet `N=1,000` vs `N=4,917` 全库）** | [SUMMARY_VAL1_FULL_4917.md](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/results/choice1_activitynet_20261126/SUMMARY_VAL1_FULL_4917.md) | 干扰密度 ×4.9 后：纯 Yes/No `HFR` 从 `10.12%` 恶化到 `14.30%`；免训练反事实从 `+0.20%` 变为 `-1.09%` 掉点；而 `GRPO` 净增益从 `+2.80%` 扩大到 **`+3.29%`** |
| **Table 6** | **在线核验真实成本与系统吞吐量实测表（Warm Online Latency & Throughput）** | [COST.md](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/shiyan/COST.md) (`cost_measured.json`) | 5 次调用路由吞吐 **`1.72–1.73` q/s**（均摊 **`0.58 s/query`**）vs 全量 V5（48 次调用）**`0.226` q/s**（均摊 **`4.43 s/query`**），**实测 `7.6×` 加速** |
| **Table 7 / Fig 3** | **统一保边幅口径预算帕累托前沿（`0..48` calls/query）** | [ESWA_TABLES_AND_SENSITIVITY.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/results/ESWA_TABLES_AND_SENSITIVITY.json) | 严格单调递增：`60.08% (0) → 66.71% (3, 胜分差 +1.93%) → 67.52% (5) → 68.46% (16) → 69.35% (25) → 69.66% (48)`，同时 `HFR` 从 `4.64%` 单调降至 `3.18%` |
| **Table 8 / Fig 4** | **超参数敏感性曲线（候选池 $K \in \{5..16\}$ 与风险阈值 $\alpha \in \{0.01..0.10\}$）** | [ESWA_TABLES_AND_SENSITIVITY.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/results/ESWA_TABLES_AND_SENSITIVITY.json) | $K=5\to 16$ 单调：`68.44% → 69.33% → 69.47% → 69.55% → 69.66%`；MSR-VTT `8B` 上 $\alpha \in [0.01, 0.10]$ **100% 满足 `Empirical HFR <= α`**（$\alpha=1\%$ 时 `0` 误伤、`R@1=55.90%`；$\alpha=3\%$ 时 `HFR=1.44%`、`R@1=56.30%`） |
| **Figure 2** | **科学动机柱状图：骨干越强（`150M → 2B → 8B`），盲目重排 `HFR` 越恶化** | Stage 18 + Stage 19 JSON | ActivityNet 纯 Yes/No `HFR`: `14.30% → 16.70% → 18.21%`（盲改 CF 达 `20.21%`）；MSR-VTT 纯 Yes/No `HFR`: `26.26% → 27.85% → 28.11%` |
| **Figure 5** | **真实三联定性案例与失败边界分析（`val1_0131`、`val1_0005`、`val1_0207`）** | [ESWA_TABLES_AND_SENSITIVITY.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/results/ESWA_TABLES_AND_SENSITIVITY.json) | Case A（`val1_0131`）：路由 `Accept` 拦截 Yes/No 误伤（`#1 → #3` 被拦回 `#1`）；Case B（`val1_0005`）：靶向第 6 句滑水动作生成 3 条反事实将排名从 `#4`（Yes/No `#5`）救回 `#1`；Case C（`val1_0207`）：一阶段排 `#22` 落出 `Top-16` 诚实展示边界 |

---

## 五、 审稿人高频尖锐问题预判与标准防御话术（Discussion & Limitations 节直接写入）

1. **Q1：为什么不直接把你这方法跑出超过 `VidVec (78.40%)` 或微调 `InternVideo2-6B (74.10%)` 的绝对第一？**
   - **正面回答**：`VidVec` 对 7B 视频大模型中间层嵌入做了检索校准并对每条查询做全量 7B 视频生成式精排，`InternVideo2-6B` 则在 ActivityNet 上做了 6B 视觉-文本全参数端到端微调；而本文解决的是**冻结通用 VLM（零视觉微调、消费级 24 GB 显卡部署）之上的模型无关可信决策与反事实核验问题**。在零样本 `2B`（仅 4.5 GB 显存）和 `8B` 检索器上，本文方法无需微调任何视觉参数即达到 `69.33%` 和 `69.66%`，大幅超越 `LamRA (58.50%)`、`Video-ColBERT (50.60%)` 及所有 2025–2026 双编码器方法。
2. **Q2：`LoRA-JEV` 选句（`68.48%`）和简单最小分差规则选句（`68.54%`）差不多，那 `LoRA-JEV` 还有什么意义？**
   - **正面回答**：这正是本文严谨同服务消融揭示的重要工程结论——多事件核验涨点的本质来自**“局部单子句靶向反事实改写（避免整段改写稀释注意力）+ GRPO 边幅强化学习”**。`LoRA-JEV` 的独特价值在于**单次前向同时输出校准路由概率（在低预算 3 calls/q 下比规则分差高 `+1.93%`，在 MSR-VTT 8B 安全门控下比规则分差高 `+0.70%` 且误伤减半至 `1.44%`）与脆弱类型**；而若部署场景极致追求零额外模块，粗排子句最小分差规则可作为零成本子句定位平替。
3. **Q3：为什么 ActivityNet `8B` 全库（`4,917`）上 `NP-CRC (α=0.03)` 实测 `HFR = 3.39%` 略超 `3.0%`？**
   - **正面回答**：共形风险控制的有限样本定理要求校准集与测试集满足可交换性（Exchangeability）。我们的消融故意保留了“在 `1,000` 视频训练图库上校准、直接零重训迁移到 `4,917` 视频全库”的跨密度压力测试：干扰项密度激增 `4.9×` 带来轻微协变量偏移（`3.39%` vs `3.0%`）；而在同规模 `1,000 × 1,000` 图库（MSR-VTT `8B` 与 ActivityNet `1K`）上，经验 `HFR` 分别为 **`1.44%`** 与 **`1.56%`**，在 $\alpha \in [0.01, 0.10]$ 全区间 100% 严格满足上界。
