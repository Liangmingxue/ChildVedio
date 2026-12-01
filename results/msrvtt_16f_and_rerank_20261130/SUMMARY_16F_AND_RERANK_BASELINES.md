# 全链路 16 帧升级、四档异构骨干与 BLiM 官方“三同”底座（`73.13%` vs `71.40%`）正面对比报告

## 一、 实验背景与严格公平协议

围绕顶会重排论文的核心审稿关切，本报告汇总了从本地四档异构骨干到 **BLiM 官方候选池 + 官方 16 帧预提取特征 + 官方冻结 `VideoChat-Flash-Qwen2-7B_res448` 二阶段模型** 的全套受控闭环实验：

1. **终极“三同”零混杂对决（[videochat/runtime/results.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/shiyan/blim_official_pool/videochat/runtime/results.json) 与 [aligned_std/results.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/shiyan/blim_official_pool/run/aligned_std/results.json)）**：
   - 在 ActivityNet Captions 全量 `val_1`（`4,917 × 4,917`）上，严格使用 BLiM 作者公开发布的 **同一份 `InternVideo2-1B` Top-16 候选矩阵**（[official_scores.pth](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/shiyan/blim_audit/official_scores.pth)，`R@1 = 58.04%`, `R@16 = 93.39%`）、**同一份 16 帧 `448p` ActivityNet 预提取视频特征**（`ikodoh/BLiM-Data`）以及 **同一个冻结二阶段权重**（`OpenGVLab/VideoChat-Flash-Qwen2-7B_res448`），融合权重仅在独立不相交的 `500` 条开发查询（`dev`）上标定；
   - **核心结果**：本文 **`V5 + VideoChat-Flash-7B` 达到 `73.13%` R@1**（`R@5 = 89.12%`, `R@10 = 92.62%`），正面超越 **ICCV 2025 Highlight `BLiM` 原论文公布的官方零样本（`BLiM^-`）`71.40%` 达 `+1.73` 个百分点**，并在零视觉/MLLM 微调条件下逼近全参端到端微调的 `InternVideo2-6B`（`74.10%`）！
2. **跨模型家族四档异构骨干全覆盖（`150M CLIP4Clip → 1B InternVideo2 → 2B Qwen3-VL → 8B Qwen3-VL`，统一 16 帧）**：
   - 实验结果持久化于 [final_internvideo2_1b_16f_benchmark.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/outputs/internvideo2_1b_16f_benchmark/final_internvideo2_1b_16f_benchmark.json)、[final_msrvtt_backbone_ablation_1k_16f.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/outputs/msrvtt_backbone_ablation_1k_16f/final_msrvtt_backbone_ablation_1k_16f.json) 与 [final_rerank_baselines_16f.json](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/outputs/rerank_baselines_16f/final_rerank_baselines_16f.json)。

---

## 二、 终极“三同”实验：在 BLiM 官方候选池与官方 `VideoChat-Flash-7B` 底座上的正面对决

> **实验控制说明**：一阶段候选池固定为 BLiM 作者发布的 `official_scores.pth` Top-16（`R@1 = 58.04%`, `R@16 = 93.39%`，经无标签组内标准差对齐以消除原始 ITM logit 与余弦分之间的量纲差异）；反事实探针直接复用在 150M 训练分布上由 `Qwen3-VL` 奖励训练一次的 `Qwen2.5-3B GRPO` 生成器（**零针对 `VideoChat-Flash` 重训**）。

| 同一 BLiM 官方 Top-16 候选池上的方案（ActivityNet `val_1`, $n=4,917$） | 二阶段冻结 MLLM（16 帧） | 融合校准来源 | **R@1 ($\uparrow$)** | R@5 ($\uparrow$) | R@10 ($\uparrow$) | MnR ($\downarrow$) | HFR ($\downarrow$) | 关键对比结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 一阶段官方粗排 (`V0: InternVideo2-1B`) | — | — | 58.04 | 82.57 | 89.67 | 5.40 | 0.00% | 官方 Top-16 上界 `93.39%` |
| `BLiM^-` 纯候选校准似然 (`Pure CPN`) | `Qwen3-VL-8B-FP8` | `dev=500` | 56.23 | 80.19 | 89.12 | 5.59 | 28.31% | 纯似然重排较粗排倒退 `-1.81%` |
| `BLiM^-` (`QLE + CPN`, Min-Max 融合) | `Qwen3-VL-8B-FP8` | `dev=500` | 63.94 | 84.42 | 90.93 | 5.10 | 15.56% | 落后同底座 `V5` `-7.26%` (`p<0.0001`) |
| `BLiM^-` (`QLE + CPN`, 保边幅 PM 融合) | `Qwen3-VL-8B-FP8` | `dev=500` | 67.03 | 86.17 | 91.58 | 4.94 | 9.53% | 落后同底座 `V5` **`-4.17%` (`p<0.0001`)** |
| **本文 `V5 + Qwen3-VL`** | `Qwen3-VL-8B-FP8` | `dev=500` `(12, 0.15, 0.10)` | **71.20** | 88.18 | 92.13 | 4.71 | 7.18% | 较 `BLiM^- (Qwen)` **`+4.17%`** (`[+3.05, +5.31]`) |
| **本文 `V5 + VideoChat-Flash`（跨核验器直迁权重）** | **`VideoChat-Flash-Qwen2-7B_res448`** | 直接沿用 Qwen 权重 | **70.51** | 88.71 | 92.56 | 4.68 | **4.20%** | 零重标定跨架构直推即破 `70.5%` |
| **`BLiM^-`（ICCV 2025 原论文官方零样本报告值）** | **`VideoChat-Flash-Qwen2-7B_res448`** | 官方推荐 `--c 1.0 0.0 0.9 0.8` | **71.40** | — | — | — | — | 冻结底座无视觉生成头，`cpn_t2v = 0` |
| **本文 `V5 + VideoChat-Flash`（独立 `dev` 校准）** | **`VideoChat-Flash-Qwen2-7B_res448`** | `dev=500` `(8, 0.15, 0.45)` | **73.13** | **89.12** | **92.62** | **4.62** | 7.50% | **超官方零样本 `BLiM^-` `+1.73%`！较 Qwen 版 `+1.93%` (`[+0.75, +3.09]`)** |

> **源码级机理印证**：核查官方评测代码 [training_utils.py](file:///media/omnisky/11D1C4300244251B1/xlm/ChildVedio/shiyan/blim_official_pool/videochat/assets/BLiM/training_utils.py#L153-L165) 可见，在零样本模式（`--eval`, 无微调检查点）下，由于冻结 `VideoChat-Flash-7B` 不具备训练后的视觉词表生成头（`forward_visual`），`BLiM^-` 在 T2V 方向上 `cpn_t2v = 0`，退化为整段查询单向生成似然 `QLE` 与 `InternVideo2` 粗排分的加权和（`71.40%`），在多子句长段落上不可避免受到公共背景词稀释；而本文局部脆弱子句 `GRPO` 反事实多选无需任何视觉/MLLM 微调即可将判别力集中于唯一争议事件，在同一候选池、同一 `448p` 16 帧特征与同一 `VideoChat-Flash-7B` 权重上取得 **`73.13%`**（净纠正 `956 - 214 = +742` 条查询，`+15.09` 个百分点）。

---

## 三、 本地四档异构检索骨干（`150M / 1B / 2B / 8B`，统一 16 帧，`Qwen3-VL-8B` 核验）受控矩阵

### 3.1 ActivityNet Captions 全量 `val_1`（`4,917 × 4,917`，16 帧）

| 一阶段骨干（16 帧） | 粗排 `V0` (`R@16` 上界) | 纯二元 `HFR` ($\downarrow$) | `LamRA-Listwise` (PM) | `BLiM^-` (MM / PM) | `LamRA-Pointwise` (PM) | **本文 `V5` (PM)** | **本文 `V5 + CPN`** | `V5` 较 `BLiM^-` (PM) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`150M` (`CLIP4Clip-B/32`)** | 30.45 (`77.45%`) | 14.30% | — | — | 57.41 | **60.32** | — | — |
| **`1B` (`InternVideo2-1B` 双塔)** | 43.01 (`88.49%`) | 16.03% | 50.29 | 59.67 / 60.63 | 62.94 | **66.93** | **67.83** | **`+6.30%` (`p < 0.0001`)** |
| **`1B` (`BLiM` 官方候选池)** | 58.04 (`93.39%`) | 18.47% | — | 63.94 / 67.03 | — | **71.20** (`VideoChat`: **73.13**) | — | **`+4.17%` (`p < 0.0001`)** |
| **`2B` (`Qwen3-VL-Emb-2B`)** | 53.33 (`93.25%`) | 16.70% | — | 63.07 / 64.37 | 66.20 | **69.33** | **69.49** | **`+4.96%` (`p < 0.0001`)** |
| **`8B` (`Qwen3-VL-Emb-8B`)** | 60.08 (`95.40%`) | 18.21% | 61.20 | 65.49 / 66.91 | 68.60 | **69.66** | **70.14** | **`+2.75%` (`p < 0.0001`)** |

### 3.2 MSR-VTT 标准集 `1K-A`（`1,000 × 1,000`，统一 16 帧）

| 一阶段骨干（16 帧） | 粗排 `V0` (`R@16` 上界) | `BLiM^-` 纯 `HFR` ($\downarrow$) | `LamRA-Listwise` (PM) | `BLiM^-` (MM / PM) | `LamRA-Pointwise` (PM) | **本文 `V5` (校准 / PM)** | **本文 `V5 + CPN`** | `V5` 较 `BLiM^-` (PM) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`150M` (`CLIP4Clip-B/32`)** | 40.10 (`82.80%`) | 35.16% | — | 46.90 / 48.10 | 52.20 | **55.00 / 54.80** | 54.90 | **`+6.70%` (`p < 0.0001`)** |
| **`1B` (`InternVideo2-1B`)** | 46.00 (`83.40%`) | 35.43% | 49.10 | 49.50 / 51.90 | 53.60 | **56.20 / 55.70** | 55.70 | **`+3.80%` (`p = 0.0002`)** |
| **`2B` (`Qwen3-VL-Emb-2B`)** | 52.70 (`88.60%`) | 36.62% | 53.90 | 54.30 / 54.80 | 56.40 | 57.00 / **57.70** | **58.50** | **`+2.90%` (`p = 0.0044`)** |
| **`8B` (`Qwen3-VL-Emb-8B`)** | 57.60 (`90.50%`) | 37.85% | 57.80 | 56.70 / 57.40 | 57.60 | 58.20 / **58.70** | **59.10** | **`+1.30%` (MM `+2.00%`, `p=0.034`)** |

---

## 四、 预热在线服务吞吐量与延迟正面对比（ActivityNet 8B，固定 128 查询，独立 vLLM 实例）

| 在线重排策略（统一 16 帧底座） | 平均请求/查询 | 在线吞吐量 (q/s $\uparrow$) | 单查询均摊耗时 (s $\downarrow$) | P95 批响应 (s $\downarrow$) | 全集 `val_1` R@1 ($\uparrow$) | 效率—精度综合结论 |
|---|---:|---:|---:|---:|---:|---|
| `BLiM^-` (`QLE + CPN`, ICCV'25) | 17.00 | 0.449 | 2.23 | 275.58 | 65.49 / 66.91 | 全序列 `prompt_logprobs` 投影开销重，无路由 |
| `LamRA-Listwise` (CVPR'25, 7 步滑窗) | 7.00 | 0.845 | 1.18 | 146.85 | 51.41 / 61.20 | 多视频串行滑窗无法复用单视频前缀缓存，且精度最低 |
| 本文全量核验 (`V5`) | 48.00 | 0.226 | 4.43 | 544.71 | **69.66** | 离线/高精模式最高精度（`+CPN` 达 **70.14%**） |
| **本文校准路由 (`LoRA-JEV`, 5 calls)** | **4.98** | **1.717** | **0.58** | **70.11** | **67.52** | **比 `BLiM^-` 快 `3.83×` 且高 `+0.61% ~ +2.03%`；比 `LamRA-Listwise` 快 `2.03×` 且高 `+6.32%`！** |
