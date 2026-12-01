已经成功访问你的 GitHub 仓库：[Liangmingxue/ChildVedio](https://github.com/Liangmingxue/ChildVedio?utm_source=chatgpt.com)，默认分支为 `main`，并且读取了 `fanganD` 的 JEV 训练源码、LoRA 配置、训练日志、实验结果以及论文引言。

**目前我的初步判断是：你的 JEV 效果不好，不单纯是 LoRA 超参数没有调好。更值得怀疑的是训练目标、证据输入、路由决策与最终检索目标之间的匹配关系。**

而且，从已经保存的实验结果来看，LoRA 并没有完全训练失败。真正的问题是训练损失的下降没有转化为检索性能的提升，风险控制阶段反而进一步损害了检索性能。

# **一、整个项目的研究定位**

你目前做的是 **Text-to-Video Retrieval（TVR，文本到视频检索）**，具体是基于 VLM 智能体的二阶段检索与风险可控重排序，而不是重新训练一个视频检索双编码器。

根据仓库中的 [README.md](https://github.com/Liangmingxue/ChildVedio/blob/main/README.md?utm_source=chatgpt.com) 和 [论文引言](https://github.com/Liangmingxue/ChildVedio/blob/main/%E5%BC%95%E8%A8%80.md?utm_source=chatgpt.com)，你的核心研究问题是：

- **什么时候应该相信粗排模型？**
- **什么时候应该调用 VLM 进一步验证？**
- **如何利用反事实验证区分高度相似的候选视频？**
- **如何减少 VLM 重排序造成的有害翻转，同时控制推理成本？**

这几个问题具备统一的研究逻辑。对于 ESWA 投稿而言，你需要证明的是整个智能决策框架的有效性，而不只是证明使用 LoRA 微调 Qwen 可以提高 R\@1。

## **1. 项目目录与各阶段的作用**

| 目录或文件                                                                                                                                 | 主要功能                            | 当前定位       |
| ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ---------- |
| [`cvr/`](https://github.com/Liangmingxue/ChildVedio/tree/main/cvr?utm_source=chatgpt.com)                                             | 路由、反事实生成、VLM 验证、校准、GRPO         | 基础方法库      |
| [`scripts/`](https://github.com/Liangmingxue/ChildVedio/tree/main/scripts?utm_source=chatgpt.com)                                     | 数据准备、粗排、训练、推理、评估                | 原始实验流程     |
| [`outputs/stage0...`](https://github.com/Liangmingxue/ChildVedio/tree/main/outputs/stage0_clip4clip_qwen3vl8b?utm_source=chatgpt.com) | VLM 有害翻转现象验证                    | 论文研究动机     |
| [`outputs/stage1...`](https://github.com/Liangmingxue/ChildVedio/tree/main/outputs/stage1_clip4clip_qwen3vl8b?utm_source=chatgpt.com) | 反事实强制多选验证                       | 方法二        |
| [`outputs/stage2...`](https://github.com/Liangmingxue/ChildVedio/tree/main/outputs/stage2_clip4clip_qwen3vl8b?utm_source=chatgpt.com) | 原始 JEV 路由训练与评估                  | 方法一早期版本    |
| [`方案c/`](https://github.com/Liangmingxue/ChildVedio/tree/main/%E6%96%B9%E6%A1%88c?utm_source=chatgpt.com)                             | 数据与模型诊断                         | 排查实验       |
| [`fanganC/`](https://github.com/Liangmingxue/ChildVedio/tree/main/fanganC?utm_source=chatgpt.com)                                     | 候选视频证据、PointerHead、GRU、JEV LoRA | 方法一改进版     |
| [`fanganD/`](https://github.com/Liangmingxue/ChildVedio/tree/main/fanganD?utm_source=chatgpt.com)                                     | 证据条件化级联路由、列表级融合、LoRA            | 当前最新实验     |
| `引言.md`                                                                                                                               | ESWA 论文引言                       | 尚需根据最终方法更新 |

## **2. 当前项目的整体架构**

依据 fanganD 当前源码整理的整体框架。橙色为当前需要重点诊断的 LoRA 与风险控制环节。

# **二、JEV LoRA 到底训练得怎么样？**

我重点查看了 2026 年 11 月 22 日的实验：

`fanganD/runs/jev-20261122-153820/`

这里有一个非常关键的现象。

## **1. 最新真实实验结果**

| 模型             | 原始 R\@1  | CRC 后 R\@1 | VLM 调用次数 | CRC 后误伤数 |
| -------------- | -------- | ---------- | -------- | -------- |
| CLIP4Clip      | 39.6     | —          | 0        | —        |
| 分差路由基线         | 50.6     | —          | 27,824   | 24       |
| D0：列表级融合       | **53.1** | **50.1**   | 27,800   | 9        |
| D2：冻结 Qwen     | **53.1** | 49.2       | 27,816   | 11       |
| D3：Qwen + LoRA | **53.1** | 48.9       | 27,800   | 10       |

CRC 前

CRC 后

D0 · 无 Qwen

53.1

50.1

D2 · 冻结 Qwen

53.1

49.2

D3 · LoRA

53.1

48.9

MSR-VTT 1K-A，R\@1（%）。数据来自 fanganD 的实际 results.json。

数据来源：[最新 results.json](https://github.com/Liangmingxue/ChildVedio/blob/main/fanganD/runs/jev-20261122-153820/results.json?utm_source=chatgpt.com)

这说明三个问题：

- 不加 Qwen 的 D0 已经能够达到 53.1。
- 增加冻结 Qwen 和 LoRA 后，原始 R\@1 均没有提高。
- D3 经 CRC 后相对 D0 下降 1.2 个百分点，配对 bootstrap 的 95% CI 为 [-2.2, -0.3]。

因此，**LoRA 的增益尚未成立，而 CRC 后的性能退化已经有统计证据。**

## **2. LoRA 的训练损失实际上是下降的**

1.2951.331.3651.41.435D2-0.5D2-1.0D2-1.5D2-2.0D3-0.5D3-1.0D3-1.5D3-2.0

| 参数                  | 当前配置             |
| ------------------- | ---------------- |
| 基础模型                | Qwen3-4B         |
| LoRA Rank           | 8                |
| LoRA Alpha          | 16               |
| LoRA Dropout        | 0.05             |
| LoRA 学习率            | 5e-6             |
| Head 学习率            | 1e-4             |
| Batch size          | 8                |
| 冻结主干训练              | 2 epochs         |
| LoRA 联合训练           | 2 epochs         |
| Train / Dev / Calib | 8123 / 285 / 592 |
| Test                | 1000             |

来源：[训练日志](https://github.com/Liangmingxue/ChildVedio/blob/main/fanganD/runs/jev-20261122-153820.log?utm_source=chatgpt.com)及 [adapter_config.json](https://github.com/Liangmingxue/ChildVedio/blob/main/fanganD/runs/jev-20261122-153820/D3_adapter/adapter_config.json?utm_source=chatgpt.com)。

从训练曲线和源码看，没有出现明显的损失发散、NaN 或训练中断。学习率、Rank 和预热策略也没有明显不合理之处。不过，当前没有梯度范数、LoRA 参数更新量等诊断数据，暂时不能完全排除梯度传递或有效更新不足的问题。

我认为现在继续盲目调整 Rank、学习率、Epoch，不是最有价值的操作。

# **三、我在源码中发现的核心问题**

重点文件是 [`fanganD/evidence_jev.py`](https://github.com/Liangmingxue/ChildVedio/blob/main/fanganD/evidence_jev.py?utm_source=chatgpt.com)。这个文件直接决定 D0、D2、D3 的训练与评估。

## **问题一：当前 D3 实际上已经弱化了 JEV 的核心机制**

严重程度：高。

在第 18–21 行，Qwen 的输入是：

```
def evidence(row):    coarse = ' '.join(f'{v:.2f}' for v in row['scores'])    light = ' '.join(f'{v:.3f}' for v in row['light_scores'])    return f"Query: {row['text']}\nCandidates in retrieval order: {coarse}\nYes probabilities for the first five: {light}\nDecide whether to escalate and which candidate to trust."
```

也就是说，当前 Qwen3-4B 接收到的实际信息只有：

- 自然语言查询；
- 16 个候选视频的粗排分数；
- 前 5 个候选视频的 Yes 概率；
- 一条决策指令。

它没有接收到候选视频的视觉特征、时序特征、候选视频描述，以及具体的反事实验证证据。

随后在第 92–94 行，你直接提取最后一个有效 token 的隐藏状态：

```
states = model.get_base_model().model(    **batch, use_cache=False).last_hidden_statereturn states[    torch.arange(len(ids), device='cuda'),    pos.masked_fill(        batch.attention_mask == 0, -1    ).max(1).values]
```

这与原始 [`cvr/router.py`](https://github.com/Liangmingxue/ChildVedio/blob/main/cvr/router.py?utm_source=chatgpt.com) 中通过 `JevFormatter`、`field_states` 和 `field_logits` 提取不同决策字段的方式存在明显区别。

**fanganC 的证据输入**

具有候选视觉证据，但原始盲路由存在性能瓶颈。

**fanganD 的 Qwen 输入**

Qwen 缺少直接的候选视觉证据。

D0 的数值融合器本身已经可以使用粗排分数和 Yes 概率。D3 给 Qwen 的数值信息与 D0 存在大量重叠，主要新增信息是查询语义。

**这使得 LoRA 很难提供足够的互补信息。** 它可能学会某些查询类型更难验证，但未必能判断具体哪个视频更正确。

## **问题二：ResidualPointer 并不是真正的候选级语义 Pointer**

严重程度：高。

第 24–39 行定义了当前的预测头：

```
self.context = nn.Sequential(    nn.LayerNorm(hidden),    nn.Linear(hidden, 32),    nn.Tanh())self.pointer = nn.Linear(32, 2 * dims)self.upgrade = nn.Linear(32, 1)
```

实际打分是：

```
offsets = self.pointer(h).reshape(len(h), 2, -1)scores = initial + (x * offsets[:, :, None]).sum(-1)
```

其数学本质是：

\\[ s\_{ij}^{(a)} = s\_{ij,\mathrm{D0}}^{(a)} + \boldsymbol{w}\_{i}^{(a)\top} \boldsymbol{x}\_{ij}^{(a)} \\]

其中：

| 符号                               | 含义              |
| -------------------------------- | --------------- |
| \\(i\\)                          | 查询编号            |
| \\(j\\)                          | 候选视频编号          |
| \\(a\\)                          | Light 或 Deep 路径 |
| \\(\boldsymbol{x}\_{ij}^{(a)}\\) | 23 维候选数值特征      |
| \\(\boldsymbol{w}\_{i}^{(a)}\\)  | Qwen 隐状态生成的动态权重 |

因此当前模型本质上是一个**查询条件化的动态残差融合器**。

它能够根据查询调整数值特征的权重，却没有显式建立查询语义与各个候选视频内容之间的对应关系。

这个设计不是无效，但它和你想要的 JEV 候选证据决策机制存在差距。

## **问题三：升级头学习的是 D0 的历史决策收益**

严重程度：高。

源码第 101–107 行：

```
winner = raw.argmax(-1) == gt[:, None]utility = torch.tensor(    winner[:, 1].astype(float) - winner[:, 0],    device='cuda',    dtype=torch.float32)
```

你的升级监督来自固定的 D0 模型。

这相当于：

\\[ u_i^{\*} = \mathbb{1}[\pi\_{i,\mathrm{D0}}^{D}=y_i] - \mathbb{1}[\pi\_{i,\mathrm{D0}}^{L}=y_i] \\]

| Light 结果 | Deep 结果 | 升级监督 |
| -------- | ------- | ---- |
| 错误       | 正确      | +1   |
| 正确       | 正确      | 0    |
| 错误       | 错误      | 0    |
| 正确       | 错误      | −1   |

这种标签定义作为固定教师监督是合理的。

但是，D2 和 D3 的融合头在训练过程中不断改变，升级目标仍然固定在 D0 的排序结果上。

也就是说，升级头预测的是：

> D0 使用 Deep 相对于 Light 能获得多少收益？

而你最终需要的是：

> 当前训练完成的模型使用 Deep 相对于 Light 能获得多少收益？

两者不一定相同。

另外，当前损失仅有：

```
return ce + F.mse_loss(gate, utility[ids])
```

即：

\\[ \mathcal L = \mathcal L\_{\mathrm{listwise}} + \mathcal L\_{\mathrm{MSE}} \\]

但测试阶段的升级决策采用的是预算约束下的全局优先级排序。

这就产生了训练和推理目标的不一致：

- 训练时最小化升级收益预测误差。
- 推理时需要准确选择预算范围内最值得升级的查询。
- 两者不是等价的优化目标。

我更倾向于引入收益与风险的独立预测，以及针对预算分配的排序损失，而不是继续单独依赖 MSE。

## **问题四：CRC 是目前最直接的性能损失来源**

严重程度：很高。

当前代码第 153–159 行：

```
ranks, conf, *_ = routed(    cal, scores[cal], gates[cal])good = original[cal] == 1tau = crc_threshold(    conf[good],    ranks[good] != 1,    stage.router.alpha)final = np.where(    conf >= tau,    ranks,    original[ids])
```

你的模型以融合后 Top-1 和 Top-2 的 softmax 概率差作为置信度，并根据阈值决定是否退回原始粗排。

D0 阈值

# **0.1832**

R\@1 −3.0 pp

D2 阈值

# **0.2763**

R\@1 −3.9 pp

D3 阈值

# **0.2884**

R\@1 −4.2 pp

当前风险控制逻辑会同时拦截有害翻转和一部分有益翻转。

最大的机制问题是：**排序置信度不等于翻转风险。**

模型对新 Top-1 很有信心，不代表替换原 Top-1 一定是正确的。反过来，模型对新 Top-1 的置信度不够高，也不意味着应该恢复粗排。

而且，不同模型的 logits 尺度可能不同，softmax 概率差会随尺度变化。

你应该显式预测：

\\[ P\_{\mathrm{fix}} = P(\text{粗排错误且新排序正确}\mid e) \\]

\\[ P\_{\mathrm{harm}} = P(\text{粗排正确且新排序错误}\mid e) \\]

再结合校准后的收益与风险进行决策。

另外，当前 CRC 使用粗排原本正确的校准样本来控制误伤，这与论文引言里所描述的 *missed top-1 corrections*（遗漏有益纠正）不是同一个风险定义。论文必须与实际实现统一。由于现在还是按整个查询集合分配预算，也需要进一步检查 CRC 理论所要求的可交换性条件，不能直接宣称已有严格风险保证。

## **问题五：当前消融实验不能独立证明 LoRA 的贡献**

`fanganD/README.md` 设计了五组实验，但实际源码只实现了其中三组，而且 D2、D3 的实现与原计划并不完全一致。

| 实验 | 原计划           | 实际状态 |
| -- | ------------- | ---- |
| D0 | 数值融合 + 置信度级联  | 已完成  |
| D1 | 数值融合 + 学习升级头  | 缺失   |
| D2 | 加入冻结 Qwen 隐状态 | 已完成  |
| D3 | 加入 LoRA 微调    | 已完成  |
| D4 | 加入候选视频与时序特征   | 缺失   |

还存在一个对照公平性的问题：D3 是接着 D2 的最佳预测头继续训练，同时更新 LoRA 与预测头。

因此，D3 相比 D2 同时增加了训练步数和可训练参数。即使将来 D3 提高，也不能直接将全部收益归因于 LoRA。

至少应该增加一个 D2-Extended，即冻结 Qwen 但继续训练相同的额外步数。

# **四、为什么你前面的 fanganC 也一直训练不好？**

我读取了 [`fanganC` 全量对齐实验结果](https://github.com/Liangmingxue/ChildVedio/blob/main/fanganC/runs/aligned-full-20261122/results.json?utm_source=chatgpt.com)。

| 方法            | R\@1     | 有害翻转数  | VLM 调用 |
| ------------- | -------- | ------ | ------ |
| 分差基线          | **50.6** | 24     | 27,824 |
| JEV Text-only | 50.1     | **23** | 27,824 |
| JEV Candidate | 49.2     | 27     | 27,824 |

但是，`fanganD/README.md` 记录的不同预算实验还有一个非常重要的现象：

分差基线JEV Text-onlyJEV Candidate

4044485210%20%30%40%50%60%70%80%87.6%

横轴为 Deep 查询比例，纵轴为 R\@1。这组实验按查询比例比较，不严格区分每条查询的调用成本。

可以看到，在 Deep 比例较低的时候，JEV 路由器确实有一定优势。

但当 Deep 覆盖比例达到 87.6% 时，绝大部分查询都已经接受了深度验证，路由器的收益空间就变得非常小。

根据仓库中已有的诊断，在原分差策略下：

- 124 条直接采纳粗排的查询，没有任何一条能够被 Deep 纠正。
- 876 条 Deep 查询中，134 条能够被纠正，24 条会被误伤。
- 路由器在 Deep 集合上预测误伤的 AUC 只有约 0.635。

因此，原来的盲路由需要从大量 Deep 查询中准确找出极少数误伤样本。

这是一个难度很高、正负样本严重不平衡的决策问题。

**fanganC 的性能瓶颈和 fanganD 的性能瓶颈实际上不完全相同。**

前者主要受到盲路由和高预算工作点的限制；后者主要受到新增信息不足、升级监督不匹配和风险门控的限制。

# **五、从 ESWA 投稿角度来看，你目前哪部分最有价值？**

我认为你的方法二，比现阶段的方法一更加扎实。

## **方法二：反事实强制多选验证**

我读取了 [`Stage 1 实验结果`](https://github.com/Liangmingxue/ChildVedio/blob/main/outputs/stage1_clip4clip_qwen3vl8b/cf_zeroshot/test_k16_metrics.json?utm_source=chatgpt.com)。

500 条查询，同一 Top-16 候选集，融合权重均为 0.7。

| 方法                           | R\@1 ↑   | R\@5 ↑   | R\@10 ↑  | HFR ↓     |
| ---------------------------- | -------- | -------- | -------- | --------- |
| CLIP4Clip                    | 38.8     | 64.4     | 76.4     | —         |
| Yes/No                       | 45.4     | 67.0     | 77.8     | 7.22%     |
| Independent Delta            | 44.4     | 65.4     | 76.8     | 9.79%     |
| Counterfactual Forced-choice | **51.0** | **70.8** | **79.6** | **3.61%** |

反事实验证相对 Yes/No

# **+5.6 pp**

R\@1 提升

有害翻转数量

# **14 → 7**

减少一半

这一组结果具有比较清晰的研究逻辑：将普通相关性判断转换为细粒度语义约束之间的竞争，能够改善检索效果，并降低有害翻转。

不过，Forced-choice 平均调用 31.648 次 VLM，Yes/No 为 16 次，因此还必须增加等调用预算的对照，以排除额外计算带来的收益。

## **方法一：证据条件化的风险路由**

目前 `fanganD` 中最有价值的不是 LoRA，而是先进行轻量验证，再决定是否进行深度验证的级联策略。

50.4%51.2%52%52.8%53.6%513212936.792

来源：fanganD README 中的种子 0 预算实验，尚需独立复核。

相比分差基线的 27.824 次调用、50.6% R\@1，仅用 5 次 Light 调用加学习融合就达到 50.8%。

这项结果甚至比强行证明 LoRA 有效更值得研究，因为它同时涉及检索准确性和系统计算成本。

# **六、建议下一版 JEV 如何设计**

我建议保留 JEV 思路，但不要继续沿着当前的 Last-token + ResidualPointer 简单扩大 LoRA 的参数规模。

可以设计一个独立的 `fanganE` 实验，暂定研究方向为：

**Evidence-Conditioned Risk-Aware Routing**

证据条件化的风险感知路由。

建议的新结构，尚未实现或验证。

相比当前实现，主要修改如下：

| 模块   | 当前 D3          | 建议的新版本        |
| ---- | -------------- | ------------- |
| 输入   | 文本、粗排分数、Yes 概率 | 增加候选视频及时序特征   |
| 语义表示 | 最后一个 token     | 候选条件化的语义交互    |
| 候选打分 | 动态数值残差         | 语义与证据联合打分     |
| 升级监督 | 固定 D0 收益       | 交叉拟合生成的路径收益   |
| 风险预测 | softmax 分差     | 独立有害翻转预测      |
| 路由损失 | MSE            | 条件分类与预算排序损失   |
| 校准   | 最终置信度阈值        | 收益与风险分别校准     |
| 模型选择 | Dev Loss       | 开发集预算约束下的综合性能 |

新的升级价值可以写成：

\\[ U_i = P\_{\mathrm{fix},i} -\lambda_h P\_{\mathrm{harm},i} \\]

如果不同查询的验证成本不同，可以进一步考虑：

\\[ G_i = \frac{U_i}{C_i} \\]

这里的 \\(C_i\\) 必须是在作出升级决策时能够获得或合理估计的成本，而不是直接使用事后才知道的验证信息。

这样，LoRA 才有明确的研究任务：利用查询语义与候选内容预测验证的实际收益和风险。

# **七、下一步实验的优先级**

我不建议立即开始完整的新模型训练。应当先把当前 LoRA 无增益的原因定位清楚，再决定是否需要重构。

| 优先级 | 实验                            | 是否需要 GPU | 目的            |
| --- | ----------------------------- | -------- | ------------- |
| P0  | D0/D2/D3 原始输出逐查询对比            | 否，若缓存完整  | 检查正确样本是否发生交换  |
| P0  | CRC 风险—覆盖率曲线                  | 否，若缓存完整  | 定位风险门控造成的损失   |
| P0  | LoRA 参数更新及梯度检查                | 是        | 排除实际训练失效      |
| P1  | D1 纯数值学习升级头                   | 否        | 验证是否需要 Qwen   |
| P1  | D2-Extended 等步数对照             | 可使用缓存特征  | 独立评估 LoRA 的作用 |
| P1  | Query Shuffle / Query Removal | 可使用缓存特征  | 验证语义信息是否有效    |
| P2  | 候选视频证据交互                      | 是        | 增强 JEV 的有效输入  |
| P2  | 收益与风险双头                       | 是        | 重构决策监督        |
| P3  | 在线部署及跨数据集实验                   | 是        | 完善 ESWA 实验体系  |

此外，当前 MSR-VTT 测试集已经被用于多轮架构比较。后续最好增加新的独立测试集，避免反复根据同一个测试集结果设计方法。

仓库里的 `fanganD/README.md` 还描述了 `analyze_headroom.py` 和 `fusion_cascade.py`，但我在当前 GitHub 目录树中没有找到这两个脚本，后续也需要补齐，以确保实验可以复现。

# **八、对你当前项目的最终判断**

| 研究内容        | 当前评价         |
| ----------- | ------------ |
| 有害翻转现象与研究动机 | 有实验支撑        |
| 反事实强制多选验证   | 有较好的初步结果     |
| 原始 JEV 盲路由  | 存在明显的预算瓶颈    |
| 证据条件化级联     | 值得继续研究       |
| 列表级学习融合     | 已表现出有效性      |
| JEV LoRA 微调 | 尚未证明额外贡献     |
| CRC 风险控制    | 需要重新设计和验证    |
| GRPO/DAPO   | 尚未核实完整有效性    |
| ESWA 投稿准备   | 仍需完善方法一及实验体系 |

**我不建议你放弃文本视频检索这个项目，也不建议现在就放弃 JEV。**

但是，你目前需要解决的研究问题已经不是简单的“如何将 LoRA 训练好”，而是：

> 如何让路由模型充分利用查询语义、候选视频内容和轻量验证证据，准确估计进一步验证的收益与风险，并在有限预算下提高文本视频检索性能？

只有这个问题解决了，LoRA 才可能成为论文中真正有意义的组成部分。

本次完成的是仓库整体结构审查、关键源码静态分析以及已有实验结果核对，没有修改任何 GitHub 文件，也没有启动 GPU 训练。