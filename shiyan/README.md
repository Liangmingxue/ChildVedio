# 补充消融实验

从仓库根目录运行。原始代码、训练权重、数据集和历史输出均作为只读输入。新生成的记录及缓存位于本目录。

```bash
python -B shiyan/component_report.py
python -B shiyan/msrvtt.py
bash shiyan/run.sh activitynet.py
```

- `components.json` 汇总三档骨干的 V4−V3 配对 R@1 差值与 95% bootstrap 区间。150M 从逐查询缓存重算，2B 和 8B 读取 Stage 18 保存的配对统计。另列同一路由开启和关闭 NP 门控的调用数、纠正数及误伤数。
- `routing_8b.json` 重建 ActivityNet 8B 的冻结路由，逐预算核对原始报告。保持 Accept、Light、Deep 数量不变时，随机分配的期望 R@1 可以精确求出：将三种动作各自的全量命中率按动作占比加权。随机置换区间描述固定测试集上的分配波动。调用数采用原 Stage 18 的 0/5/32 预算计价。
- `clause_8b.json` 比较 JEV 选句与最小粗排分差选句。规则对每个子句计算首位候选相对第 2–5 位最强候选的相似度差，选差值最小的子句。两组使用同一冻结 GRPO 策略、同一查询预测的脆弱类型、生成设置、Top-16 候选、核验器和 dev 融合系数。生成相同数量候选编辑，过滤后有效反事实数量可以不同。统计覆盖所有查询。缓存命中复用旧记录，缺失部分实时生成与核验。
- `msrvtt.json` 在 MSR-VTT 1K-A 上重放该数据集已有的路由和全量 prompt 核验分支。按单查询三个动作的实际调用成本分层，层内固定动作数量，对比分差分配和随机分配。分层使用离线已知的空反事实回退成本，这一比较只衡量分配效果。另附已有 D3 固定路由下同一 3B 生成器训练前后的结果。MSR-VTT 使用本数据集已有路由权重与文本方案，没有复用 ActivityNet 的子句适配器。

## 核对口径

8B 的旧结果只保存了路由汇总。本次重算的 5 次预算分到了 4,917 个 Light，旧报告在同一预算分到了 1,367 个 Accept、3,297 个 Light 和 253 个 Deep。因此 `routing_8b.json` 的同数量分差对照与随机对照均以本次重放为准。`historical_budget.py` 单独按旧报告的动作数量计算随机分配的数学期望。该脚本采用原报告的全 Accept 和全 Deep 命中率，以及本次重放的全 Light 命中率。旧报告缺少逐查询动作，不能据此构造旧路由对分差路由的逐查询配对置信区间。

`fusion.py` 读取本次冻结的逐查询数据，同一组 dev 系数下分别移除 Yes/No 或 GRPO 信号。全信号重放比原报告多命中 1 条，消融差值均在本次重放内部计算。运行 `bash shiyan/run.sh fusion.py` 和 `python -B shiyan/historical_budget.py` 可生成对应 JSON。

新核验使用项目配置的 16 帧、最长边 336 像素。`verify_inputs.py` 从历史缓存抽取 16 个不同视频的非饱和 Yes/No 打分，在同一模型上复核输入。16 帧的平均绝对 log-odds 偏差为 0.56，测试的单帧设置至少为 6.81。该抽查没有复现逐分数完全一致。

`bash shiyan/run.sh margin_control.py` 按旧报告的动作数，将 Deep 分给分差最小的查询，Light 分给后续查询，Accept 分给其余查询。它与旧报告的 JEV 比较具有相同的动作数和预算；逐查询动作结局来自本次重放。
