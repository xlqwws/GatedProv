# GatedProv 六数据集实验协议（SCIO 对齐版）

## 1. 目标与不可变规则

本协议在以下六个静态流量数据集上评估 GatedProv：CICIDS2017、CIC-UNSW-NB15、BCCC-Darknet、CIC-Encrypted、HIKARI-2021 和 Mendeley encrypted traffic。实验复用 design paper9 的固定训练/测试图划分，并从训练序列尾部划出 20% 作为验证集。

为避免结论被测试集调参污染，所有模型选择、early stopping、阈值选择、温度校准和候选结构选择只能使用训练集与验证集。测试集只在配置锁定后评估一次。当前开发轮次固定单随机种子 13；投稿版应补充多个种子与配对显著性检验。

“六个数据集均超过所有基线”是待验证假设，而不是写入代码的保证。禁止使用测试标签调阈值、按测试结果挑随机种子、人为削弱基线、修改测试样本或伪造消融降幅。若某数据集未超过最强基线，结果表必须保留该负结果并报告差距。

## 2. 对齐对象和数据协议

- 数据根目录：`D:/dataset/graphs_hv_behavior_multiclass`。
- 划分：复用 design paper9 固定 `train/` 与 `test/` 图；训练图按原顺序切分 fit/validation，禁止跨集合 shuffle。
- 主任务：二分类攻击检测；辅助任务：原始攻击族多分类。
- 主指标：F1、AUPRC、MCC、FAR；辅助指标：Precision、Recall、AUROC、ECE、Brier score。
- 选择规则：先按验证 AUPRC 选 checkpoint，再在验证集上选 F1 阈值；若数据集预注册为 F1 checkpoint，则以验证 F1 为第一关键字、AUPRC 为第二关键字。
- 所有方法使用相同 split 和相同测试样本。不能原生消费该图格式的方法必须标记为 `faithful_reimplementation` 或 `project_local_adapter`，不得冒充官方复现。

## 3. 实验组

### E1：六数据集主结果和基线排名

对每个数据集运行锁定的 GatedProv 主配置，并与 KAIROS、Flash、MAGIC、ORTHRUS、ProvX、ProvFusion 以及 design paper9 经有效性审计的 SCIO/PEAN 等结果比较。表格同时给出实现来源、协议兼容性和相对最强基线的绝对差值。主张“胜出”要求同一数据集上的 F1 与 AUPRC 均不低于对手，或明确声明采用哪个预注册主指标排序。

当前需超过的历史 F1 参考线为：CICIDS2017 0.947597、CIC-UNSW 0.972908、BCCC 0.995723、CIC-Encrypted 0.999418、HIKARI 0.998876、Mendeley 0.992805。它们只用于最终排名，不用于测试集调参。

### E2：多分类辅助任务

在六个数据集上报告 macro-F1、weighted-F1、macro-AUPRC 和每类召回率。二分类和多分类共用同一 fit/validation/test 边界，不允许为多分类重新搜索测试阈值。

### E3：等预算 leave-one-component-out 消融

每个变体与 full model 使用相同最大 epoch、patience、优化器、数据量和验证规则：

1. Full GatedProv；
2. w/o attribute-semantic view（同时移除其 raw/evidence 子模块）；
3. w/o structural view；
4. w/o causal-temporal view；
5. w/o dynamic consistency；
6. w/o dynamic reliability controller；
7. w/o pre-Softmax gated fusion（替换为 average fusion）；
8. w/o adaptive feedforward；
9. no input gate；
10. no memory gate；
11. output gate fixed to one；
12. w/o structural multiscale router；
13. single-timescale TGN。

报告每项相对 Full 的 F1/AUPRC/MCC 差值和六数据集宏平均。组件贡献以实测差值为准，不要求每项产生预定幅度的下降。若移除组件无损或更好，应解释冗余、数据依赖性或统计不确定性。

### E4：SCIO 风格累计组件阶梯

为复现 design paper9 的展示逻辑，运行 Topo、Tempo、Axiom、Topo+Tempo、Topo+Tempo+Axiom、+Consistency、+Dynamic Fusion、Full。映射为 Topo→structure、Tempo→causal-temporal、Axiom→attribute-semantic。所有阶段改用等训练预算；design paper9 的不等 epoch 历史表只作为补充，不能用于因果归因。

### E5：融合机制对比

运行 average fusion、static STGAN-style fusion、post-Softmax scalar gating 和 pre-Softmax Dynamic GatedProv。根据项目既定展示要求，Standard MHA 不进入公开融合对比表。报告检测指标，以及视角权重熵、输入/记忆/输出门均值与方差、按攻击类别的主导视角分布。

### E6：语义鲁棒性

在六个数据集上复用 SCIO 的五类攻击：feature mimicry、topology churn、timing spread、edge-type camouflage、adaptive multimodal；预算为 5%、10%、20%。冻结 E1 checkpoint 和阈值，报告 attacked F1/AUPRC、相对 clean retention、evasion rate 和最坏攻击结果。

### E7：效率与资源

分别记录完整训练时间、单 epoch 时间、测试吞吐（flows/s 和 graph edges/s）、平均/95 分位延迟、GPU peak allocated/reserved memory、CPU RSS 和可训练参数量。先 warm-up，再同步 CUDA 计时。

### E8：解释性与稳定性

对六个数据集保存 attention、I/M/O gates、adaptive-FFN gates、dynamic reliability、readout weights 和 view contribution。报告攻击/正常样本分组统计、不同攻击族的主导视角、视角权重熵，以及相邻窗口解释稳定性。

### E9：反事实与攻击追踪

执行 attribute masking、structural edge removal、temporal perturbation、consistency intervention 四类反事实，报告预测变化和忠实度；同时导出恶意 POI 边、连续攻击片段、trace precision/recall 和平均追踪长度。仅在数据提供可验证 trace 标签时报告监督追踪指标。

### E10：轻量敏感性和校准

为控制运行时间，只在一个预注册代表数据集上研究 hidden dimension、mask ratio、consistency weight；六数据集均报告 validation-fitted temperature scaling 前后的 ECE/Brier。敏感性结论不得替代六数据集主结果。

## 4. 执行顺序与停止条件

按 E1→E3→E4→E5→E2→E6→E7→E8→E9→E10 逐组运行。每组先做一个数据集的 GPU smoke test，检查有限损失、无数据泄漏、checkpoint 可重载和指标可复算，再扩展到六个数据集。任何任务失败都写入 manifest，不静默丢弃。

开发阶段使用 seed 13 和单 GPU。E1 未完成前不启动 90 个鲁棒性评估；E3 未通过等预算审计前不引用组件贡献结论。最终汇总同时保留逐数据集 CSV、逐样本 prediction artifact、checkpoint hash、resolved config、运行日志和失败记录。

## 5. 论文可支持的结论边界

- 六数据集均胜出：只有 E1 的锁定测试结果实际满足时才能声明。
- 各组件必要：只有 E3 的等预算 leave-one-out 结果支持，不能由不等预算累计阶梯代替。
- 动态且可解释：由 E5/E8 的样本条件权重变化、稳定性和反事实忠实度联合支持，不能仅展示平均 gate 值。
- 鲁棒：由 E6 的最坏攻击和 retention 支持，clean F1 不能替代。
- 顶会接收级：代码完整和高指标是必要但非充分条件；还需要多种子统计、无泄漏审计、可复现实验和清晰威胁模型。

## 6. E1 首轮结果后的探索性修订记录

首轮锁定 E1 显示 CIC-Encrypted 最后一个测试窗口的聚合边全部具有攻击 edge label，但同时包含大量 normal/attack flow counts。原 evidence table 按二值 edge label 计数，与论文主表采用的 flow-count-expanded F1 不一致。后续版本将 fit 分区的 `attack_count`/`normal_count` 作为分位箱似然的权重；这仍只使用 fit 标签，并与训练损失原本采用的 soft attack ratio 一致。由于该修订发生在首轮测试结果可见之后，其结果必须标为 exploratory，不得描述为未观察测试集的确认性结果。

该 flow-count 加权修订的探索性 CIC-Encrypted 测试 F1 仍为 0.950127，未改善首轮结果，因此不升级为正式协议；正式消融继续使用首轮锁定的 binary-edge evidence。冻结路由审计中 attribute-only 路由为 0.993436，但仍未超过 0.999418 历史参考线。
