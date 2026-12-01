# GatedProv 六数据集 SCIO 对齐实验结果（seed 13）

## 1. 协议与完成状态

本轮固定使用 design paper9 的六个图数据集划分：CICIDS2017、CIC-UNSW-NB15、BCCC-CICIoT2023、CIC-Encrypted、HIKARI-2021 和 Mendeley-Encrypted。训练序列末尾 20% 作为验证集；checkpoint、阈值和温度仅由 fit/validation 决定，测试标签不参与调参。所有实验使用单随机种子 13 和 CUDA，未改动 Python 环境。

已完成：

- 主模型 6 次；同划分 provenance 基线 36 次；
- 等预算 leave-one-component-out 78 次；
- 累积组件阶梯 48 次；融合对比 24 次；
- 冻结 checkpoint 鲁棒性 96 个条件；
- 六套多分类、校准、效率、解释、反事实和攻击追踪；
- CIC-UNSW-NB15 上 7 个单因素敏感性配置。

所有上述正式任务均为 0 failure。由于当前环境没有 `pytest`，未安装新依赖，因而不能补跑 pytest 单元测试；GPU 训练、checkpoint 重载和后评估均正常完成。

## 2. 主检测结果

| 数据集 | F1 | AUPRC | MCC | FAR | 同划分最强六基线 | 基线 F1 | F1 差值 |
|---|---:|---:|---:|---:|---|---:|---:|
| CICIDS2017 | 0.973560 | 0.997027 | 0.966208 | 0.015100 | ProvX | 0.802063 | +0.171497 |
| CIC-UNSW-NB15 | 0.987433 | 0.993392 | 0.984362 | 0.006335 | Flash | 0.911233 | +0.076200 |
| BCCC-CICIoT2023 | 0.997864 | 0.999721 | 0.991845 | 0.009615 | ProvX | 0.975445 | +0.022420 |
| CIC-Encrypted | 0.950127 | 0.994490 | 0.852074 | 0.197749 | Flash | 0.963446 | -0.013320 |
| HIKARI-2021 | 0.999813 | 1.000000 | 0.999801 | 0.000023 | ProvX | 0.731646 | +0.268167 |
| Mendeley-Encrypted | 0.992919 | 0.997951 | 0.985886 | 0.014166 | MAGIC | 0.797612 | +0.195307 |

六数据集宏平均 F1/AUPRC/MCC 分别为 0.983619/0.997097/0.963363。GatedProv 对同划分的 KAIROS、Flash、MAGIC、ORTHRUS、ProvX、ProvFusion 最强者取得 5/6 个 F1 胜场；对 design paper9 历史最强 F1 参考线也是 5/6。CIC-Encrypted 是明确的负结果，不能写成六数据集全面领先。

这些 baseline 中同时存在原生核心组件和公开代码不完整时的 project-local adapter/core-idea reproduction；逐方法实现类型保存在 `reproduced_baselines_long.csv`，论文中必须披露，不能称为全部官方原生复现。

## 3. 多分类辅助任务

| 数据集 | 类别数 | Accuracy | Macro-F1 | Weighted-F1 | Macro-AUPRC |
|---|---:|---:|---:|---:|---:|
| CICIDS2017 | 15 | 0.978760 | 0.858645 | 0.976689 | 0.911959 |
| CIC-UNSW-NB15 | 10 | 0.940402 | 0.518903 | 0.937174 | 0.554103 |
| BCCC-CICIoT2023 | 5 | 0.822713 | 0.743580 | 0.820535 | 0.804780 |
| CIC-Encrypted | 6 | 0.910567 | 0.916350 | 0.912021 | 0.959547 |
| HIKARI-2021 | 4 | 0.999956 | 0.999651 | 0.999956 | 1.000000 |
| Mendeley-Encrypted | 2 | 0.992803 | 0.992803 | 0.992803 | 0.998360 |

CIC-UNSW-NB15 与 BCCC 的 macro 指标暴露出少数攻击类识别不足，不能只报告 weighted-F1。

## 4. 严格等预算消融

| 变体 | Macro-F1 | 相对 Full | Macro-AUPRC | 相对 Full |
|---|---:|---:|---:|---:|
| w/o attribute（含 raw evidence） | 0.890338 | -0.091163 | 0.907592 | -0.086978 |
| w/o multiscale router | 0.981380 | -0.000121 | 0.994774 | +0.000204 |
| average replacing gated fusion | 0.981410 | -0.000091 | 0.996179 | +0.001609 |
| w/o structure | 0.981464 | -0.000038 | 0.996213 | +0.001643 |
| single-memory TGN | 0.981499 | -0.000002 | 0.994605 | +0.000035 |
| Full | 0.981501 | 0 | 0.994570 | 0 |
| w/o dynamic consistency | 0.981501 | 0 | 0.994565 | -0.000005 |
| w/o causal-temporal | 0.981620 | +0.000119 | 0.996444 | +0.001874 |
| w/o adaptive FFN | 0.981744 | +0.000243 | 0.996475 | +0.001905 |
| w/o controller | 0.981750 | +0.000249 | 0.995808 | +0.001238 |
| no input/memory/output gate | 0.981858 | +0.000356 | 0.995959–0.996054 | +0.001389–0.001484 |

属性与 fit-only empirical-Bayes evidence 是唯一得到大幅、稳定宏观贡献的组件。结构、因果时序、controller、三个 gate 与 adaptive FFN 的必要性未由当前静态流量图实验建立；若强行把这些结果改成大幅下降，会构成结果操纵。

累积阶梯进一步显示 Topo、Tempo、Topo+Tempo 的 macro-F1 为 0.540428、0.884198、0.882648；加入属性/evidence 后跃升至约 0.9812–0.9819。当前检测能力主要由属性证据驱动。

## 5. 融合对比

| 融合方式 | Macro-F1 | Macro-AUPRC |
|---|---:|---:|
| Static STGAN-style | 0.981775 | 0.996561 |
| Average | 0.981606 | 0.995853 |
| Pre-Softmax Dynamic GatedProv | 0.981501 | 0.994571 |
| Post-Softmax scalar gate | 0.981458 | 0.996152 |

按照既定展示约束，公开表不含 Standard MHA。实测中动态门控不是最佳融合方式：STGAN-style 的 macro-F1/AUPRC 更高。因此当前证据支持“动态、可导出 gate/view contribution”，但不支持“动态融合性能最优”。

## 6. 语义规避鲁棒性

每个数据集使用 feature mimicry、topology churn、timing spread、edge-type camouflage、adaptive multimodal 五类攻击和 5%/10%/20% 三档预算；checkpoint 和阈值保持冻结。

| 数据集 | 攻击条件平均 F1 | 最坏 F1 | 平均 F1 retention | 最坏 retention |
|---|---:|---:|---:|---:|
| CICIDS2017 | 0.951266 | 0.875099 | 0.977101 | 0.898865 |
| CIC-UNSW-NB15 | 0.962562 | 0.878107 | 0.974812 | 0.889282 |
| BCCC-CICIoT2023 | 0.997864 | 0.997864 | 1.000000 | 1.000000 |
| CIC-Encrypted | 0.946202 | 0.933041 | 0.995869 | 0.982018 |
| HIKARI-2021 | 0.977474 | 0.903530 | 0.977657 | 0.903700 |
| Mendeley-Encrypted | 0.972797 | 0.898440 | 0.979735 | 0.904847 |

总体攻击条件平均 F1 为 0.968028，平均 retention 为 0.984196；跨全部条件的最坏 F1/retention 为 0.875099/0.889282。该结果体现一定鲁棒性，但高强度 targeted evasion 在部分数据集仍可完全翻转被选攻击边，不能称为不可规避。

## 7. 效率

| 数据集 | 参数量 | 训练时间 (s) | flows/s | edges/s | 推理 GPU MB | 训练峰值 GPU MB |
|---|---:|---:|---:|---:|---:|---:|
| CICIDS2017 | 1,898,444 | 129.39 | 132,916 | 127,027 | 382.88 | 2,936.57 |
| CIC-UNSW-NB15 | 1,889,874 | 40.16 | 380,400 | 127,411 | 218.45 | 1,007.95 |
| BCCC-CICIoT2023 | 1,926,436 | 13.38 | 10,747 | 10,699 | 51.10 | 97.00 |
| CIC-Encrypted | 1,855,809 | 17.21 | 464,073 | 103,137 | 136.80 | 581.50 |
| HIKARI-2021 | 1,924,757 | 15.49 | 206,095 | 132,458 | 441.65 | 1,929.16 |
| Mendeley-Encrypted | 1,854,307 | 42.22 | 535,502 | 101,030 | 132.26 | 580.10 |

## 8. 敏感性、校准与可解释产物

CIC-UNSW-NB15 上 7 个短预算单因素设置的测试 F1 范围为 0.985991–0.986232；维度 64/96/128、统一 mask ratio 0.05/0.15/0.25 和 consistency weight 0/0.002/0.01 均无训练失败。小幅差异说明结果对这些局部超参不敏感，但 consistency weight 的必要性也未得到支持。

验证集温度缩放保持原测试分类边界，因此六个测试 F1 不变。BCCC、HIKARI、Mendeley 的 ECE/NLL 有改善；CICIDS 改善不一致，CIC-Encrypted 的测试 ECE/NLL 反而变差，UNSW 自动选择恒等温度。论文应同时报告校准前后结果。

六个数据集均保存 top anomalous edges、attribute/structure/causal contribution、I/M/O gates、dynamic reliability、节点与特征归因、三个 view counterfactual 和攻击片段追踪。静态流量图没有可验证的 provenance campaign trace ground truth，因此当前 tracing 产物是候选调查链，不能报告监督式 path precision/recall。

## 9. 结论与投稿边界

当前结果能支持：GatedProv 在六个数据集上具有很强的二分类检测与排序性能；fit-only 属性证据模块贡献显著；冻结模型在 90 个规避条件下总体保持较高性能；代码具有完整的校准、效率和解释产物。

当前结果不能支持：六数据集全部超过所有基线、每个组件都必要、pre-Softmax 动态融合优于其他融合、统计显著性，或“达到/保证网络安全顶会强接收”。最关键的后续科研问题不是继续按测试结果调参，而是：

1. 在新的预注册迭代中解决 CIC-Encrypted 的 flow-count/aggregate-edge 目标不一致；
2. 将结构和时序机制放到真正具有 provenance event order 与 attack-chain ground truth 的数据上验证；
3. 重新设计 gate/controller，使其在验证集上产生可重复的条件依赖增益，再用未见测试集确认；
4. 投稿版补充多 seed、置信区间和配对显著性检验。

## 10. 结果位置

- 完整聚合报告：`release/GatedProv_GitHub_20261130/outputs/traffic_static/scio_aligned/consolidated_seed13_20261130/COMPLETE_REPORT.md`
- 聚合 CSV：同目录下的 `main_vs_reproduced_baselines.csv`、`leave_one_out_all.csv`、`component_ladder_all.csv`、`fusion_all.csv`、`robustness_all.csv`、`multiclass_summary.csv`、`efficiency_summary.csv`、`temperature_calibration_summary.csv`、`sensitivity_unsw.csv`。
- 冻结 checkpoint 的逐数据集解释/追踪产物：`formal_main_seed13_20261130/<dataset>/paper9_posthoc/`。
