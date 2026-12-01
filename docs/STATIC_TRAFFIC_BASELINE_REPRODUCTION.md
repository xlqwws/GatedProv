# 六个静态流量数据集上的 provenance IDS 基线复现

## 完成状态

本轮使用单一预注册随机种子 `13` 和 NVIDIA GPU 完成了 `6 datasets × 6 methods = 36` 个运行。36 个 checkpoint、36 个测试预测文件和 36 条独立结果记录均已保存，失败项为 0。

这里的“原生复现”是指直接导入作者仓库中的核心模型，并通过共同的数据适配层运行；它不表示这些静态流量数据集是原论文的原生 provenance benchmark，也不表示结果应与原论文数值相同。

## 统一协议

- 数据：`D:\dataset\graphs_hv_behavior_multiclass` 中固定的 train/test 图文件。
- 顺序：保留窗口和边的时间顺序，不在 train/test 间 shuffle。
- 验证：训练窗口的时间尾部 20%，测试标签不参与调参或阈值选择。
- 阈值：只在验证集上选择原始流量加权 max-F1 阈值。
- 指标单位：用每条聚合边的 `normal_count` 和 `attack_count` 还原原始流量权重。
- 随机种子：仅 seed 13，没有挑选高性能 seed。
- 环境：PyTorch 1.13.1、CUDA 11.7；未安装、升级或替换环境依赖。

## 实现边界

| 方法 | 本轮实现 | 说明 |
|---|---|---|
| KAIROS | 原生核心模型 + 共同任务适配 | 直接导入作者 TGN memory/GNN/link predictor；正常训练边用于链接预测。 |
| Flash | 原生核心模型 + 共同任务适配 | 直接导入 `FlashDP8GNN`，在时间邻接/共享端点事件图上监督训练。 |
| MAGIC | 环境兼容核心思想复现 | 原生 DGL 在固定环境中要求 PyTorch ≥ 2.0，故使用 PyG 等价实现 masked attribute + structure reconstruction，未改环境。 |
| ORTHRUS | 原生 encoder/decoder + 共同任务适配 | 直接导入 `GraphTransformer` 和 `EdgeTypeDecoder`；只有一种边类型的数据集使用仅在 fit 特征上学习的无标签行为关系聚类，否则关系重构会数学退化为单类常数。 |
| ProvX | 原生核心模型 + 共同任务适配 | 直接导入 `provx_usenix.detector.Detector`，每条聚合流构造成一个两节点图。 |
| ProvFusion | 核心思想复现 | 仓库 README 明确说明完整训练/评测代码尚未发布；本轮实现 attribute AE、masked graph structure、causal GRU 三视图的分位数校准与等权投票。 |

## 测试结果

单元格为 `F1 / AUPRC`，均按原始流量数加权。

| Dataset | KAIROS | Flash | MAGIC | ORTHRUS | ProvX | ProvFusion |
|---|---:|---:|---:|---:|---:|---:|
| CICIDS2017 | 0.3650 / 0.2177 | 0.5963 / 0.6055 | 0.3894 / 0.3207 | 0.4315 / 0.3592 | **0.8021 / 0.8856** | 0.4346 / 0.3644 |
| CIC-UNSW-NB15 | 0.4117 / 0.3943 | **0.9112 / 0.9442** | 0.3171 / 0.2858 | 0.6838 / 0.6521 | 0.8669 / 0.9256 | 0.5959 / 0.5266 |
| BCCC-Darknet | 0.8498 / 0.7417 | 0.8851 / 0.9679 | 0.8496 / 0.8137 | 0.8489 / 0.7375 | **0.9754 / 0.9971** | 0.8554 / 0.8773 |
| CIC-Encrypted | 0.7903 / 0.7361 | **0.9634 / 0.9815** | 0.8241 / 0.8624 | 0.7902 / 0.4723 | 0.9556 / 0.9486 | 0.7817 / 0.7616 |
| HIKARI | 0.1237 / 0.0641 | 0.6340 / 0.5376 | 0.1155 / 0.0546 | 0.3954 / 0.2795 | **0.7316 / 0.7487** | 0.1339 / 0.1193 |
| Mendeley-Encrypted | 0.6025 / 0.4501 | 0.7574 / 0.8625 | **0.7976 / 0.8660** | 0.6652 / 0.6486 | 0.6652 / 0.4983 | 0.7966 / 0.8576 |

## 六数据集宏平均

| 方法 | F1 | AUPRC | MCC | FAR |
|---|---:|---:|---:|---:|
| KAIROS | 0.5238 | 0.4340 | 0.0186 | 0.8082 |
| Flash | 0.7912 | 0.8165 | 0.6478 | 0.2164 |
| MAGIC | 0.5489 | 0.5339 | 0.2152 | 0.6023 |
| ORTHRUS | 0.6358 | 0.5249 | 0.2025 | 0.5718 |
| ProvX | **0.8328** | **0.8340** | **0.6774** | 0.2376 |
| ProvFusion | 0.5997 | 0.5845 | 0.3123 | 0.4653 |

ProvX 获得 3 个数据集的 F1/AUPRC 第一，Flash 获得 2 个，MAGIC 获得 1 个。结果也显示，provenance-native 的异常检测假设并不能无损迁移到静态流量图：例如 KAIROS 和 MAGIC 在 HIKARI 上表现较弱。这是跨域适配的实测限制，而不是运行失败。

## 可审计产物

- `outputs/static_traffic_baselines/full_seed13_20261130/summary.csv`：36 行完整指标。
- `outputs/static_traffic_baselines/full_seed13_20261130/implementation_audit.csv`：实现来源、仓库和 git revision。
- `outputs/static_traffic_baselines/full_seed13_20261130/manifest.json`：硬件、软件、seed、划分与阈值策略。
- `outputs/static_traffic_baselines/full_seed13_20261130/predictions/`：测试分数、标签、流量权重和窗口范围。
- `outputs/static_traffic_baselines/full_seed13_20261130/checkpoints/`：每个运行的模型状态与元数据。
- `outputs/static_traffic_baselines/full_seed13_20261130/records/`：每个运行的独立 JSON 结果。

复现入口：

```powershell
D:\Users\xlq\Miniconda3\envs\pytorchgpu11.7\python.exe `
  experiments\run_static_traffic_baselines.py `
  --dataset all --method all --seed 13 --device cuda `
  --output outputs\static_traffic_baselines\full_seed13_20261130 --resume
```

