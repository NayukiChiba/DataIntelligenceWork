# 说话人模型设计与训练

模型从一段语音预测说话人的角色英文名。训练输入为 `processed/samples.jsonl` 和其中引用的标准化 WAV。各集合的构造规则见[数据处理与样本构造](./sample-preparation.md)。

## 输入与网络

音频为 16 kHz、单声道、16 位 PCM。每个窗口最长 4 秒，共 64,000 个采样点。特征提取使用 64 个 Mel 频带、25 ms 窗长、10 ms 帧移和 512 点 FFT。Mel 能量取对数，在有效帧上归一化，填充位置置零。

| 层 | 输入或输出 |
| --- | --- |
| Log-Mel | 单通道，64 个频带，完整 4 秒窗口有 397 帧 |
| 三个卷积块 | 通道数依次为 32、64、128。每块包含 3×3 卷积、BatchNorm、ReLU 和 2×2 最大池化 |
| 时序统计池化 | 对每个通道和频带的有效时间帧计算均值和标准差，得到 2,048 维向量 |
| 分类头 | 256 维全连接层、ReLU、0.2 Dropout 和 127 个角色 logits |

角色索引按英文标签排序，并随权重保存。短窗口填充至固定输入长度，时间统计池化根据有效帧数计算。

## 训练与评估

在仓库根目录执行以下命令。完整参数见[运行配置](./configuration.md#说话人训练配置)。

```powershell
uv sync --locked
uv run --locked -m main train-speaker
```

| 集合 | 样本数 | 用途 |
| --- | ---: | --- |
| 训练 | 6,736 | 每轮遍历全量训练样本，长录音按固定种子随机裁剪 |
| 验证 | 1,925 | 每轮验证，按 Macro-F1 选择最佳权重 |
| 测试 | 962 | 选定最佳权重后评估一次 |

训练使用 AdamW 和余弦学习率调度。默认初始学习率为 0.0003，类别权重与训练集角色频数的平方根倒数成正比。默认种子为 42，批量为 32，最多训练 40 轮。验证 Macro-F1 连续 8 轮无提升时停止。

验证、测试和调用均用窗口覆盖整段音频，再平均窗口的分类 logits。训练曲线里的 Loss 统一使用未加权交叉熵。训练曲线按当轮裁剪计算，验证曲线按完整录音计算。

## 记录与复现

| 产物位置 | 内容 |
| --- | --- |
| `outputs/weights/speaker_cnn/<run_id>/` | `best.pt`、`last.pt`、模型结构所需配置和角色索引 |
| `outputs/figures/speaker_cnn/<run_id>/` | Loss、Accuracy、Macro-F1、学习率曲线及测试集误分图 |
| `outputs/reports/speaker_cnn/<run_id>/` | 训练报告、逐轮指标、测试指标、完整混淆计数和样本级预测 |
| `outputs/reports/speaker_cnn/<run_id>/swanlab/` | 本地 SwanLab 记录 |

SwanLab 记录清单指纹、训练配置、各集合条数、设备类型，以及逐轮的训练和验证指标、学习率、耗时。测试完成后记录 Loss、Accuracy、Macro-F1 和达到调用置信度阈值的比例。模式与密钥配置见[SwanLab 实验记录](./configuration.md#swanlab-实验记录)。

使用 `train-speaker --resume` 加上对应运行的 `last.pt` 路径可续训。程序先校验配置、清单指纹、角色映射和设备，再恢复模型、优化器、调度器及随机数状态。完成的最佳权重可以按[模型调用指南](./speaker-inference.md)加载。

## 2026-12-02 训练实测

运行 `20261202T092608Z_84e30c49` 使用 RTX 4060 和 PyTorch `2.10.0+cu128` 完成 40 轮，逐轮耗时合计约 14 分钟。根据验证 Macro-F1 选择第 34 轮的 `best.pt`，再对 962 条固定测试样本评估。

| 集合 | Loss | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| 验证 | 0.6078 | 86.70% | 0.8406 |
| 测试 | 0.6178 | 85.76% | 0.8209 |

测试样本中有 81.39% 达到 0.5 调用阈值。上表的 Accuracy 和 Macro-F1 根据全量样本的最高分角色计算。

本次训练的 Loss、Accuracy、Macro-F1、学习率和测试误分图在 `outputs/figures/speaker_cnn/20261202T092608Z_84e30c49/`。对应的 `outputs/reports/speaker_cnn/20261202T092608Z_84e30c49/` 保存逐轮统计 `history.jsonl`、逐样本预测 `test_predictions.jsonl`、完整混淆矩阵 `confusion_matrix.json` 和训练报告 `training_report.md`。

SwanLab 的 8 项逐轮指标和 4 项测试指标已逐点与本地记录核对，云端快照保存在同一报告目录的 `swanlab_metrics.json`。[SwanLab 实验曲线](https://swanlab.cn/@NayukiChiba/data-intelligence-work/runs/20261202T092608Z_84e30c49)
