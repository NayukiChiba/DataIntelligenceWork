# 说话人模型训练报告

运行标识 `20261128T091624Z_5838d21c`。设备为 NVIDIA GeForce RTX 4060，PyTorch 版本为 `2.10.0+cu128`。
正式样本清单 SHA-256 为 `741bd87802695a1e055580dfde777fbd4216b7a9d5dc446a6f4b1da7d077c184`。

## 数据与模型

- 训练 6,736 条，验证 1,925 条，测试 962 条，共 127 个角色。
- 输入是 Log-Mel。三层卷积提取时频特征，有效帧的均值和标准差经全连接层映射为角色 logits。
- 使用 AdamW、余弦学习率调度和按训练集类别频数平方根倒数加权的交叉熵。曲线中的损失统一使用未加权交叉熵。训练统计基于当前裁剪，验证和测试统计基于整条音频的窗口聚合。

## 实测结果

执行 40 轮训练，累计 13.25 分钟。第 34 轮的验证 Macro-F1 最高，使用其权重进行固定测试集评估。

| 集合 | Loss | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| 验证 | 0.6078 | 86.70% | 0.8406 |
| 测试 | 0.6178 | 85.76% | 0.8209 |

测试集达到 50% 调用阈值的样本占 81.39%。该阈值用于标记待确认片段。

## 曲线与误分

![训练与验证 Loss](../../../figures/speaker_cnn/20261128T091624Z_5838d21c/loss.png)

![训练与验证 Accuracy](../../../figures/speaker_cnn/20261128T091624Z_5838d21c/accuracy.png)

![训练与验证 Macro-F1](../../../figures/speaker_cnn/20261128T091624Z_5838d21c/macro_f1.png)

![学习率](../../../figures/speaker_cnn/20261128T091624Z_5838d21c/learning_rate.png)

![测试集常见误分](../../../figures/speaker_cnn/20261128T091624Z_5838d21c/test_confusions.png)

| 实际角色 | 预测角色 | 次数 | 样本示例 |
| --- | --- | ---: | --- |
| Bennett | Beidou | 2 | `ac2b1fc702cb0d336aaf00e5` |
| Chevreuse | Yumemizuki Mizuki | 2 | `32a23aaeac39a0d20314c1fa` |
| Prune | Charlotte | 2 | `6cdc790df07bafa7831bdfa5` |
| Razor | Freminet | 2 | `730028c711655365521190f3` |
| Sayu | Xiangling | 2 | `8deff4509e003507bb431b0a` |

逐轮统计见 [history.jsonl](history.jsonl)，角色级精确率、召回率和 F1 见 [test_metrics.json](test_metrics.json)，完整混淆计数见 [confusion_matrix.json](confusion_matrix.json)。

## 运行配置

```json
{
  "sample_rate_hz": 16000,
  "window_seconds": 4,
  "n_mels": 64,
  "n_fft": 512,
  "win_length": 400,
  "hop_length": 160,
  "seed": 42,
  "batch_size": 32,
  "epochs": 40,
  "patience": 8,
  "learning_rate": 0.0003,
  "weight_decay": 0.0001,
  "confidence_threshold": 0.5,
  "device": "auto"
}
```

## 调用验证

从固定测试集按样本 ID 选取单段录音和一段含空与派蒙的原录音。按已有时间轴识别对话，详情见 [prediction_examples.json](prediction_examples.json)。

| 调用 | 标注角色 | 输出角色 | 置信度 |
| --- | --- | --- | ---: |
| 单段 | Aether | 待确认 | 47.58% |
| 对话第 1 句 | Paimon | 待确认 | 26.36% |
| 对话第 2 句 | Paimon | 待确认 | 43.14% |
| 对话第 3 句 | Aether | 待确认 | 42.97% |
| 对话第 4 句 | Paimon | 待确认 | 24.37% |

## 分来源的测试表现

| 来源 | 样本数 | Accuracy | 达到 50% 置信度的占比 |
| --- | ---: | ---: | ---: |
| 原始单人录音 | 775 | 82.32% | 77.03% |
| 对齐切片 | 187 | 100.00% | 99.47% |

## 高置信度调用示例

这组示例从已评估样本中筛选，用于展示两种调用方式。按 ID 选取的首组调用结果保留在上文。全部记录见 [prediction_examples.json](prediction_examples.json)。

| 调用 | 标注角色 | 输出角色 | 置信度 |
| --- | --- | --- | ---: |
| 单段 | Klee | Klee | 99.75% |
| 对话第 1 句 | Paimon | Paimon | 74.61% |
| 对话第 2 句 | Lumine | 待确认 | 20.09% |
| 对话第 3 句 | Paimon | Paimon | 91.85% |
| 对话第 4 句 | Lumine | 待确认 | 28.55% |
| 对话第 5 句 | Paimon | Paimon | 66.49% |
| 对话第 6 句 | Paimon | 待确认 | 47.08% |
| 对话第 7 句 | Paimon | Paimon | 75.77% |
| 对话第 8 句 | Paimon | 待确认 | 27.49% |
| 对话第 9 句 | Lumine | 待确认 | 34.43% |
| 对话第 10 句 | Lumine | Lumine | 50.67% |
