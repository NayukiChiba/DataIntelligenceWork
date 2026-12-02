# 说话人模型训练报告

运行标识 `20261202T092608Z_84e30c49`。设备为 NVIDIA GeForce RTX 4060，PyTorch 版本为 `2.10.0+cu128`。
正式样本清单 SHA-256 为 `741bd87802695a1e055580dfde777fbd4216b7a9d5dc446a6f4b1da7d077c184`。

## 数据与模型

- 训练 6,736 条，验证 1,925 条，测试 962 条，共 127 个角色。
- 输入是 Log-Mel。三层卷积提取时频特征，有效帧的均值和标准差经全连接层映射为角色 logits。
- 使用 AdamW、余弦学习率调度和按训练集类别频数平方根倒数加权的交叉熵。曲线中的损失统一使用未加权交叉熵。训练统计基于当前裁剪，验证和测试统计基于整条音频的窗口聚合。

## 实测结果

执行 40 轮训练，累计 14.08 分钟。第 34 轮的验证 Macro-F1 最高，使用其权重进行固定测试集评估。

| 集合 | Loss | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| 验证 | 0.6078 | 86.70% | 0.8406 |
| 测试 | 0.6178 | 85.76% | 0.8209 |

测试集达到 50% 调用阈值的样本占 81.39%。该阈值用于标记待确认片段。

## 曲线与误分

![训练与验证 Loss](../../../figures/speaker_cnn/20261202T092608Z_84e30c49/loss.png)

![训练与验证 Accuracy](../../../figures/speaker_cnn/20261202T092608Z_84e30c49/accuracy.png)

![训练与验证 Macro-F1](../../../figures/speaker_cnn/20261202T092608Z_84e30c49/macro_f1.png)

![学习率](../../../figures/speaker_cnn/20261202T092608Z_84e30c49/learning_rate.png)

![测试集常见误分](../../../figures/speaker_cnn/20261202T092608Z_84e30c49/test_confusions.png)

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

## 本轮模型调用验证

使用本轮 `best.pt` 调用固定测试集中的 WAV 和原始 MP3。保留时间轴输入和 [完整 JSON 结果](prediction_examples.json)。

| 用例 | 标注角色 | 输出角色 | 置信度 |
| --- | --- | --- | ---: |
| 单段 WAV | Klee | Klee | 99.75% |
| MP3 时间轴第 1 句 | Paimon | Paimon | 99.36% |
| MP3 时间轴第 2 句 | Paimon | Paimon | 98.19% |
| MP3 时间轴第 3 句 | Aether | Aether | 99.62% |
| MP3 时间轴第 4 句 | Paimon | Paimon | 98.67% |
| 低置信度 WAV | Aether | 待确认 | 47.58% |

原始 MP3 沿用生成对话切片的 miniaudio 解码方式，复用同一组毫秒时间轴。Python API 默认读取本轮最佳检查点，结果与显式指定权重的 CLI 一致。

## SwanLab 指标核对

8 项逐轮指标各有 40 个数据点，4 项测试指标各有 1 个数据点，均与本地记录逐点核对。[云端曲线](https://swanlab.cn/@NayukiChiba/data-intelligence-work/runs/20261202T092608Z_84e30c49) · [指标快照](swanlab_metrics.json)
