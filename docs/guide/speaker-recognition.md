# 逐句说话人识别

目标是根据剧情录音的声音判断每句话由哪个角色说出，并返回时间范围、识别台词和角色英文名。

## 切分已有旅行者和派蒙的对话

观测枢的多人录音已经附有逐轮说话人标签。切分命令在本地识别汉字及其时间戳，再把识别文字与原台词对齐，按原标注的角色导出每一轮。模型使用带时间戳的中文 Paraformer。[Paraformer 模型说明](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-paraformer/paraformer-models.html)

```bash
uv run -m main split-dialogues
```

命令从数据集的 `raw/` 读取原录音和标注，默认写入 `interim/segments/`。

指定试切条数和输出目录的方法见[命令行参数](./command-line.md#对话切分)。

| 路径 | 内容 |
| --- | --- |
| `audio/Aether/`、`audio/Lumine/`、`audio/Paimon/` | 按角色输出的 16 kHz 单声道 WAV，每轮台词一个片段 |
| `turns.jsonl` | 每轮的原录音 ID、说话人、台词、开始和结束毫秒数、匹配率及切片路径 |
| `coverage.json` | 各角色的导出数量及未导出原因 |

`turns.jsonl` 中，`aligned` 表示通过自动对齐检查，`needs_review` 表示音频缺失、文字不匹配、边界不明确或片段太短。`clipMatchRatio` 和 `turnMatchRatio` 衡量文字对齐质量。对齐结果可结合原录音试听复核，重叠说话的音频也应试听确认。

重复运行会按相同配置重新识别原始录音。模型与词表使用 [SHA-256 校验的指定版本](./configuration.md#对话切分配置)。

## 准备训练数据

运行[样本构造命令](./sample-preparation.md)后，从 `processed/samples.jsonl` 读取训练和评估所用的音频与标签。以下字段用于说明候选样本的来源。

从 `raw/voices.jsonl` 中筛选 `training.eligible` 为 `true` 的记录。音频从 `audioPath` 读取，分类标签取 `training.speaker`。该字段只为已下载、元数据完整且说话人唯一的录音赋值。同一音频出现冲突标签时，相关记录都排除。`raw/coverage.json` 的 `trainingEligibleRows` 和 `trainingSpeakers` 给出原始候选数和类别分布。

| 字段 | 训练用途 |
| --- | --- |
| `training.eligible` | 是否为已确认的单人训练候选 |
| `training.speaker` | 候选样本的角色英文名 |
| `training.groupId` | 音频内容的 SHA-256，相同录音划分到同一数据集 |
| `training.exclusionReason` | 所排除的原因，例如 `mixed_speakers`、`audio_unavailable` 或 `conflicting_speaker_labels` |

划分训练集、验证集和测试集时，先按 `training.groupId` 对相同音频分组，再检查各角色在各集合的样本分布。相同对话的多个版本按 `dialogueGroupId` 分在同一个集合。训练前统一采样率和声道数，并筛查过短片段、背景音乐及纯音效。

`raw/audio/_dialogues/` 保存原始多人录音。`interim/segments/turns.jsonl` 中通过试听复核的 `aligned` 角色片段，可作为额外单人样本。切片按 `dialogueGroupId` 划分训练集、验证集和测试集，同一段对话及其空、荧版本使用同一组。完成筛选和划分后的正式样本写入 `processed/`。

## 训练与模型调用

在仓库根目录执行以下命令。Windows 和 Linux 使用指定的 CUDA 12.8 PyTorch 源，运行时优先选择 CUDA。模型参数见[说话人训练配置](./configuration.md#说话人训练配置)。

```bash
uv run --locked -m main train-speaker
```

三层时频卷积提取 Log-Mel 特征，有效帧的均值和标准差由全连接层映射为角色 logits。每轮遍历固定训练集，长录音按种子裁剪。验证与测试覆盖整段录音。以验证 Macro-F1 选定最佳轮次，再运行固定测试集评估。续训使用 `--resume` 指向对应运行的 `last.pt`。

训练会把逐轮指标同步到 SwanLab 或记录到本地实验日志。密钥和模式见[SwanLab 实验记录](./configuration.md#swanlab-实验记录)。

| 目录 | 内容 |
| --- | --- |
| `outputs/weights/speaker_cnn/<run_id>/` | `best.pt` 和 `last.pt` |
| `outputs/figures/speaker_cnn/<run_id>/` | Loss、Accuracy、Macro-F1、学习率曲线和测试误分图 |
| `outputs/reports/speaker_cnn/<run_id>/` | Markdown 报告、逐轮统计、测试指标和完整混淆矩阵 |

```bash
uv run --locked -m main predict-speaker audio.wav
uv run --locked -m main predict-speaker dialogue.mp3 --segments timeline.jsonl
```

时间轴文件每行是一条 JSON，包含毫秒级的 `startMs`、`endMs`，以及可选的 `text`。调用按输入顺序返回预测记录。

```json
{
  "startMs": 1200,
  "endMs": 3400,
  "text": "识别出的剧情台词",
  "speakerEn": "Furina",
  "confidence": 0.94
}
```

`speakerEn` 为空表示待确认。短于 1 秒的片段同时返回空的 `confidence`。较长片段返回最高类别置信度，低于配置阈值时保留待确认状态。剧情录音使用已有时间轴，逐句边界与台词由调用方提供。
