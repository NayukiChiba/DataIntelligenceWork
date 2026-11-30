# 逐句说话人识别

目标是根据剧情录音的声音判断每句话由哪个角色说出，并返回时间范围、识别台词和角色英文名。

## 切分已有旅行者和派蒙的对话

观测枢的多人录音已经附有逐轮说话人标签。切分命令在本地识别汉字及其时间戳，再把识别文字与原台词对齐，按原标注的角色导出每一轮。模型使用带时间戳的中文 Paraformer。[Paraformer 模型说明](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-paraformer/paraformer-models.html)

```bash
uv run --extra alignment -m main split-dialogues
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

## 训练与逐句识别流程

1. 用单人样本提取声纹特征，训练角色分类器或建立各角色的参考声纹。用验证集确定未知角色的置信度阈值。
2. 输入剧情录音后，语音识别输出带时间戳的台词，按说话人变化和台词边界切分。句中换人时，将该句进一步划分。
3. 对每个说话人片段提取声纹并预测角色，再与台词时间范围对齐。置信度低或重叠说话的片段标记为待确认。
4. 用人工标注的剧情音频评估逐句正确率、各角色的 Macro F1 与未知角色误判率。人工标注也用于复核时间边界。

计划的逐句识别输出每句一条记录。

```json
{
  "startMs": 1200,
  "endMs": 3400,
  "text": "识别出的剧情台词",
  "speakerEn": "Furina",
  "confidence": 0.94
}
```

无法确认角色时，`speakerEn` 为空。可用音频和台词的数据格式见[语音采集与标注](./voice-collection.md)。
