# 逐句说话人识别

目标是根据剧情录音的声音判断每句话由哪个角色说出，并返回时间范围、识别台词和角色英文名。

## 准备训练数据

从 `voices.jsonl` 中筛选 `training.eligible` 为 `true` 的记录。音频从 `audioPath` 读取，分类标签取 `training.speaker`。该字段只为已下载、元数据完整且说话人唯一的录音赋值。同一音频出现冲突标签时，相关记录都排除。`coverage.json` 的 `trainingEligibleRows` 和 `trainingSpeakers` 给出可用条数和类别分布。

| 字段 | 训练用途 |
| --- | --- |
| `training.eligible` | 是否为已确认的单人训练候选 |
| `training.speaker` | 候选样本的角色英文名 |
| `training.groupId` | 音频内容的 SHA-256，相同录音划分到同一数据集 |
| `training.exclusionReason` | 所排除的原因，例如 `mixed_speakers`、`audio_unavailable` 或 `conflicting_speaker_labels` |

划分训练集、验证集和测试集时，先按 `training.groupId` 对相同音频分组，再检查各角色在各集合的样本分布。相同对话的多个版本按 `dialogueGroupId` 分在同一个集合。训练前统一采样率和声道数，并筛查过短片段、背景音乐及纯音效。

`audio/_dialogues/` 的多人录音用于后续对齐和多说话人验证。若某角色只出现在多人录音中，先定位该角色每句台词的起止时间，切出干净的单人片段并复核，再纳入训练。派蒙的原始标签属于这种情况。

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
