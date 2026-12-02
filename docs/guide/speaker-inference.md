# 说话人模型调用

调用接受 WAV 或 MP3，输出已训练角色的英文名和置信度。单段模式识别整条单人录音，时间轴模式按提供的起止范围识别每一句。

## 命令行

```powershell
uv run --locked -m main predict-speaker audio.wav
uv run --locked -m main predict-speaker dialogue.mp3 --segments timeline.jsonl
```

文件调用与悬浮窗共用模型选择。默认使用已验收的自研模型，验收前使用 CAM++ 分类头。指定 `--checkpoint` 加上自研运行的 `best.pt` 可单独验证候选权重。长录音和长句按三秒窗口聚合分类分数。

时间轴文件每行是一条 JSON。时间范围使用整数毫秒，满足 `0 <= startMs < endMs`，结束时间在解码后的录音长度内。`text` 由调用方提供，可省略。

时间轴模式沿用项目生成对话切片时的 miniaudio 解码方式。对同一原始录音使用项目生成的时间戳，可以复现切片所用的采样点。单段模式沿用准备单人录音时的 FFmpeg 解码方式。

```jsonl
{"startMs":1000,"endMs":3000,"text":"第一句台词"}
{"startMs":3100,"endMs":5000,"text":"第二句台词"}
```

输出是按输入顺序排列的 JSON 数组。每条结果包含 `startMs`、`endMs`、`text`、`speakerEn` 和 `confidence`。低于[配置阈值](./configuration.md#说话人训练配置)时，`speakerEn` 为 `null`，保留最高类别置信度。短于 1 秒的片段同时返回空置信度。非法时间轴使命令返回非零退出码。

## Python 接口

```python
from pathlib import Path

from src.api import predict_speakers

predictions = predict_speakers(
    Path("dialogue.mp3"),
    segments=Path("timeline.jsonl"),
)
```

模型设计、训练曲线和测试产物见[说话人模型设计与训练](./speaker-model.md)。
