# 说话人模型调用

调用接受 WAV 或 MP3，输出已训练角色的英文名和置信度。单段模式识别整条单人录音，时间轴模式按提供的起止范围识别每一句。

## 命令行

```powershell
uv run --locked -m main predict-speaker audio.wav
uv run --locked -m main predict-speaker dialogue.mp3 --segments timeline.jsonl
```

默认读取 `outputs/weights/speaker_cnn/latest.json` 指向的已完成训练。指定 `--checkpoint` 加上某次运行的 `best.pt` 路径，可固定调用版本。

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

## 2026-12-02 调用实测

使用运行 `20261202T092608Z_84e30c49` 的最佳权重。相同的 MP3 和时间轴分别经 CLI 显式指定权重、Python API 自动选择默认权重，返回一致的角色和时间范围。

| 输入 | 模型输出 | 置信度 |
| --- | --- | ---: |
| 单人 WAV | Klee（可莉） | 99.75% |
| 剧情 MP3 第 1 句 | Paimon（派蒙） | 99.36% |
| 剧情 MP3 第 2 句 | Paimon（派蒙） | 98.19% |
| 剧情 MP3 第 3 句 | Aether（空） | 99.62% |
| 剧情 MP3 第 4 句 | Paimon（派蒙） | 98.67% |
| 低置信度 WAV | `null` | 47.58% |

实测时间轴 `demo_timeline.jsonl` 和完整调用结果 `prediction_examples.json` 保存在 `outputs/reports/speaker_cnn/20261202T092608Z_84e30c49/`。
