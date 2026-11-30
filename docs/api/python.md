# Python API

项目内通过 `src.api` 统一导入业务接口。`create_voice_service()` 组装观测枢数据源和本地数据集，可传入 `output_dir` 指定原始数据目录。省略时使用 `PATHS.voice_data.raw_dir`。

## 查询标注和覆盖报告

```python
from src.api import create_voice_service

service = create_voice_service()
page = service.list_voices(
    character="旅行者",
    speaker="派蒙",
    offset=0,
    limit=10,
)
coverage = service.get_coverage()
```

`list_voices()` 返回 `items`、`total`、`offset` 和 `limit`。`character` 和 `speaker` 支持中英文名，可传 `None` 省略相应条件。`get_coverage()` 返回 `VoiceCoverage`，内容与 `coverage.json` 一致。

对于 `audioStatus` 为 `downloaded` 的条目，可将它的 `id` 传给 `service.get_audio_file(voice_id)`，得到本地音频的 `Path`。标注、覆盖报告或所请求的音频缺失时，相关查询方法会抛出 `FileNotFoundError`。

## 执行采集

```python
from configs.configs import PATHS
from src.api import create_voice_service

service = create_voice_service()
result = service.collect(
    offline_pages=True,
    metadata_only=True,
    saved_dir=PATHS.saved_wiki_pages_dir,
    notify=print,
)
```

`saved_dir` 可传 `None` 来省略词条 JSON 导入目录。`notify` 接收采集进度消息，可传入 `print` 或日志函数。

`collect()` 返回 `CollectionResult`，其中 `complete` 表示本次采集是否完整，`coverage` 保存覆盖结果。同一数据目录已有任务时抛出 `CollectionBusy`，语音索引无法读取或解析时抛出 `VoiceSourceError`。缺少部分角色页面时，详情记录在覆盖结果中。

## 导出旅行者与派蒙的对话切片

安装 `alignment` 可选依赖后，可从 Python 调用对话切分。

```python
from pathlib import Path

from src.api import export_dialogue_segments

result = export_dialogue_segments(
    output_dir=Path("outputs/trial_segments"),
    limit=2,
    notify=print,
)
```

`output_dir` 省略时取 `PATHS.voice_data.segments_dir`。`limit` 是可选的正整数，用于试切前若干段录音，省略时处理全部录音。`notify` 接收进度消息。返回值 `DialogueSplitResult` 提供 `output_dir` 和 `coverage`，输出格式见[逐句说话人识别](../guide/speaker-recognition.md#切分已有旅行者和派蒙的对话)。

## 检查语音数据质量

安装 `quality` 可选依赖后，可以在 Python 中调用同一套检查流程。

```python
from src.api import run_voice_quality

report = run_voice_quality(notify=print)
```

`dataset_dir` 接受包含 `raw/` 和 `interim/` 的数据集根目录，省略时取 `paths.yaml` 的 `voice_dataset_dir`。`notify` 是可选的进度回调，接收一条字符串消息。返回值 `QualityReport` 提供 `summary`、`issues` 及 `review_queue`，并将结果写入数据集的 `interim/quality/`。字段与复核流程见[语音数据质量分析](../guide/data-quality.md)。

## 构造说话人样本

安装 `quality` 可选依赖后，可在 Python 中调用样本构造流程。

```python
from src.api import prepare_voice_samples

result = prepare_voice_samples(notify=print)
```

`dataset_dir` 可指定数据集根目录，默认取配置。`notify` 接收字符串进度消息。返回的 `SampleBuild` 含 `rows`、`exclusions` 和 `summary`，同时写入正式样本清单与报告。字段和筛选规则见[数据处理与样本构造](../guide/sample-preparation.md)。

## 分析正式样本

安装 `analysis` 可选依赖后，可从 Python 调用样本分析。

```python
from src.api import analyze_prepared_samples

result = analyze_prepared_samples()
```

`dataset_dir` 和 `outputs_dir` 可覆盖各自的配置路径。结果提供 `summary`、`summary_path` 和 `figure_paths`。命令行和统计口径见[数据分析](../guide/command-line.md#数据分析)。

## 训练和调用说话人模型

安装 `training` 可选依赖后，通过统一接口访问训练与预测。

```python
from pathlib import Path

from src.api import predict_speakers, train_speaker_model

result = train_speaker_model(notify=print)
predictions = predict_speakers(Path("audio.wav"), checkpoint=result.checkpoint_path)
```

训练可指定 `dataset_dir`、`outputs_dir`、`resume` 和进度回调 `notify`。结果含最佳轮次、验证 Macro-F1、测试指标和产物路径。调用可通过 `segments` 提供时间轴，`checkpoint` 省略时取 `outputs_dir` 下最近一次完整训练的最佳权重。数据格式和导出位置见[训练与模型调用](../guide/speaker-recognition.md#训练与模型调用)。
