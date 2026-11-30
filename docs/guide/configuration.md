# 运行配置

运行时配置保存在根目录的 `configs/`。`configs/configs.py` 加载 YAML，并以 `PATHS` 和 `APP_CONFIG` 向 Python 模块提供配置。

```python
from configs.configs import APP_CONFIG, PATHS

raw_dir = PATHS.voice_data.raw_dir
segments_dir = PATHS.voice_data.segments_dir
processed_dir = PATHS.voice_data.processed_dir
port = APP_CONFIG.api.port
```

## 路径配置

`configs/paths.yaml` 中的相对路径基于仓库根目录解析。

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `voice_dataset_dir` | `datasets/genshin_observatory_voices` | 包含 `raw/`、`interim/`、`processed/` 的语音数据集根目录 |
| `saved_wiki_pages_dir` | `null` | 可选的本地词条 JSON 导入目录，供 HTTP 采集和 TUI 使用 |
| `frontend_dist_dir` | `frontend/dist` | Web 服务挂载的前端构建产物目录 |

### 语音数据分层

```text
datasets/genshin_observatory_voices/
├── raw/
│   ├── audio/
│   ├── voices.jsonl
│   ├── coverage.json
│   └── .cache/
├── interim/
│   ├── segments/
│   ├── quality/
│   └── .cache/
└── processed/
```

| 阶段 | 用途 |
| --- | --- |
| `raw/` | 采集的原始音频、语音清单、采集覆盖报告和来源缓存。采集、HTTP 音频查询和 TUI 使用此目录 |
| `interim/` | 逐轮切片、切分清单、质量报告、机器复核数据，以及模型和识别缓存。样本构造与 `raw/` 一起读取 |
| `processed/` | 预留给筛选、去重和分组后的正式训练、验证和测试样本。开始训练或评估时以这里的样本清单为入口 |

`PATHS.voice_data` 提供 `root_dir`、`raw_dir`、`interim_dir`、`processed_dir`、`segments_dir` 和 `quality_dir`。原始 `voices.jsonl` 的 `audioPath` 相对于 `raw/`，切片清单的 `audioPath` 相对于 `interim/segments/`，切片的 `sourceAudioPath` 相对于 `raw/`。质量报告中的路径以数据集根目录为基准。

从早期平铺目录迁移时，原有 `audio/`、`voices.jsonl`、`coverage.json` 和采集缓存归入 `raw/`，原有 `segments/`、`quality/` 和对齐缓存归入 `interim/`。原始和切片清单继续沿用各自的相对音频路径。

## 应用配置

`configs/app.yaml` 的 `api` 配置节管理 Web 服务监听地址和端口。默认 `host` 为 `127.0.0.1`，`port` 为 `8000`。`serve` 命令的 `--host` 和 `--port` 可覆盖本次启动的默认值。

`voices` 配置节管理采集行为。

| 配置项 | 用途 |
| --- | --- |
| `observatory_page_api`、`observatory_index_id` | 观测枢公开词条接口和角色索引 ID |
| `character_names_origin` | 中英文角色与语音元数据的下载地址 |
| `character_names_cache_seconds` | 名称缓存有效期，默认为 `86400` 秒 |
| `character_names_fallbacks` | 补充上游缺少的已确认说话人名称，例如 `咔库库: Cacucu` |
| `user_agent` | 采集时发送的 User-Agent |
| `page_delay_seconds`、`page_timeout_seconds` | 页面请求前的等待时间和请求超时 |
| `audio_delay_seconds`、`audio_timeout_seconds` | 音频请求前的等待时间和请求超时 |
| `download_workers` | 音频下载并发数 |
| `blocked_statuses` | 采集器遇到后停止获取相应类型的远程内容，并复用本地数据的 HTTP 状态码 |

## 对话切分配置

`configs/app.yaml` 的 `alignment` 配置节用于旅行者和派蒙的逐轮切分。

| 配置项 | 用途 |
| --- | --- |
| `model_origin`、`model_sha256`、`tokens_sha256` | 固定版本模型的下载位置和文件校验值 |
| `model_threads`、`batch_size` | 本地识别的 CPU 线程数和每批录音数 |
| `clip_match_threshold`、`turn_match_threshold` | 整段和每轮台词的最低文字匹配率 |
| `padding_ms`、`min_segment_ms` | 边界留白与可自动导出片段的最短时长 |

模型和时间戳分别缓存在 `interim/.cache/alignment_models/` 和 `interim/.cache/dialogue_timestamps/` 中。

运行和输出说明见[逐句说话人识别](./speaker-recognition.md)。

## 质量分析配置

`configs/app.yaml` 的 `quality` 配置节控制全量解码和分层抽样。

| 配置项 | 默认值 | 取值和用途 |
| --- | --- | --- |
| `seed` | `42` | 整数。让相同输入和配置得到相同的试听任务 |
| `raw_samples` | `20` | 非负整数。原始单人录音的总名额，分为少样本说话人、短录音、长录音 |
| `aligned_samples_per_bucket` | `3` | 非负整数。空、荧和派蒙每人每个对齐分层的名额 |
| `review_samples_per_reason` | `4` | 非负整数。文字不匹配、边界不明、片段太短三个待复核分层各自的名额 |
| `short_duration_thresholds_ms` | `[500, 1000, 2000]` | 递增的正整数毫秒列表。每项统计严格短于该时长的录音数 |
| `decode_workers` | `6` | 正整数。并行解码的最大进程数 |
| `decode_timeout_seconds` | `60` | 正整数。每个音频的解码时限，单位为秒 |

对齐切片的抽样参照 `alignment` 的 `clip_match_threshold` 和 `turn_match_threshold`。输出位置和复核方法见[语音数据质量分析](./data-quality.md)。
