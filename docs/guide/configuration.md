# 运行配置

运行时配置保存在根目录的 `configs/`。Python 调用方直接导入各模块的只读配置。

```python
from configs import paths, web_config

raw_dir = paths.voice_data.raw_dir
segments_dir = paths.voice_data.segments_dir
processed_dir = paths.voice_data.processed_dir
port = web_config.port
```

| YAML 文件 | Python 导出 | 环境变量前缀 |
| --- | --- | --- |
| `paths.yaml` | `paths` | 直接在 YAML 中配置路径 |
| `web.yaml` | `web_config` | `DATA_INTELLIGENCE_WEB_` |
| `acquisition.yaml` | `acquisition_config` | `DATA_INTELLIGENCE_ACQUISITION_` |
| `alignment.yaml` | `alignment_config` | `DATA_INTELLIGENCE_ALIGNMENT_` |
| `quality.yaml` | `quality_config` | `DATA_INTELLIGENCE_QUALITY_` |
| `sample_preparation.yaml` | `sample_preparation_config` | `DATA_INTELLIGENCE_SAMPLE_PREPARATION_` |
| `speaker_training.yaml` | `speaker_training_config` | `DATA_INTELLIGENCE_SPEAKER_TRAINING_` |
| `live_speaker.yaml` | `live_speaker_config` | `DATA_INTELLIGENCE_LIVE_SPEAKER_` |
| `swanlab.yaml` | `swanlab_config` | `DATA_INTELLIGENCE_SWANLAB_` |

模块参数的优先级由低到高为 YAML、`.env`、进程环境变量和已提供的命令行参数。环境变量名为表中的前缀加大写字段名，例如 `DATA_INTELLIGENCE_WEB_PORT`。列表和映射使用 YAML 写法。配置在新进程启动时载入，编辑后需重启。已有 Python 调用仍可从 `configs.configs` 导入 `PATHS` 和 `APP_CONFIG`。

## 路径配置

`configs/paths.yaml` 中的相对路径基于仓库根目录解析。

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `config_dir` | `configs` | 各模块 YAML 所在目录 |
| `env_file` | `.env` | 项目本地环境变量和密钥文件 |
| `voice_dataset_dir` | `datasets/genshin_observatory_voices` | 包含 `raw/`、`interim/`、`processed/` 的语音数据集根目录 |
| `saved_wiki_pages_dir` | `null` | 可选的本地词条 JSON 导入目录，供 HTTP 采集和 TUI 使用 |
| `frontend_dist_dir` | `dashboard/dist` | Web 服务挂载的前端构建产物目录 |
| `outputs_dir` | `outputs` | 数据分析、训练和课程材料的本地产物根目录 |

### 本地产物

`paths.outputs` 提供 `figures_dir`、`weights_dir`、`reports_dir` 和 `videos_dir`。`outputs/` 下的数据分析统计、图表、实验记录、演示录屏、报告源码和最终 PDF 可纳入 Git。模型权重、SwanLab 运行目录、Word 文档和编译中间文件由 Git 忽略。武汉大学报告从 `outputs/whu-reports/figures/` 读取图表，最终 PDF 位于 `outputs/whu-reports/build/course_report.pdf`。

| 目录 | 用途 |
| --- | --- |
| `figures/` | 数据分析和后续实验图表 |
| `weights/` | 模型权重与训练检查点 |
| `reports/` | 课程报告、PPT 和项目阶段材料 |
| `videos/` | 测试录屏和模型演示视频 |

数据分析的统计文件为 `outputs/data_analysis.json`，图表写入 `figures/data_analysis/`。见[分析命令](./command-line.md#数据分析)。

### 语音数据分层

```text
datasets/genshin_observatory_voices/
├── raw/
│   ├── audio/
│   ├── voices.jsonl
│   ├── coverage.json
│   └── sources/
├── interim/
│   ├── segments/
│   ├── quality/
│   └── models/
└── processed/
```

| 阶段 | 用途 |
| --- | --- |
| `raw/` | 采集的原始音频、词条与名称快照、语音清单及采集覆盖报告。采集、HTTP 音频查询和 TUI 使用此目录 |
| `interim/` | 逐轮切片、切分清单、质量报告、复核记录和经指纹校验的模型。样本构造与 `raw/` 一起读取 |
| `processed/` | 预留给筛选、去重和分组后的正式训练、验证和测试样本。开始训练或评估时以这里的样本清单为入口 |

`paths.voice_data` 提供 `root_dir`、`raw_dir`、`interim_dir`、`processed_dir`、`segments_dir`、`quality_dir` 和 `models_dir`。原始 `voices.jsonl` 的 `audioPath` 相对于 `raw/`，切片清单的 `audioPath` 相对于 `interim/segments/`，切片的 `sourceAudioPath` 相对于 `raw/`。质量报告中的路径以数据集根目录为基准。

复现原始标注时使用 `raw/sources/` 和 `raw/audio/`。中间切片由固定版本的模型重新计算。复现样本划分时还需使用报告中记录的同版本复核文件。依赖解析由仓库根目录的 `uv.lock` 固定。

## Web 配置

`configs/web.yaml` 管理 Web 服务监听地址和端口。默认 `host` 为 `127.0.0.1`，`port` 为 `8000`。`serve` 命令的 `--host` 和 `--port` 可覆盖本次启动的默认值。

## 语音采集配置

`configs/acquisition.yaml` 管理采集行为。

| 配置项 | 用途 |
| --- | --- |
| `observatory_page_api`、`observatory_index_id` | 观测枢公开词条接口和角色索引 ID |
| `character_names_origin` | 中英文角色与语音元数据的下载地址 |
| `character_names_fallbacks` | 补充上游缺少的已确认说话人名称，例如 `咔库库: Cacucu` |
| `user_agent` | 采集时发送的 User-Agent |
| `page_delay_seconds`、`page_timeout_seconds` | 页面请求前的等待时间和请求超时 |
| `audio_delay_seconds`、`audio_timeout_seconds` | 音频请求前的等待时间和请求超时 |
| `download_workers` | 音频下载并发数 |
| `blocked_statuses` | 采集器遇到后停止获取相应类型远程内容的 HTTP 状态码 |

## 对话切分配置

`configs/alignment.yaml` 用于旅行者和派蒙的逐轮切分。

| 配置项 | 用途 |
| --- | --- |
| `model_origin`、`model_sha256`、`tokens_sha256` | 固定版本模型的下载位置和文件校验值 |
| `model_threads`、`batch_size` | 本地识别的 CPU 线程数和每批录音数 |
| `clip_match_threshold`、`turn_match_threshold` | 整段和每轮台词的最低文字匹配率 |
| `padding_ms`、`min_segment_ms` | 边界留白与可自动导出片段的最短时长 |

Paraformer 和词表存放在 `interim/models/paraformer_zh_2023_09_14/`。命令按配置校验 SHA-256，模型缺失或校验失败时自动下载指定版本。每次运行重新生成识别时间戳和切片。

运行和输出说明见[逐句说话人识别](./speaker-recognition.md)。

## 质量分析配置

`configs/quality.yaml` 控制全量解码和分层抽样。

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

## 样本构造配置

`configs/sample_preparation.yaml` 控制正式样本的筛选、音频格式和划分目标。

| 配置项 | 默认值 | 取值和用途 |
| --- | --- | --- |
| `sample_rate_hz` | `16000` | 正整数。导出 WAV 的采样率，单位为赫兹 |
| `min_duration_ms` | `1000` | 正整数。接受的最短解码时长，单位为毫秒 |
| `clip_match_threshold` | `0.90` | 0 到 1。切片的整段文字匹配率下限 |
| `turn_match_threshold` | `0.90` | 0 到 1。切片的逐轮文字匹配率下限 |
| `validation_ratio` | `0.20` | 正数。验证集目标比例 |
| `test_ratio` | `0.10` | 正数。测试集目标比例 |
| `seed` | `42` | 整数。固定输入下使各组划分顺序可复现 |

训练集的目标比例等于 1 减去验证集和测试集的比例。两者之和须小于 1。音频处理沿用 `quality.decode_workers` 与 `quality.decode_timeout_seconds`。输入、输出与分组方法见[数据处理与样本构造](./sample-preparation.md)。

## 说话人训练配置

`configs/speaker_training.yaml` 定义 Log-Mel、优化默认值和预测置信度。`configs/custom_speaker_training.yaml` 为自研模型提供训练和增强配置。

| 配置项 | 默认值 | 用途 |
| --- | ---: | --- |
| `sample_rate_hz` | 16000 | 输入采样率 |
| `window_seconds` | 3 | 自研模型的窗口秒数 |
| `n_mels` | 64 | Mel 频带数 |
| `n_fft` | 512 | FFT 点数 |
| `win_length` | 400 | 分析帧长度，单位为采样点 |
| `hop_length` | 160 | 相邻帧间隔，单位为采样点 |
| `seed` | 42 | 初始化、打乱和裁剪的随机种子 |
| `batch_size` | 32 | 每批窗口数 |
| `epochs` | 40 | 最大训练轮次 |
| `patience` | 8 | 验证 Macro-F1 连续无提升的早停轮次数 |
| `learning_rate` | 0.0003 | AdamW 初始学习率 |
| `weight_decay` | 0.0001 | AdamW 权重衰减 |
| `confidence_threshold` | 0.50 | 接受角色预测的最低置信度 |
| `device` | `auto` | 优先使用 CUDA，亦可明确指定 `cuda` 或 `cpu` |

`configs/custom_speaker_training.yaml` 中的同名字段覆盖上表默认值。各字段可通过 `DATA_INTELLIGENCE_CUSTOM_SPEAKER_` 加大写字段名覆盖，例如 `DATA_INTELLIGENCE_CUSTOM_SPEAKER_EPOCHS`。

| 配置项 | 自研默认值 | 用途 |
| --- | ---: | --- |
| `architecture` | `spectral_residual_cosine_v2` | 时频残差网络与余弦分类头 |
| `epochs` | 80 | 最大训练轮次 |
| `patience` | 14 | 最佳权重的验证指标连续无提升时的早停轮次 |
| `learning_rate` | 0.0012 | AdamW 峰值学习率 |
| `warmup_epochs` | 4 | 线性增加学习率的轮次，之后使用余弦衰减 |
| `ema_decay` | 0.99 | 验证用参数滑动平均的衰减系数，`0` 关闭 |
| `validation_precision` | 0.95 | 选择拒识阈值时，验证集中已接受样本的最低准确率 |
| `checkpoint_metric` | `balanced_macro_f1` | 使用干净与混音的平均 Macro-F1 选权重。`clean_accuracy` 优先比较干净准确率。`same_actor_accuracy` 优先比较同演员角色在两种条件下的平均准确率 |
| `cosine_margin` | 0.12 | 训练时从目标类余弦分数扣除的边距 |
| `contrastive_weight` | 0.0 | 同角色对比损失与交叉熵联合训练时的权重，`0` 关闭 |
| `contrastive_temperature` | 0.1 | 对比学习的余弦相似度温度 |
| `same_actor_loss_weight` | 0.0 | 同一配音演员的角色之间的条件交叉熵权重，`0` 关闭 |
| `mix_probability` | 0.75 | 训练窗口混入背景声的概率 |
| `background_context_probability` | 0.0 | 短台词命中混音时，将它放入完整背景窗口的概率，`0` 关闭 |
| `snr_min_db`、`snr_max_db` | 0、22 | 随机背景混音的信噪比范围，单位为 dB |
| `time_mask_frames` | 15 | 训练频谱的最大时间遮挡帧数 |
| `frequency_mask_bands` | 6 | 训练频谱的最大频率遮挡带数 |
| `short_window_probability` | 0.0 | 将长语音随机截短的概率，`0` 关闭 |
| `short_window_min_ms`、`short_window_max_ms` | 1050、2200 | 短语音增强的时长范围，单位为毫秒 |
| `short_sample_repeats` | 1 | 每轮使用原始短台词的次数，每次独立增强 |
| `short_sample_max_ms` | 2000 | 上述重复采样使用的原始短台词时长上限，单位为毫秒 |

## 自研权重融合配置

`configs/custom_ensemble.yaml` 由 `combine-custom-speaker` 使用。环境变量前缀为 `DATA_INTELLIGENCE_CUSTOM_ENSEMBLE_`，后接大写字段名。

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `reference_weights` | `[0.35, 0.5, 0.65]` | 参考模型在融合中的候选占比，另一模型使用剩余占比 |
| `validation_precision` | 0.98 | 选择融合拒识阈值时的验证接受准确率目标 |
| `frequency_consistency_weight` | 0.0 | 两种频响扰动均不支持原预测时的最大分数缩放幅度，`0` 关闭，范围为 `[0, 1)` |
| `frequency_probe_strength` | 0.38 | 两种频响扰动的有符号系数的绝对值，范围为 `(0, 1)` |
| `same_actor_precision` | 0.0 | 同演员角色的单独接受准确率目标，`0` 关闭，启用时范围为 `[0.5, 1]` |

## 实时说话人配置

`configs/live_speaker.yaml` 设置悬浮窗的采集节奏和 CAM++ 模型来源。CAM++ 分类头的拒识阈值由验证集选定，实时接口同时应用说话人训练配置的最低分数。

| 配置项 | 默认值 | 用途 |
| --- | ---: | --- |
| `window_ms` | 3000 | 单次识别的音频窗口，范围为 1000 至 4000 毫秒 |
| `hop_ms` | 1000 | 相邻窗口的播放音频增量，至少 100 毫秒且不超过窗口长度 |
| `rms_floor` | 0.003 | 归一化 PCM 的最低有效值，低于此值时跳过模型 |
| `embedding_model` | `campplus/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` | 相对于数据集 `interim/models/` 的预训练权重路径 |
| `embedding_sha256` | 见 YAML | 预训练权重校验指纹 |
| `embedding_threads` | 3 | CAM++ 声纹提取使用的 CPU 线程数 |

## SwanLab 实验记录

运行 `uv sync --locked` 同步依赖。`configs/swanlab.yaml` 配置实验项目。可通过 `.env` 或进程环境覆盖，下表所列环境变量优先于 YAML，进程环境优先于 `.env`。

| 配置项 | 默认值 | 环境变量及说明 |
| --- | --- | --- |
| `project` | `data-intelligence-work` | `DATA_INTELLIGENCE_SWANLAB_PROJECT`，SwanLab 项目名 |
| `workspace` | `null` | `DATA_INTELLIGENCE_SWANLAB_WORKSPACE`，省略时使用个人工作空间 |
| `mode` | `auto` | `DATA_INTELLIGENCE_SWANLAB_MODE`，有密钥时在线记录，无密钥时离线记录。也可设为 `online`、`offline` 或 `disabled` |

将 `.env.example` 作为模板，在被 Git 忽略的 `.env` 中填写 `DATA_INTELLIGENCE_SWANLAB_API_KEY`，也可以通过进程环境设置。在线记录使用官方 SwanLab 服务。每轮记录训练和验证的 Loss、Accuracy、Macro-F1、学习率及耗时。固定验收完成后，同一实验追加测试指标，以及自研和 CAM++ 在剧情中的正确、误判和待确认数量。

自研模型的 SwanLab 日志位于 `outputs/reports/speaker_custom/<run_id>/swanlab/`，本地图表由同一运行的 `history.json` 生成。
