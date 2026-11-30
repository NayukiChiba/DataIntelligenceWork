# 命令行参数

在仓库根目录运行命令。项目参数写在 `-m main` 或对应子命令之后。`--extra` 是 uv 的参数，写在 `-m main` 前，用于安装和启用指定的可选依赖。复跑时也可在 `-m main` 前加 `--locked`，要求使用现有的 `uv.lock`。

| 命令 | 用途 |
| --- | --- |
| `uv run -m main` | 启动 HTTP 服务 |
| `uv run -m main serve` | 显式启动 HTTP 服务 |
| `uv run -m main tui` | 启动终端界面 |
| `uv run -m main collect` | 采集和整理中文角色语音 |
| `uv run --extra alignment -m main split-dialogues` | 本地切分旅行者和派蒙的对话 |
| `uv run --extra quality -m main analyze-quality` | 检查语音数据并生成质量报告 |
| `uv run --extra quality -m main prepare-samples` | 构造正式说话人样本并划分数据集 |
| `uv run --locked --extra analysis -m main analyze-data` | 分析正式样本并导出图表 |
| `uv run --locked --extra training -m main train-speaker` | 训练和评估说话人 CNN |
| `uv run --locked --extra training -m main predict-speaker AUDIO` | 调用最佳模型识别说话人 |

## 帮助

主命令和各子命令均支持 `-h` 和 `--help`。帮助会打印用法并以状态码 `0` 退出。例如 `uv run -m main -h` 列出所有子命令，`uv run -m main split-dialogues -h` 列出切分参数。命令行解析错误返回 `2`。

## 启动 HTTP 服务

`uv run -m main` 和 `uv run -m main serve` 都接受以下参数。参数只覆盖本次启动。

| 参数 | 默认值 | 取值和作用 |
| --- | --- | --- |
| `--host HOST` | `app.yaml` 的 `api.host`，初始为 `127.0.0.1` | 监听的主机名或 IP 地址 |
| `--port PORT` | `app.yaml` 的 `api.port`，初始为 `8000` | 监听端口，取 1 到 65535 的整数 |

```bash
uv run -m main serve --host 127.0.0.1 --port 9000
```

## 终端界面

`tui` 支持帮助参数。数据目录和本地词条导入目录由[运行配置](./configuration.md)提供。

## 语音采集

`collect` 支持下列参数。命令行中显式指定的相对路径以当前工作目录为基准。

| 参数 | 默认值 | 取值和作用 |
| --- | --- | --- |
| `--output-dir PATH` | 数据集的 `raw/` | 指定标注、覆盖报告、来源快照和音频目录。若指定的路径在配置的数据集内，须位于 `raw/`；也可指定独立的外部输出目录 |
| `--offline-pages` | 关闭 | 读取已保存的词条和名称快照。完全离线重放时同时使用 `--metadata-only` |
| `--metadata-only` | 关闭 | 生成标注与覆盖报告，复用已有本地音频并跳过音频下载 |
| `--saved-pages DIR` | 省略，不导入本地词条 | 从指定目录导入按 ID 命名的词条，例如 `90.json`。同目录的 `character_names.json` 优先用于名称映射 |

采集结果的状态码和操作示例见[语音采集与标注](./voice-collection.md#采集命令)。

## 对话切分

运行切分需要 uv 的 `--extra alignment`。

| 参数 | 默认值 | 取值和作用 |
| --- | --- | --- |
| `--output-dir PATH` | 数据集的 `interim/segments/` | 指定切片、逐轮标注和覆盖报告的输出目录。数据集内可使用 `interim/` 下的独立目录；也可指定数据集外的试切目录 |
| `--limit N` | 全部对话 | 仅切分源清单中符合条件的前 N 段录音，取正整数 |

用独立的输出目录试切可避免覆盖标准目录中的完整清单。

```bash
uv run --extra alignment -m main split-dialogues --output-dir outputs/trial_segments --limit 5
```

## 质量分析

`analyze-quality` 支持帮助参数。运行分析需要 uv 的 `--extra quality`。命令从数据集的 `raw/voices.jsonl` 和 `interim/segments/turns.jsonl` 读取清单，在 `interim/quality/` 写出报告。抽样名额、时长阈值、解码并发和超时由[运行配置](./configuration.md#质量分析配置)管理。

退出状态码 `0` 表示检查与报告输出完成，发现的问题见明细。清单、解码器或报告无法打开或写入时返回 `1`。结果格式和试听步骤见[语音数据质量分析](./data-quality.md)。

## 样本构造

`prepare-samples` 支持帮助参数，运行需要 uv 的 `--extra quality`。输入目录与筛选参数取自 [运行配置](./configuration.md#样本构造配置)。生成成功时返回 `0`，输入不可读、任务已有实例、没有合格样本或写入失败时返回 `1`。结果路径见[数据处理与样本构造](./sample-preparation.md)。

## 数据分析

`analyze-data` 支持帮助参数，运行需要 uv 的 `--extra analysis`。命令读取正式样本清单及其配套摘要，根据 SHA-256 核对版本，再按集合和来源计算样本数量、角色覆盖、时长和角色分布差异。分布差异使用总变差距离，即各角色占比绝对差之和的二分之一。

默认在 `outputs/figures/data_analysis/` 导出样本规模、角色样本量、时长和来源构成四张图。在 `outputs/data_analysis.json` 保存统计、输入指纹和图表路径。输出根目录可在[运行配置](./configuration.md#本地产物)中设置。成功返回 `0`，清单不可读、校验失败或写入失败时返回 `1`。

## 说话人训练与调用

两条命令使用 uv 的 `--extra training`。PyTorch、TorchAudio 及绘图和解码依赖均随 `uv.lock` 固定。训练参数来自 [YAML 配置](./configuration.md#说话人训练配置)。

| 命令 | 参数 | 默认值及用途 |
| --- | --- | --- |
| `train-speaker` | `--resume PATH` | 省略时启动新运行。指定某次运行的 `last.pt` 时，从最后完整轮次续训 |
| `predict-speaker` | `AUDIO` | 必填。待识别的 WAV 或 MP3 文件 |
| `predict-speaker` | `--segments PATH` | 省略时识别整条单段录音。提供 JSONL 时按已有时间轴识别每句 |
| `predict-speaker` | `--checkpoint PATH` | 省略时加载最近完成训练的最佳权重。也可直接指定某次运行的 `best.pt` |

预测结果使用 JSON。时间轴格式、训练曲线和报告位置见[逐句说话人识别](./speaker-recognition.md#训练与模型调用)。

已用 `uv.lock` 核对并安装同版本 CUDA wheel 的环境，可以在 `uv run` 后加
`--no-sync` 直接使用现有虚拟环境。此选项适用于官方索引下载不稳定时手动验证过的环境。
