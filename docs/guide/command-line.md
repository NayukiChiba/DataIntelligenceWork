# 命令行参数

在仓库根目录运行命令。项目参数写在 `-m main` 或对应子命令之后。`--extra` 是 uv 的参数，写在 `-m main` 前，用于安装和启用指定的可选依赖。

| 命令 | 用途 |
| --- | --- |
| `uv run -m main` | 启动 HTTP 服务 |
| `uv run -m main serve` | 显式启动 HTTP 服务 |
| `uv run -m main tui` | 启动终端界面 |
| `uv run -m main collect` | 采集和整理中文角色语音 |
| `uv run --extra alignment -m main split-dialogues` | 本地切分旅行者和派蒙的对话 |
| `uv run --extra quality -m main analyze-quality` | 检查语音数据并生成质量报告 |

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
| `--output-dir PATH` | 数据集的 `raw/` | 指定标注、覆盖报告、缓存和音频的输出目录。若指定的路径在配置的数据集内，须位于 `raw/`；也可指定独立的外部输出目录 |
| `--offline-pages` | 关闭 | 从本地词条缓存或导入目录读取页面。若需禁止该次采集下载音频，同时使用 `--metadata-only` |
| `--metadata-only` | 关闭 | 生成标注与覆盖报告，复用已有本地音频并跳过音频下载 |
| `--saved-pages DIR` | 省略，不导入本地词条 | 指定已存在的目录，从中导入按词条 ID 命名的 JSON，例如 `90.json` |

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
