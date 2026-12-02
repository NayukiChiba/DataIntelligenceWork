# 启动项目

## 准备环境

先安装 uv，再从仓库根目录运行以下命令。uv 会根据 `.python-version` 选择 Python 3.12，并根据 `uv.lock` 安装依赖。

```bash
uv python install 3.12
uv sync --locked
```

PyTorch 与 TorchAudio 使用官方 cu128 索引。训练默认优先选用可用的 CUDA，可以在 `configs/speaker_training.yaml` 中明确指定设备。Web、终端界面和帮助命令可在无 CUDA 设备的环境中运行。

## 选择入口

| 命令 | 用途 |
| --- | --- |
| `uv run -m main` | 按默认配置启动 HTTP 服务 |
| `uv run -m main -h` | 查看全部命令，添加子命令名可查看该命令的参数 |
| `uv run -m main tui` | 在终端浏览语音标注和整理本地数据 |
| `cargo run --locked --manifest-path desktop/Cargo.toml` | 在 Windows 启动系统音频识别悬浮窗 |

需要严格使用锁定的依赖时，把 `--locked` 放在 `uv run` 后面。命令参数的默认值和退出状态见[命令行参数](./command-line.md)。

桌面端需要先构建 Vue 前端并准备模型权重，见[实时说话人悬浮窗](./speaker-overlay.md)。

## Web 服务

FastAPI 服务默认监听 `127.0.0.1:8000`。启动后访问 `/health` 检查进程，访问 `/docs` 使用 FastAPI 自带的 Swagger 调试接口。根路由会加载配置的前端构建产物，产物缺失时跳转到 Swagger。语音查询和播放需要先准备本地数据。

默认端口由 `configs/web.yaml` 管理。可以为单次启动覆盖监听地址和端口，到终端按 `Ctrl+C` 停止服务。

```bash
uv run -m main serve --host 127.0.0.1 --port 9000
```

服务接入方式见 [HTTP API](../api/http.md)。项目文档使用 VitePress 预览，见[本地预览文档](./development.md#本地预览文档)。

## 终端界面

```bash
uv run -m main tui
```

按角色或说话人筛选标注，选中一行即可查看台词和音频路径。可用上一页、下一页浏览记录，按 `F5` 刷新。列表聚焦时，按 `q` 退出。

「整理本地标注」使用已保存的观测枢词条和本地音频更新标注及覆盖报告。命令行采集和词条导入见[语音采集与标注](./voice-collection.md)。

## 数据和模型命令

已有某个阶段的产物时，可直接从下一阶段运行。下表按首次运行的常用顺序列出命令。在相应的子命令后加 `-h` 查看参数。

| 阶段 | 命令 | 主要输入和输出 |
| --- | --- | --- |
| 数据获取 | `uv run -m main collect` | 从观测枢采集或导入本地快照，在 `raw/` 保存语音及标注 |
| 数据预处理 | `uv run -m main split-dialogues` | 从原始对话生成逐句切片。首次运行会按需下载对齐模型 |
| 数据预处理 | `uv run -m main analyze-quality` | 检查原始语音和切片，在 `interim/quality/` 写出质量报告 |
| 数据处理 | `uv run -m main prepare-samples` | 使用原始标注、切片和复核结果，在 `processed/` 生成训练、验证和测试集 |
| 数据处理 | `uv run -m main analyze-data` | 读取正式样本，输出统计和图表 |
| 模型训练 | `uv run -m main train-speaker` | 读取正式样本，在 `outputs/` 写出最佳权重、指标和曲线 |
| 模型调用 | `uv run -m main predict-speaker path/to/audio.wav` | 默认加载最近一次完整训练的最佳权重，输出角色和置信度 |

数据与产物目录可在 [运行配置](./configuration.md) 中查看。模型调用支持已有逐句时间轴，输入格式见[模型调用指南](./speaker-inference.md)。
