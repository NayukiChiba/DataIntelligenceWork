# 启动项目

项目要求 Python 3.12，使用 uv 管理依赖。以下命令均在仓库根目录执行。

| 命令 | 用途 |
| --- | --- |
| `uv run -m main` | 按默认配置启动 HTTP 服务 |
| `uv run -m main -h` | 查看子命令和参数 |
| `uv run -m main tui` | 在终端浏览语音标注和整理本地数据 |
| `uv run -m main collect -h` | 查看采集参数 |

运行 `uv sync --locked` 可安装项目运行依赖和默认的 `dev` 开发依赖。启动方式和参数见[命令行参数](./command-line.md)。

## Web 服务

FastAPI 服务默认监听 `127.0.0.1:8000`，提供语音采集、查询和播放接口。

可以为单次启动覆盖监听地址和端口。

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
