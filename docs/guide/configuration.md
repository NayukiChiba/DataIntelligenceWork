# 运行配置

运行时配置保存在根目录的 `configs/`。`configs/configs.py` 加载 YAML，并以 `PATHS` 和 `APP_CONFIG` 向 Python 模块提供配置。

```python
from configs.configs import APP_CONFIG, PATHS

dataset_dir = PATHS.voice_dataset_dir
port = APP_CONFIG.api.port
```

## 路径配置

`configs/paths.yaml` 中的相对路径基于仓库根目录解析。

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `voice_dataset_dir` | `datasets/genshinObservatoryVoices` | 观测枢语音、标注和覆盖报告所在目录 |
| `saved_wiki_pages_dir` | `.playwright-mcp` | HTTP 采集和 TUI 读取的本地词条 JSON 导入目录 |
| `frontend_dist_dir` | `frontend/dist` | Web 服务挂载的前端构建产物目录 |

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
