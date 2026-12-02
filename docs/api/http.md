# HTTP API

运行 `uv run -m main serve` 后，FastAPI 默认监听 `127.0.0.1:8000`，ASGI 应用为 `src.api.asgi:app`。Windows 悬浮窗启动时，终端会显示配套 API 的临时环回地址。服务的 `/docs` 提供 Swagger 调试界面，`/openapi.json` 提供接口定义。

## 实时说话人识别

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/speaker/live/settings` | 返回 `sample_rate_hz`、`window_ms` 和 `hop_ms`，默认是 16000、3000 和 1000 |
| `POST /api/speaker/live` | 接收 1 至 4 秒的单声道、16 位小端 PCM，采样率取上一接口，内容类型为 `application/octet-stream` |

请求体直接传 PCM 字节，省略 WAV 文件头。响应字段包括 `state`、`speaker_en`、`speaker_name`、`confidence` 和 `model_run`。状态为 `silence` 时跳过模型，为 `unknown` 时返回分数并将角色留空，为 `detected` 时返回已通过置信度阈值的角色。缺少中文映射时仍返回英文角色标签。

内容类型有误返回 415，音频超长返回 413，采样字节不完整或长度不足返回 422，新请求与模型推理冲突时返回 409，模型或运行设备不可用时返回 503。接口优先使用已发布的 CAM++ 实时分类头，无实时分类头时读取最近一次完成训练的 CNN 权重。

将前端构建产物放到 `configs/paths.yaml` 的 `frontend_dist_dir`。该目录包含 `index.html` 时，Web 服务在同一地址提供页面和 API，前端可使用以下相对路径发出请求。

## `GET /health`

检查服务是否运行，返回 `{"status":"ok"}`。

## `GET /api/voices`

查询语音标注。按角色和说话人同时筛选时，返回同时满足两个条件的记录。

| 查询参数 | 默认值 | 说明 |
| --- | --- | --- |
| `character` | 任意角色 | 按中英文角色名精确筛选，例如 `旅行者` 或 `Aether` |
| `speaker` | 任意说话人 | 匹配中英文说话人名，例如 `派蒙` 或 `Paimon`，可查到其参与的多人对话 |
| `offset` | `0` | 从第几条匹配记录开始，最小值为 `0` |
| `limit` | `50` | 每页记录上限，可取 `1` 到 `500` |

响应包含 `items`、匹配总数 `total` 和此次分页参数 `offset`、`limit`。`items` 中的条目与本地 `voices.jsonl` 格式一致，字段说明见[语音采集与标注](../guide/voice-collection.md)。数据清单尚未生成时返回 `404`，查询参数校验失败时返回 `422`。

```bash
curl --get 'http://127.0.0.1:8000/api/voices' \
  --data-urlencode 'character=旅行者' \
  --data-urlencode 'speaker=派蒙' \
  --data-urlencode 'limit=10'
```

## `GET /api/voices/coverage`

返回最近一次采集报告，内容来自 `coverage.json`。常用字段包括 `annotationRows`、`downloadedFiles`、`pagesByStatus`、`pages` 和 `downloadErrors`。报告尚未生成时返回 `404`。

## `GET /api/voices/{voice_id}/audio`

`voice_id` 取查询结果中一条标注的 `id`。接口返回已下载的本地音频，并支持使用 `Range` 请求部分内容。可将路径作为前端音频播放器的来源。

找到音频时返回 `200`，有效的范围请求返回 `206`。找不到记录或对应音频时返回 `404`。ID 格式须为 24 位小写十六进制字符，校验失败时返回 `422`。

## `POST /api/voices/collect`

请求体为 JSON 对象，可传入 `{}` 使用全部默认值。

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `offlinePages` | 布尔值 | `true` | 读取采集快照。设为 `false` 且未指定导入目录时从观测枢在线获取 |
| `metadataOnly` | 布尔值 | `false` | 设为 `true` 时生成标注和覆盖报告，并复用已有音频文件 |
| `includeSavedPages` | 布尔值 | `true` | 已设置 `saved_wiki_pages_dir` 时，读取该目录的词条 JSON |

```bash
curl 'http://127.0.0.1:8000/api/voices/collect' \
  --header 'Content-Type: application/json' \
  --data '{"offlinePages":true,"metadataOnly":true}'
```

请求在采集完成后返回 `complete` 和 `coverage`。采集产出部分结果时，仍返回 `200`，`complete` 为 `false`，缺项通过 `coverage` 查看。`offlinePages` 只控制页面来源，配合 `metadataOnly: true` 可同时限制音频为本地文件。

已有采集任务时返回 `409`。语音索引无法读取或解析时返回 `503`。JSON 请求校验失败时返回 `422`。
