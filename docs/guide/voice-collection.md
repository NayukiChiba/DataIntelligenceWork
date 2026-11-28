# 语音采集与标注

项目从米游社观测枢的角色索引读取已上线的角色词条，只采集「配音展示」中的汉语台词和音频。旅行者的元素词条链接到空、荧各自的配音展示，按配音词条 ID 去重。覆盖报告记录取得的范围和缺项。[观测枢角色索引](https://baike.mihoyo.com/ys/obc/content/90/detail)

英文名按 ID 对齐简体中文和英文角色表。派蒙、奥兹等对话角色通过同一个台词 ID 下重复且一致出现的双语说话人前缀匹配。在线采集会在缓存到期后更新映射，离线时读取 `.cache/character_names.json`。未匹配的名字记录在 `coverage.json` 的 `missingEnglishNames` 中。[英文与简中角色数据来源](https://github.com/theBowja/genshin-db-dist)

## 采集命令

在仓库根目录运行。

```bash
uv run -m main collect
```

整理已有缓存时，可运行以下命令。需要导入观测枢词条 JSON 时，用 `--saved-pages` 指定存放文件的目录。

```bash
uv run -m main collect --offline-pages --metadata-only
```

| 参数 | 作用 |
| --- | --- |
| `--output-dir` | 指定输出目录，默认取 `configs/paths.yaml` 的 `voice_dataset_dir` |
| `--saved-pages` | 导入词条 JSON，文件名为 `<词条 ID>.json`，例如 `90.json` |
| `--offline-pages` | 词条只从缓存或导入目录读取，音频仍可下载 |
| `--metadata-only` | 生成标注和覆盖报告，并复用已有音频文件 |

采集可能产出部分结果。采集程序使用 `0` 表示完成，`2` 表示存在缺项，`1` 表示执行失败。具体缺项见覆盖报告。

词条已经缓存时，可运行 `uv run -m main collect --offline-pages` 补下载失败的音频。命令复用已下载的文件。

## 输出数据

观测枢数据默认输出到 `datasets/genshin_observatory_voices/`。此前收集的 BWIKI 数据位于 `datasets/genshin_voices/`。

| 路径 | 内容 |
| --- | --- |
| `voices.jsonl` | 每行一条语音标注，包含双语角色名、录音类型、台词、音频元数据和训练用途 |
| `coverage.json` | 角色和页面覆盖统计、各页缺项以及下载失败详情 |
| `audio/<英文名>/` | 说话人明确的单人录音，例如 `audio/Furina/` 和 `audio/Hu Tao/` |
| `audio/_dialogues/<英文名组合>/` | 多人录音，例如 `audio/_dialogues/Aether__Paimon/` |
| `audio/_unlabeled/` | 说话人或英文名待核对的录音 |
| `.cache/observatory/` | 按 ID 缓存观测枢角色词条 JSON |
| `.cache/character_names.json` | 从双语元数据生成的名称缓存 |

`audioPath` 相对于数据目录。`audioStatus` 为 `downloaded` 时可访问该文件。`pending` 表示有音频地址待下载，`failed` 表示本次下载失败，`not_provided` 表示页面未提供可用的中文音频地址。

## 标注字段

每行使用 UTF-8 JSON，当前 `schemaVersion` 为 `2`。

| 字段 | 说明 |
| --- | --- |
| `id`、`sourceUrl`、`audioUrl` | 稳定的标注 ID、来源页面和原始音频地址 |
| `character`、`characterEn` | 角色页中文名与英文名。旅行者行的英文名取当前版本 `Aether` 或 `Lumine` |
| `speaker`、`speakerEn` | 已确认的单一说话人中文或英文名。多人录音留空 |
| `speakers`、`speakersEn` | 出现的角色列表。英文名未知时对应位置留空 |
| `recordingMode` | `single` 单人、`mixed` 多人或 `unknown` 待核对 |
| `topic`、`scene`、`transcript` | 来源页的语音标题、场景和中文台词 |
| `dialogueGroupId`、`dialogueTurns` | 多人录音的对话组及按 `turnIndex` 排列的逐句标签，包含 `speaker`、`speakerEn` 和 `text` |
| `audioInfo` | 本地音频的 `durationMs`、`sampleRateHz`、`channels`、`sizeBytes`、`format` 和 `sha256`。解析异常见 `metadataError` |
| `training` | `eligible`、`speaker`、`groupId` 和 `exclusionReason`。含义见[逐句说话人识别](./speaker-recognition.md) |

## 说话人标注

`travelerVariant` 和 `travelerVariantEn` 区分空与荧。遇到旅行者与派蒙的对话时，采集器按台词前缀记录每轮说话人。多人录音保留整段音频，轮次的 `startMs` 和 `endMs` 在对齐音频前留空。

可用中文或英文角色名筛选记录。参见 [HTTP API](../api/http.md) 和 [Python API](../api/python.md)。
