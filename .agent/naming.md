# 命名规范

## Python 标识符

| 对象 | 格式 | 示例 |
| --- | --- | --- |
| 项目包、子包和模块文件 | `snake_case` | `record_service`、`data_access`、`record_repository.py` |
| 公开函数和方法 | `snake_case` | `create_record_service()`、`get_record()` |
| 内部函数、方法和模块 | 单个前导下划线加 `snake_case` | `_parse_record_id()`、`_reload_settings()`、`_loader.py` |
| 参数、变量和属性 | `snake_case` | `record_id`、`active_records`、`self.data_dir` |
| 类、异常类和类型别名 | `PascalCase` | `RecordService`、`RecordNotFoundError`、`RecordId` |
| 常量 | `UPPER_SNAKE_CASE` | `API_VERSION`、`CONFIG_DIR` |
| 项目维护的配置键、数据目录和缓存目录 | `snake_case` | `request_timeout_seconds`、`raw_records/`、`record_cache/` |

- 函数名写动作，类型名写所代表的对象。例如，`load_settings()` 表示读取配置，`AppSettings` 表示读取后的配置对象。
- 带单位的值在命名中标明单位，例如 `retry_delay_seconds` 和 `max_file_size_bytes`。可由配置调整的值在配置文件中用同样明确的键名维护。
- `__init__.py`、`__main__.py` 和 `__init__()` 等 Python 约定名称按语言规则书写。

## HTTP 和外部字段

- HTTP 路由名称和路径占位符使用 `snake_case`。路由名称默认沿用处理函数名。例如，`GET /api/v1/records/{record_id}` 对应 `get_record()`，路由名称为 `get_record`。
- 接口已发布时，继续使用契约规定的 HTTP 参数名、JSON 字段和文件格式字段。外部字段为 `recordId` 时，在接口层显式映射到 Python 的 `record_id`。
