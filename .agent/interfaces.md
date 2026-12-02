# 对外接口与兼容性

## API 分类与存放位置

以下路径以 `src/record_service/` 为基准。

| 类别 | 位置 | 示例与调用方 |
| --- | --- | --- |
| 对外 Python API | `api/__init__.py` | 显式导出 `create_record_service`、`RecordResult`、`RecordNotFoundError`，供其他包或工具导入 |
| 对外 HTTP API | `api/http/routes/` | `records.py` 中的 `GET /api/v1/records/{record_id}`，供客户端调用 |
| HTTP 请求和响应模型 | `api/http/schemas/` | `records.py` 中的 `CreateRecordRequest` 和 `RecordResponse` |
| 仅项目内部使用的应用 API | `application/use_cases/`、`application/ports/` | `GetRecord` 供项目入口调用，`RecordRepository` 供基础设施层实现 |
| 仅接口层使用的组装代码 | `api/_wiring.py` | 读取配置，创建仓库和用例，供 Python 工厂和 HTTP 应用复用 |

内部 API 通常以 Python 接口供本项目调用。确有内部 HTTP 消费方时，将路由放在 `api/http/internal/`，使用独立路由前缀和访问控制，只向授权的内部调用方开放。

## 调用示例

外部 Python 调用方从包的公开入口导入服务与异常。

```python
from record_service.api import RecordNotFoundError, create_record_service

service = create_record_service()
try:
    result = service.get_record(record_id="record_123")
except RecordNotFoundError:
    print("记录不存在")
else:
    print(result.record_id)
```

同一能力通过 HTTP 暴露时，请求为 `GET /api/v1/records/record_123`。API 层校验 `record_id` 后调用同一用例。找到记录时返回约定的响应字段，缺失时将 `RecordNotFoundError` 映射为 HTTP 404。若既有 JSON 契约使用 `recordId`，由响应模型从内部的 `record_id` 映射到该字段。

内部接口可以写在 `application/ports/record_repository.py`，供用例和基础设施之间调用。应用层使用以下协议，基础设施层可以分别提供数据库实现和用于测试的内存实现。

```python
from typing import Protocol

from record_service.domain.record import Record


class RecordRepository(Protocol):
    """定义查找记录所需的存储能力。"""

    def get(self, record_id: str) -> Record | None:
        """按编号查找记录。

        Args:
            record_id: 用例已校验的记录编号。

        Returns:
            匹配的记录。编号不存在时返回 None。
        """
        ...
```

## 变更规则

- 对外导出通过 `api/__init__.py` 明确维护。内部用例、存储接口和组装细节保留在各自模块。
- 在接口层校验参数类型、必填字段和协议格式。涉及业务状态的约束交给用例或领域模型。
- 修改公开接口前核对参数名、默认值、响应结构和错误语义。必须引入破坏性变更时，按项目版本约定提供迁移说明，并同时更新调用示例。
