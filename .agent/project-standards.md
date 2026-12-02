# 项目架构与组织

项目统一采用洋葱架构。Python 源码放在 `src/<project_name>/`，项目包名例如 `record_service`。运行配置放在仓库根目录的 `configs/`。

```text
.
├── configs/
│   ├── __init__.py                   # 显式加载并导出模块配置
│   ├── _loader.py                    # 通用 YAML 加载与路径解析
│   ├── modules_1.yaml                # 模块配置，按实际职责命名（文件名为代指）
│   └── paths.yaml                    # 配置目录、dotenv 和输入输出路径
└── src/
    └── record_service/
        ├── __init__.py
        ├── domain/                   # 领域模型、业务规则和领域异常
        ├── application/              # 用例、输入输出类型和依赖接口
        ├── infrastructure/           # 存储、文件和外部服务的实现
        ├── api/                      # 对外导出、协议适配和依赖组装
        └── launchers/                # 启动命令、参数注册和进程生命周期
```

| 位置 | 职责 | 示例 |
| --- | --- | --- |
| `domain/` | 定义业务实体、值对象和自身必须满足的约束 | `Record` 保证记录编号符合业务格式 |
| `application/` | 执行用例、协调业务步骤，并定义用例需要的依赖接口 | `GetRecord` 调用 `RecordRepository.get()` 查找记录 |
| `infrastructure/` | 实现应用层接口，处理文件、数据库和外部服务的协议及数据映射 | `SqlRecordRepository` 将数据库行转换成 `Record` |
| `api/` | 集中导出公开 Python 接口，定义 HTTP 路由及请求响应模型，并在组装处为用例注入依赖 | `create_record_service()` 读取配置并组装用例，HTTP 路由把查找失败映射为 404 |
| `launchers/` | 注册启动命令和参数，启动 CLI、TUI 或 Web 进程，管理退出和资源清理 | `serve` 调用 API 的应用工厂并启动服务 |
| 根目录 `configs/` | 按模块维护 YAML，集中解析路径，显式导出只读配置 | 通过 `from configs import modules_1_config, paths` 读取模块配置和公共路径 |

## 依赖和调用方向

- `domain` 保持独立。`application` 依赖 `domain`，并在应用层声明存储、时钟或外部服务接口。`infrastructure` 依赖接口定义并实现它们。
- `api` 的组装代码从根目录 `configs` 获取配置，创建基础设施实现并注入用例。领域和应用层通过参数或依赖接口获得所需的数据和能力。
- 启动层负责启动方式，接口层负责边界转换，用例负责执行流程。例如，HTTP 路由解析编号，`GetRecord` 查找记录，仓库实现读取数据库，HTTP 路由再生成响应。
- 启动参数集中定义。需要通过命令行覆盖配置时，由启动层把覆盖值交给 `configs` 合并。

## 按业务阶段组织

本项目的 Python 层直接位于 `src/` 下。领域、应用、基础设施和接口层各自使用相同的阶段包名。

| 子包 | 职责 |
| --- | --- |
| `acquisition/` | 采集、归档和读取原始语音 |
| `preprocessing/` | 对话对齐、切片和质量检查 |
| `processing/` | 正式样本的筛选、去重、划分和统计分析 |
| `training/` | 模型训练、评估和调用 |

阶段之间通过输入数据契约或用例接口衔接。训练用例由接口层注入正式清单读取和模型后端。API 的稳定导出位于 `src/api/__init__.py`。仓库唯一的 `main.py` 位于根目录，FastAPI 应用在 `src/api/asgi.py` 中组装。

训练基础设施按模型放在 `training/cam/` 和 `training/custom/`，共用的处理放在 `training/shared/`。训练与评估的 API 按模型组装，录音与实时路由统一选择已验收模型。

详见 [对外接口与兼容性](interfaces.md) 和 [配置管理](configuration.md)。
