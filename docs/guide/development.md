# 开发与文档

## 开发环境

项目使用 Python 3.12。`pyproject.toml` 声明版本约束，`.python-version` 供 uv 选择解释器，Ruff 以 Python 3.12 为目标版本。

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
```

## 运行测试

在仓库根目录执行 `uv run pytest` 运行全部测试，也可按目录运行。

| 命令 | 覆盖范围 |
| --- | --- |
| `uv run pytest tests/smoke` | CLI 帮助、HTTP 路由注册和 TUI 启动 |
| `uv run pytest tests/unit` | 语音标注、归档、词条解析、数据集锁及对话切分规则 |
| `uv run pytest tests/e2e` | 离线采集、本地服务启动、HTTP 筛选和音频范围读取 |

测试使用临时目录中的合成夹具。端到端测试监听本机环回地址，其余测试直接调用项目接口。切分单测用固定识别时间线验证音频区间。

## 项目结构

| 位置 | 职责 |
| --- | --- |
| `main.py` | uv 统一启动入口 |
| `src/launchers/` | `cli.py`、`tui.py` 和 `web.py` 三个启动入口 |
| `src/launchers/arguments/` | 命令注册、Web 监听参数、数据命令参数及校验 |
| `src/api/` | Python 接口导出、FastAPI 应用和 HTTP 路由 |
| `src/domain/` | 语音数据模型和说话人规则 |
| `src/application/` | 采集和查询用例，以及依赖的抽象接口 |
| `src/infrastructure/` | 观测枢采集和本地数据存储 |
| `configs/` | YAML 运行配置和 Python 配置接口 |

项目采用洋葱架构。应用层依赖领域层，并定义用例所需的抽象接口。基础设施层实现这些接口，由 `src.api` 组装可调用的语音用例。CLI 调用 `src.launchers.arguments.build_parser` 解析参数，负责命令分发、终端输出与退出码。

### 采集与训练的数据边界

| 模块 | 职责 |
| --- | --- |
| `src/domain/acquisition/` | 把站点词条转换为语音标注，确定归档目录和候选资格 |
| `src/application/acquisition/` | 定义采集接口、结果及异常，执行采集和本地查询 |
| `src/infrastructure/acquisition/` | 获取观测枢词条、角色名称及音频，归档原始数据 |
| `src/api/acquisition.py` | 组装上述模块，通过 `src.api.create_voice_service` 提供统一入口 |

切分通过原始语音只读接口获取标注和音频。质检和样本构造读取数据集清单和本地文件。训练阶段以 `processed/samples.jsonl` 和其引用的 WAV 为输入，按 `split` 字段选择训练、验证或测试集。[样本清单和字段说明](./sample-preparation.md#读取结果)

## 本地预览文档

VitePress 的源码、npm 配置和锁文件都位于 `docs/`。使用 Node.js 22 或更高版本，从仓库根目录运行。

```bash
cd docs
npm ci
npm run docs:dev
```

在浏览器打开 VitePress 在终端输出的地址，即可查看项目文档。

## 构建与发布

在 `docs/` 目录运行。

```bash
npm run docs:build
npm run docs:preview
```

构建产物输出到 `docs/.vitepress/dist/`。本地构建默认使用 `/` 作为站点基路径，可通过 `DOCS_BASE` 指定其他路径。

在仓库的 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。文档工作流在 Pull Request 中验证构建，并在 `main` 分支更新文档或工作流时构建、发布。也可在 Actions 页面手动运行「发布文档」。部署时会按仓库名设置站点基路径。[GitHub Pages 文档地址](https://nayukichiba.github.io/DataIntelligenceWork/)
