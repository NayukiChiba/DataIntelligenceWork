# AGENTS.md

「从数据到智能」课程结课实践项目。Python 3.12，用 uv 管理依赖，Ruff 负责 lint 与格式化，文档位于 `docs/`（VitePress）。

开始处理任务前，阅读与改动相关的规范。目录和运行命令以本项目约定为准。

| 规范 | 适用事项 |
| --- | --- |
| [项目架构与组织](.agent/project-standards.md) | 模块职责、依赖方向和启动入口 |
| [对外接口与兼容性](.agent/interfaces.md) | 公开入口、输入输出和错误处理 |
| [配置管理](.agent/configuration.md) | 模块配置、加载顺序和路径解析 |
| [命名规范](.agent/naming.md) | 代码标识符、目录和外部字段 |
| [文档与代码注释](.agent/documentation.md) | 公开成员说明、文档字符串和注释 |
| [Git 提交规范](.agent/git-commits.md) | 提交主题、正文和页脚 |

## 项目技能

项目技能随仓库保存在 `.agent/skills/`。处理匹配的任务前，先阅读相应的 `SKILL.md`，再按需读取该技能目录中的参考文档。

| 技能 | 适用事项 |
| --- | --- |
| [SwanLab Skill](.agent/skills/swanlab-skill/SKILL.md) | 记录训练实验和查询 SwanLab 指标、日志与媒体 |

## 项目架构

项目采用洋葱架构。新增功能按职责放入对应层，依赖从外层指向内层，便于独立扩展业务、存储和对外接口。

```text
main.py                  # uv 统一启动入口
dashboard/               # Vue 3 实时识别界面
desktop/                 # Rust + Tauri 悬浮窗与 Windows 音频回环
src/
├── api/                 # Python 接口导出与 FastAPI 路由
├── launchers/           # CLI、TUI 和 Web 入口及 arguments/ 参数包
├── domain/              # 领域模型与核心业务规则
├── application/         # 应用用例和用例依赖的抽象接口
└── infrastructure/      # 文件、数据库、外部服务等接口实现
configs/
├── paths.yaml           # 数据、模型、输出等路径
├── web.yaml             # HTTP 监听参数
├── acquisition.yaml     # 采集来源和并发参数
├── alignment.yaml       # 对话切分模型和阈值
├── quality.yaml         # 质检与解码参数
├── sample_preparation.yaml  # 样本构造和划分参数
├── speaker_training.yaml   # 模型训练和调用参数
├── custom_ensemble.yaml    # 自研权重融合配置
├── live_speaker.yaml    # 系统音频采样窗口和无声阈值
├── swanlab.yaml         # 训练实验记录配置
├── configs.py           # 配置类型与已有聚合入口
└── __init__.py          # 导出各模块的运行配置
```

- `domain` 保持独立。`application` 依赖 `domain`，并声明用例需要的存储或外部服务接口。`infrastructure` 实现这些接口，由服务入口组装后注入用例。
- 领域、应用、基础设施和接口层按同一阶段拆包。`acquisition/` 负责采集，`preprocessing/` 负责切分和质检，`processing/` 负责样本构造和分析，`training/` 负责训练、评估和调用。训练用例从 `processed/samples.jsonl` 和对应音频读取训练、验证及测试输入。
- `src/infrastructure/training/` 按模型拆为 `cam/` 和 `custom/`，分别维护 CAM++ 基线和自研模型的训练与推理。`shared/` 提供公用的音频、样本、评分和产物接口。
- 接口层统一放在 `src/api/`。`src/api/__init__.py` 集中导出供 Python 调用的服务工厂、结果类型和异常。FastAPI 路由、请求和响应模型、输入校验及响应转换也放在这一层，业务处理通过 `src/application/` 的用例执行。
- 仓库只在根目录保留一个 `main.py`。`uv run -m main` 在 Windows 上启动悬浮窗及本地 API，其他平台默认启动 Web 服务。`uv run -m main serve` 启动独立 Web 服务，`uv run -m main tui` 打开终端界面。
- `src/launchers/` 下的 `cli.py` 分发命令，`desktop.py`、`tui.py` 和 `web.py` 分别管理桌面、终端和 Web 启动。命令注册、参数定义和参数校验统一在 `src/launchers/arguments/` 中维护，应用用例由 `src/api/` 组装。
- `src/api/asgi.py` 注册 FastAPI 路由并暴露 ASGI 应用 `src.api.asgi:app`。服务启动后须提供已注册的 HTTP 接口。
- `README.md` 保留课程原始结课要求，并提供简要启动命令。完整启动方式、配置和 API 在 `docs/` 中维护。

## 配置管理

- 运行时配置统一放在仓库根目录的 `configs/`，使用 YAML 管理。公共路径集中到 `paths.yaml`，新增配置按模块职责拆分，由 `configs/__init__.py` 显式导出。
- 运行时通过 `from configs import paths` 和各模块的 `*_config` 直接获取配置。已有调用仍可从 `configs.configs` 导入 `PATHS` 和 `APP_CONFIG`。模块参数按 YAML、`.env`、进程环境变量的顺序覆盖。密钥从 Git 忽略的 `.env` 或进程环境读取。
- 相对路径由 `pathlib` 基于项目根目录解析，保证从不同工作目录启动时指向同一位置。
- 语音数据集根目录由 `voice_dataset_dir` 配置。各阶段路径从 `PATHS.voice_data` 获取。采集快照和音频归入 `raw/`，切片、质检报告和校验过的模型归入 `interim/`，正式样本及训练、验证、测试清单归入 `processed/`。
- 数据命令从配置、原始快照、声明的模型和前一阶段的输出重放。随项目保留 `uv.lock`。识别和转码使用当次计算，临时文件随运行结束清理。
- 运行依赖统一写在 `[project]` 的 `dependencies` 中，开发工具写在 `[dependency-groups]` 的 `dev` 组中。使用 `uv sync --locked` 同步依赖。
- 本地产物根目录由 `outputs_dir` 配置，默认 `outputs/`。数据分析统计、图表、实验记录和演示录屏可纳入 Git。模型权重和 SwanLab 运行目录由 Git 忽略。
- `DataIntelligenceWork-reports/` 和 `DataIntelligenceWork-beamer/` 分别是实验报告和汇报的独立私有仓库。在其中工作前先阅读各自的 `AGENTS.md`。不要把私有仓库、课程材料、署名或编译产物提交到公开项目。

## 命名规范

- Python 包、模块、函数、方法、参数、属性和变量统一使用 `snake_case`，例如 `raw_voices.py` 和 `create_voice_service`。项目维护的 YAML 配置键和数据集目录名沿用同一规则。
- FastAPI 路由名称和路径占位符使用 `snake_case`。路由名称默认取处理函数名。
- 类名和类型别名使用大驼峰 `PascalCase`，例如 `VoiceService` 和 `VoiceRecord`。常量使用全大写下划线 `UPPER_SNAKE_CASE`，例如 `APP_CONFIG`。
- 已发布的 HTTP 参数、JSON 字段和文件格式字段沿用各自的接口契约。Python 代码需要访问这些字段时，使用显式别名或序列化映射。

## Python 文档字符串

- 每个类使用 Google 风格的中文文档字符串。首行概括实例的用途，有公开属性时在 `Attributes:` 中逐项说明，数据类和请求模型的字段也适用。[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings)
- 显式构造方法和带参数的公开方法用 `Args:` 说明参数。用 `Returns:`、`Yields:` 和 `Raises:` 说明适用的返回值、迭代结果和调用方需要处理的异常。各小节下缩进四个空格，并沿用签名中的类型提示。

## Git 提交规范

遵循 [Conventional Commits](https://www.conventionalcommits.org/zh-hans/)，格式：

```text
<type>(<scope>): <主题>

<正文>

<页脚>
```

**规则：**

- `type`：英文小写。常用 `feat` / `fix` / `docs` / `style` / `refactor` / `perf` / `test` / `build` / `ci` / `chore` / `revert`
- `scope`：英文小写，可选，表示改动范围，如 `data`、`model`、`docs`、`ci`
- 主题与正文：**中文**，简洁明确；主题不超过 50 字，结尾不加句号；主题与正文之间空一行
- 正文：用 Markdown 列表逐条说明改动点与原因，**至少 2 条**，每条一行保持简洁
- 页脚：关联 issue 用英文关键词，如 `Closes #123`、`Refs #45`；破坏性变更写 `BREAKING CHANGE: ...`

**写法（二选一，保证提交信息显示为分段落、带列表的结构）：**

```bash
# 1. 多个 -m，每个 -m 是一个段落
git commit -m "feat(data): 添加链家二手房数据爬取脚本" -m "- 支持按城市分区批量抓取房源列表页
- 增加请求间隔与重试机制，避免触发反爬

Closes #12"

# 2. heredoc 写入完整 Markdown 格式
git commit -F - <<'EOF'
feat(data): 添加链家二手房数据爬取脚本

- 支持按城市分区批量抓取房源列表页
- 增加请求间隔与重试机制，避免触发反爬

Closes #12
EOF
```

**示例：**

```text
fix(model): 修复特征分箱后评估指标异常的问题

- 分箱边界含 NaN 导致测试集编码越界，统一用 -1 填充
- 补充分箱逻辑的单测

Refs #34
```

保持简洁：正文只写"为什么"和必要的细节，每条一句话说清。
