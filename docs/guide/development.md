# 开发与文档

## 开发环境

项目使用 Python 3.12。`pyproject.toml` 声明版本约束，`.python-version` 供 uv 选择解释器，Ruff 以 Python 3.12 为目标版本。

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
```

## 项目结构

| 位置 | 职责 |
| --- | --- |
| `main.py` | uv 统一启动入口 |
| `src/launchers/` | CLI、TUI、Web 和命令参数 |
| `src/api/` | Python 接口导出、FastAPI 应用和 HTTP 路由 |
| `src/domain/` | 语音数据模型和说话人规则 |
| `src/application/` | 采集和查询用例，以及依赖的抽象接口 |
| `src/infrastructure/` | BWIKI 采集和本地数据存储 |
| `configs/` | YAML 运行配置和 Python 配置接口 |

项目采用洋葱架构。应用层依赖领域层，并定义用例所需的抽象接口。基础设施层实现这些接口，语音服务由 `src.api` 组装。子命令注册、参数定义和校验集中在 `src/launchers/arguments.py`。

## 本地预览文档

VitePress 的源码、npm 配置和锁文件都位于 `docs/`。使用 Node.js 22 或更高版本，从仓库根目录运行。

```bash
cd docs
npm ci
npm run docs:dev
```

## 构建与发布

在 `docs/` 目录运行。

```bash
npm run docs:build
npm run docs:preview
```

构建产物输出到 `docs/.vitepress/dist/`。本地构建默认使用 `/` 作为站点基路径，可通过 `DOCS_BASE` 指定其他路径。

在仓库的 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。文档工作流在 Pull Request 中验证构建，并在 `main` 分支更新文档或工作流时构建、发布。也可在 Actions 页面手动运行「发布文档」。部署时会按仓库名设置站点基路径。[GitHub Pages 文档地址](https://nayukichiba.github.io/DataIntelligenceWork/)
