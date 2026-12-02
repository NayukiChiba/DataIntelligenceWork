# 配置管理

## 按模块组织配置

把可调参数放在仓库根目录的 `configs/`。按模块职责和使用入口拆分 YAML，文件名采用 `snake_case`，并能说明所属模块。训练、API、评估等职责分别维护。由同一模块读取、一起修改的字段可以放在同一个文件中，字段较多时再按用途嵌套分段。

`modules_1` 和 `modules_2` 是不同模块的代指，例如训练模块和 API 模块。数字后缀仅用于区分示例，实际文件以模块职责命名。

```text
configs/
├── __init__.py       # 显式加载并导出模块配置
├── _loader.py        # 通用 YAML 加载与路径解析
├── paths.yaml        # 配置目录、dotenv 和输入输出路径
├── modules_1.yaml    # 某个模块的配置
└── modules_2.yaml    # 另一职责模块的配置
```

## 加载和公开导出

- YAML 是字段和非敏感默认值的唯一维护位置。加载器直接读取文件中的字段，让新增字段随 YAML 生效。模块在使用配置时校验自身的业务约束。
- `configs/__init__.py` 只负责调用加载器并显式导出各配置对象。先加载并公开导出 `paths`，再加载各模块的 YAML。载入、覆盖和路径解析由通用加载器负责。
- 调用方直接导入所属模块的只读配置。需要路径的调用方直接使用 `from configs import paths`，例如用 `paths.output_dir` 取得输出目录。

## 路径与环境变量

- `paths.yaml` 集中管理配置目录、dotenv 文件以及运行时的输入输出路径。加载器通过配置包的位置找到这份引导文件，将其中的路径解析为 `Path`。相对路径以仓库根目录为基准，也可以在 YAML 中填写绝对路径。
- 模块配置的覆盖顺序为 YAML 默认值、`.env`、进程环境变量。显式启动参数在调用层应用，优先级最高。环境变量使用项目自己的前缀，字段映射记录在使用文档中。
- 工作空间、项目名等非敏感标识可直接写入对应模块的 YAML。密钥和令牌从环境变量、被 Git 忽略的 `.env` 或部署环境的密钥管理读取。`.env.example` 只列空值或无敏感信息的示例。

## 变更方式

| 变更 | 修改位置 |
| --- | --- |
| 调整参数默认值或给现有模块增加字段 | 编辑所属模块的 YAML |
| 调整配置目录、dotenv 或输入输出路径 | 编辑 `configs/paths.yaml` |
| 增加独立模块的配置 | 新建该模块的 YAML，并在 `configs/__init__.py` 添加加载和导出声明 |

配置在导入时读取。修改后，运行新进程或重启 notebook kernel 获取新配置。若项目提供热重载，应先校验新配置再替换当前快照，一次处理过程使用同一份配置。

## 示例

`configs/modules_1.yaml`

```yaml
seed: 42
batch_size: 32
```

`configs/modules_2.yaml`

```yaml
timeout_seconds: 5
retry:
  max_attempts: 3
```

`configs/paths.yaml`

```yaml
config_dir: configs
env_file: .env
data_dir: var/data
output_dir: var/output
```

在 `configs/__init__.py` 中声明公开配置。

```python
from ._loader import load_config, load_paths

paths = load_paths("paths.yaml")
modules_1_config = load_config("modules_1.yaml", paths=paths)
modules_2_config = load_config("modules_2.yaml", paths=paths)

__all__ = ["modules_1_config", "modules_2_config", "paths"]
```

调用方导入所需对象。

```python
from configs import modules_1_config, modules_2_config, paths

batch_size = modules_1_config.batch_size
max_attempts = modules_2_config.retry.max_attempts
output_dir = paths.output_dir
```
