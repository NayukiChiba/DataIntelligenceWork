"""按 YAML、dotenv 和进程环境读取模块配置。"""

import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from dotenv import dotenv_values
from yaml import safe_load

from ._paths import CONFIG_DIR, PROJECT_ROOT, PathsConfig


def load_yaml(filename: str, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """读取根节点为映射的 YAML 配置。

    Args:
        filename: 配置文件名。
        config_dir: 包含该文件的目录，默认使用项目配置包目录。
    Returns:
        YAML 字段及其原始值。
    Raises:
        OSError: 配置文件无法打开或读取。
        ValueError: YAML 根节点不是键值映射。
    """
    with (config_dir / filename).open(encoding="utf-8") as file:
        content = safe_load(file)
    if not isinstance(content, dict):
        raise ValueError(f"{filename} 的根节点必须是配置映射")
    return content


def load_paths() -> PathsConfig:
    """从配置包读取引导文件，将相对路径解析到仓库根目录。"""
    raw_paths = load_yaml("paths.yaml")
    saved_pages_dir = raw_paths.pop("saved_wiki_pages_dir", None)
    resolved_paths = {
        key: (PROJECT_ROOT / value).resolve() for key, value in raw_paths.items()
    }
    # 本地词条导入是可选的，保留 null，避免把它解释为某个目录。
    resolved_saved_pages = (
        (PROJECT_ROOT / saved_pages_dir).resolve()
        if saved_pages_dir is not None
        else None
    )
    return PathsConfig(**resolved_paths, saved_wiki_pages_dir=resolved_saved_pages)


def read_environment(env_file: Path) -> dict[str, str | None]:
    """合并 dotenv 和进程环境，进程环境优先。

    Args:
        env_file: 可选的 dotenv 文件路径。
    Returns:
        本次加载可见的环境变量，不修改当前进程环境。
    """
    # 保留 dotenv 字面值，例如令牌中的美元符号。
    saved = dotenv_values(env_file, interpolate=False) if env_file.is_file() else {}
    return {**saved, **os.environ}


def load_config(
    filename: str, *, paths: PathsConfig, env_prefix: str
) -> Mapping[str, Any]:
    """加载 YAML 中声明的字段并应用对应环境变量。

    Args:
        filename: 模块的 YAML 文件名。
        paths: 提供配置目录和 dotenv 路径。
        env_prefix: 模块环境变量前缀，包含分隔用的下划线。
    Returns:
        模块配置的只读映射。
    """
    config = load_yaml(filename, paths.config_dir)
    environment = read_environment(paths.env_file)
    # 仅覆盖 YAML 声明的字段，密钥等额外环境变量留在各自的读取入口。
    for key, default in config.items():
        override = environment.get(f"{env_prefix}{key.upper()}")
        if override is None:
            continue
        text = override.strip()
        # 字符串配置保持字面值，布尔值、数字、列表和映射按 YAML 解析。
        if isinstance(default, str) or default is None:
            config[key] = text or None
        else:
            config[key] = safe_load(text)
    return MappingProxyType({key: _freeze(value) for key, value in config.items()})


def _freeze(value: Any) -> Any:
    """递归冻结 YAML 中的列表和映射。"""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
