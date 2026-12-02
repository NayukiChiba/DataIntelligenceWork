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
    """读取一个 YAML 配置文件，检查根节点格式。"""
    with (config_dir / filename).open(encoding="utf-8") as file:
        content = safe_load(file)
    if not isinstance(content, dict):
        raise ValueError(f"{filename} 的根节点必须是配置映射")
    return content


def load_paths() -> PathsConfig:
    """以仓库根目录解析 YAML 中的相对路径。"""
    paths = load_yaml("paths.yaml")
    saved_dir = paths.pop("saved_wiki_pages_dir", None)
    return PathsConfig(
        **{key: (PROJECT_ROOT / value).resolve() for key, value in paths.items()},
        saved_wiki_pages_dir=(PROJECT_ROOT / saved_dir).resolve()
        if saved_dir is not None
        else None,
    )


def read_environment(env_file: Path) -> dict[str, str | None]:
    """合并 dotenv 和进程环境，保持进程值的优先级。"""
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
    for key in config:
        override = environment.get(f"{env_prefix}{key.upper()}")
        if override is not None:
            text = override.strip()
            config[key] = (
                text or None
                if isinstance(config[key], str) or config[key] is None
                else safe_load(text)
            )
    return MappingProxyType({key: _freeze(value) for key, value in config.items()})


def _freeze(value: Any) -> Any:
    """递归冻结 YAML 中的列表和映射。"""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
