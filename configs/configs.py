"""加载项目 YAML，并导出已解析的运行时配置。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yaml import safe_load

CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CONFIG_DIR.parent


@dataclass(frozen=True)
class PathsConfig:
    """语音数据、浏览器导出文件和前端构建产物的绝对路径。"""

    voice_dataset_dir: Path
    saved_wiki_pages_dir: Path
    frontend_dist_dir: Path


@dataclass(frozen=True)
class ApiConfig:
    """API 服务的监听参数。"""

    host: str
    port: int

    def __post_init__(self) -> None:
        if not self.host.strip() or not 1 <= self.port <= 65535:
            raise ValueError("app.yaml 中的 API 监听地址或端口无效")


@dataclass(frozen=True)
class VoiceConfig:
    """观测枢请求与音频下载参数。"""

    observatory_page_api: str
    observatory_index_id: int
    character_names_origin: str
    character_names_cache_seconds: int
    user_agent: str
    page_delay_seconds: float
    page_timeout_seconds: float
    audio_delay_seconds: float
    audio_timeout_seconds: float
    download_workers: int
    blocked_statuses: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.character_names_cache_seconds < 0:
            raise ValueError("app.yaml 中的角色名缓存时间不能小于零")
        if min(self.page_delay_seconds, self.audio_delay_seconds) < 0:
            raise ValueError("app.yaml 中的请求间隔不能小于零")
        if (
            min(
                self.page_timeout_seconds,
                self.audio_timeout_seconds,
                self.download_workers,
            )
            <= 0
        ):
            raise ValueError("app.yaml 中的请求超时和下载并发数必须大于零")


@dataclass(frozen=True)
class AppConfig:
    """项目运行时配置。"""

    api: ApiConfig
    voices: VoiceConfig


def load_yaml(filename: str) -> dict[str, Any]:
    """读取一个 YAML 配置文件，检查根节点格式。"""
    with (CONFIG_DIR / filename).open(encoding="utf-8") as file:
        content = safe_load(file)
    if not isinstance(content, dict):
        raise ValueError(f"{filename} 的根节点必须是配置映射")
    return content


def load_paths() -> PathsConfig:
    """以仓库根目录解析 YAML 中的相对路径。"""
    return PathsConfig(
        **{
            key: (PROJECT_ROOT / value).resolve()
            for key, value in load_yaml("paths.yaml").items()
        }
    )


def load_app_config() -> AppConfig:
    """把应用 YAML 装载为各模块可直接使用的配置对象。"""
    config = load_yaml("app.yaml")
    voices = config["voices"]
    voices["blocked_statuses"] = tuple(voices["blocked_statuses"])
    return AppConfig(api=ApiConfig(**config["api"]), voices=VoiceConfig(**voices))


PATHS = load_paths()
APP_CONFIG = load_app_config()
