"""验证模块配置覆盖顺序和敏感字段隔离。"""

from dataclasses import replace
from pathlib import Path

import pytest

from configs import paths
from configs._loader import load_config
from configs.configs import VoiceConfig


def test_swanlab_config_prefers_process_environment_and_excludes_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """只公开 YAML 声明的字段，进程环境覆盖 dotenv。"""
    (tmp_path / "swanlab.yaml").write_text(
        "project: speaker\nworkspace: null\nmode: auto\n", encoding="utf-8"
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATA_INTELLIGENCE_SWANLAB_PROJECT=local-project\n"
        "DATA_INTELLIGENCE_SWANLAB_MODE=offline\n"
        "DATA_INTELLIGENCE_SWANLAB_API_KEY=test-only\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATA_INTELLIGENCE_SWANLAB_PROJECT", "environment-project")
    monkeypatch.delenv("DATA_INTELLIGENCE_SWANLAB_MODE", raising=False)
    monkeypatch.delenv("DATA_INTELLIGENCE_SWANLAB_WORKSPACE", raising=False)
    config = load_config(
        "swanlab.yaml",
        paths=replace(paths, config_dir=tmp_path, env_file=env_file),
        env_prefix="DATA_INTELLIGENCE_SWANLAB_",
    )
    assert config == {
        "project": "environment-project",
        "workspace": None,
        "mode": "offline",
    }
    with pytest.raises(TypeError):
        config["mode"] = "online"


def test_acquisition_config_preserves_types_and_freezes_nested_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模块读取结构化的环境变量，并返回可供采集器直接使用的配置。"""
    prefix = "DATA_INTELLIGENCE_ACQUISITION_"
    monkeypatch.setenv(f"{prefix}DOWNLOAD_WORKERS", "2")
    monkeypatch.setenv(f"{prefix}BLOCKED_STATUSES", "[403, 429]")
    monkeypatch.setenv(f"{prefix}CHARACTER_NAMES_FALLBACKS", "{宠物: Pet}")
    settings = VoiceConfig(
        **load_config(
            "acquisition.yaml",
            paths=replace(paths, env_file=tmp_path / ".env"),
            env_prefix=prefix,
        )
    )
    assert settings.download_workers == 2
    assert settings.blocked_statuses == (403, 429)
    assert settings.character_names_fallbacks == {"宠物": "Pet"}
    with pytest.raises(TypeError):
        settings.character_names_fallbacks["宠物"] = "Other"
