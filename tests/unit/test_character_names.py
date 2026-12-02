"""验证角色名称快照的读写和回退映射。"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from configs import acquisition_config
from src.infrastructure.acquisition.character_names import GenshinCharacterNames


def test_fallback_fills_missing_name_without_overwriting_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """离线读取时，已保存的快照映射优先。"""
    snapshot = tmp_path / "character_names.json"
    snapshot.write_text('{"示例":"Published"}', encoding="utf-8")
    settings = replace(
        acquisition_config,
        character_names_fallbacks={"示例": "Fallback", "咔库库": "Cacucu"},
    )
    source = GenshinCharacterNames(snapshot, settings)
    fetch = Mock()
    monkeypatch.setattr(source, "fetch_pair", fetch)

    result = source.read_names(offline=True)

    assert result.names == {"示例": "Published", "咔库库": "Cacucu"}
    assert result.warning is None
    fetch.assert_not_called()


def test_online_names_are_rebuilt_from_current_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """在线采集即使已有快照，也按本次远程输入生成新映射。"""
    snapshot = tmp_path / "character_names.json"
    snapshot.write_text('{"旧角色":"Old"}', encoding="utf-8")
    source = GenshinCharacterNames(snapshot, acquisition_config)
    fetch = Mock(
        side_effect=[
            ({"new": {"id": 1, "name": "New"}}, {"new": {"id": 1, "name": "新角色"}}),
            ({}, {}),
        ]
    )
    monkeypatch.setattr(source, "fetch_pair", fetch)

    result = source.read_names(offline=False)

    assert result.names["新角色"] == "New"
    assert "旧角色" not in result.names
    assert fetch.call_count == 2
