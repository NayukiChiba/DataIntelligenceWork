"""验证已确认的英文名怎样补足上游缓存。"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from configs.configs import APP_CONFIG
from src.infrastructure.character_names import GenshinCharacterNames


def test_fallback_fills_missing_name_without_overwriting_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """离线读取时，上游已缓存的英文名优先。"""
    cache = tmp_path / "character_names.json"
    cache.write_text('{"示例":"Published"}', encoding="utf-8")
    settings = replace(
        APP_CONFIG.voices,
        character_names_fallbacks={"示例": "Fallback", "咔库库": "Cacucu"},
    )
    source = GenshinCharacterNames(cache, settings)
    fetch = Mock()
    monkeypatch.setattr(source, "fetch_pair", fetch)

    result = source.read_names(offline=True)

    assert result.names == {"示例": "Published", "咔库库": "Cacucu"}
    assert result.warning is None
    fetch.assert_not_called()
