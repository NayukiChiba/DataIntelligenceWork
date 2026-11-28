"""验证观测枢词条的离线读取、语种筛选和错误处理。"""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from configs.configs import APP_CONFIG
from src.application.voice_collection import VoiceSourceError
from src.infrastructure.observatory_voice_source import ObservatoryVoiceSource

ENTRY_ID = 101
SOURCE_URL = f"https://baike.mihoyo.com/ys/obc/content/{ENTRY_ID}/detail"


def test_reads_exported_json_and_keeps_chinese_voice_only(tmp_path: Path) -> None:
    """从导入目录读取公开词条响应，只取中文音频并缓存正文。"""
    saved_dir = tmp_path / "saved_pages"
    saved_dir.mkdir()
    cache_dir = tmp_path / "cache"
    chinese_url = "https://example.invalid/zh.wav"
    voice_tabs = {
        "list": [
            {
                "tab_name": "汉语",
                "table": [
                    {
                        "name": "元素战技·其一",
                        "content": "<p>角色：出发吧。<br>伙伴：好！</p>",
                        "audio_url": chinese_url,
                    }
                ],
            },
            {
                "tab_name": "英语",
                "table": [
                    {
                        "name": "Greeting",
                        "content": "Hello",
                        "audio_url": "https://example.invalid/en.wav",
                    }
                ],
            },
        ]
    }
    page = {
        "id": ENTRY_ID,
        "modules": [
            {
                "components": [
                    {"component_id": "role_voice", "data": json.dumps(voice_tabs)}
                ]
            }
        ],
    }
    exported = saved_dir / f"{ENTRY_ID}.json"
    exported.write_text(
        json.dumps({"retcode": 0, "data": {"page": page}}), encoding="utf-8"
    )
    source = ObservatoryVoiceSource(cache_dir, APP_CONFIG.voices)

    (line,) = source.read_lines(SOURCE_URL, offline=True, saved_dir=saved_dir)

    assert line.scene == "元素战技"
    assert line.transcript == "角色：出发吧。\n伙伴：好！"
    assert line.audio_urls == (chinese_url,)
    assert json.loads((cache_dir / exported.name).read_text(encoding="utf-8")) == page
    assert source.read_lines(SOURCE_URL, offline=True, saved_dir=None) == [line]


def test_offline_source_does_not_fetch_missing_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本地缺少词条时，离线模式直接报错。"""
    fetch = Mock()
    monkeypatch.setattr("src.infrastructure.observatory_voice_source.urlopen", fetch)
    source = ObservatoryVoiceSource(tmp_path, APP_CONFIG.voices)

    with pytest.raises(VoiceSourceError, match="词条未缓存"):
        source.read_lines(SOURCE_URL, offline=True, saved_dir=None)

    fetch.assert_not_called()


def test_rate_limit_status_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远程限流状态交给应用层处理，失败响应不会写入缓存。"""
    fetch = Mock(
        side_effect=HTTPError(SOURCE_URL, 429, "Too Many Requests", None, None)
    )
    monkeypatch.setattr("src.infrastructure.observatory_voice_source.urlopen", fetch)
    source = ObservatoryVoiceSource(
        tmp_path, replace(APP_CONFIG.voices, page_delay_seconds=0)
    )

    with pytest.raises(VoiceSourceError) as error:
        source.load_page(ENTRY_ID, offline=False)

    assert error.value.blocked_status == 429
    fetch.assert_called_once()
    assert list(tmp_path.iterdir()) == []
