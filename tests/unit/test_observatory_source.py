"""验证观测枢词条的离线读取、语种筛选和错误处理。"""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock
from urllib.error import HTTPError

import pytest

from configs import acquisition_config
from src.application.acquisition.contracts import VoiceSourceError
from src.infrastructure.acquisition.observatory import ObservatoryVoiceSource

ENTRY_ID = 101
SOURCE_URL = f"https://baike.mihoyo.com/ys/obc/content/{ENTRY_ID}/detail"


def test_reads_exported_json_and_keeps_chinese_voice_only(tmp_path: Path) -> None:
    """从导入目录读取公开词条响应，只取中文音频并保存快照。"""
    saved_dir = tmp_path / "saved_pages"
    saved_dir.mkdir()
    snapshots_dir = tmp_path / "sources"
    snapshots_dir.mkdir()
    (snapshots_dir / f"{ENTRY_ID}.json").write_text(
        json.dumps({"id": ENTRY_ID, "value": "old"}), encoding="utf-8"
    )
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
    source = ObservatoryVoiceSource(snapshots_dir, acquisition_config)

    (line,) = source.read_lines(SOURCE_URL, offline=True, saved_dir=saved_dir)

    assert line.scene == "元素战技"
    assert line.transcript == "角色：出发吧。\n伙伴：好！"
    assert line.audio_urls == (chinese_url,)
    assert (
        json.loads((snapshots_dir / exported.name).read_text(encoding="utf-8")) == page
    )
    assert source.read_lines(SOURCE_URL, offline=True, saved_dir=None) == [line]


def test_offline_source_does_not_fetch_missing_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """本地缺少词条时，离线模式直接报错。"""
    fetch = Mock()
    monkeypatch.setattr("src.infrastructure.acquisition.observatory.urlopen", fetch)
    source = ObservatoryVoiceSource(tmp_path, acquisition_config)

    with pytest.raises(VoiceSourceError, match="缺少词条快照"):
        source.read_lines(SOURCE_URL, offline=True, saved_dir=None)

    fetch.assert_not_called()


def test_rate_limit_status_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """远程限流状态交给应用层处理，失败响应不保存为快照。"""
    fetch = Mock(
        side_effect=HTTPError(SOURCE_URL, 429, "Too Many Requests", None, None)
    )
    monkeypatch.setattr("src.infrastructure.acquisition.observatory.urlopen", fetch)
    source = ObservatoryVoiceSource(
        tmp_path, replace(acquisition_config, page_delay_seconds=0)
    )

    with pytest.raises(VoiceSourceError) as error:
        source.load_page(ENTRY_ID, offline=False)

    assert error.value.blocked_status == 429
    fetch.assert_called_once()
    assert list(tmp_path.iterdir()) == []


def test_online_page_uses_fresh_input_even_if_snapshot_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """在线采集会重新取数，离线重放读取此次保存的快照。"""
    snapshot = tmp_path / f"{ENTRY_ID}.json"
    snapshot.write_text(json.dumps({"id": ENTRY_ID, "value": "old"}), encoding="utf-8")
    current = {"id": ENTRY_ID, "value": "new"}
    fetch = MagicMock()
    fetch.return_value.__enter__.return_value.read.return_value = json.dumps(current)
    monkeypatch.setattr("src.infrastructure.acquisition.observatory.urlopen", fetch)
    source = ObservatoryVoiceSource(
        tmp_path, replace(acquisition_config, page_delay_seconds=0)
    )

    assert source.load_page(ENTRY_ID, offline=False) == current
    assert source.load_page(ENTRY_ID, offline=True) == current
    fetch.assert_called_once()
