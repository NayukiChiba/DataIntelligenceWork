"""从统一命令入口检查有效和损坏的本地音频与复核结果。"""

import csv
import json
import wave
from dataclasses import replace
from pathlib import Path

import pytest

import configs as runtime_configs
from configs import paths
from configs.configs import VoiceDataPaths
from src.api.preprocessing import quality as quality_api
from src.infrastructure.common.audio_format import read_audio_asset
from src.launchers.cli import main


def test_analyze_quality_writes_reports_and_preserves_reviews(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """检查完整解码、JSONL 异常行追踪和人工记录重跑合并。"""
    pytest.importorskip("imageio_ffmpeg")
    layout = VoiceDataPaths(tmp_path)
    source_audio = layout.raw_dir / "audio" / "Paimon"
    source_audio.mkdir(parents=True)
    wav_path = source_audio / "voice.wav"
    with wave.open(str(wav_path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x00" * 4000)
    corrupt = source_audio / "corrupt.wav"
    corrupt.write_bytes(b"not audio")
    asset = read_audio_asset(wav_path, layout.raw_dir)
    raw = {
        "id": "source",
        "schemaVersion": 2,
        "character": "派蒙",
        "characterEn": "Paimon",
        "language": "zh-CN",
        "transcript": "你好！",
        "speaker": "派蒙",
        "speakerEn": "Paimon",
        "speakers": ["派蒙"],
        "speakersEn": ["Paimon"],
        "recordingMode": "single",
        "sourceUrl": "https://example.com/voice",
        "audioStatus": "downloaded",
        "audioPath": asset.path,
        "dialogueTurns": [],
        "audioInfo": {
            "sha256": asset.sha256,
            "format": "wav",
            "sizeBytes": asset.size_bytes,
            "durationMs": 250,
            "sampleRateHz": 16000,
            "channels": 1,
        },
        "training": {"eligible": True, "speaker": "Paimon", "groupId": asset.sha256},
    }
    source = layout.raw_dir / "voices.jsonl"
    source.write_text(
        json.dumps(raw)
        + "\n{malformed}\n"
        + json.dumps(
            {
                **raw,
                "id": "corrupt",
                "audioPath": corrupt.relative_to(layout.raw_dir).as_posix(),
                "training": {"eligible": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    segments = layout.segments_dir / "turns.jsonl"
    segments.parent.mkdir(parents=True)
    segments.touch()
    path_values = replace(paths, voice_dataset_dir=tmp_path)
    monkeypatch.setattr(quality_api, "paths", path_values)
    monkeypatch.setattr(runtime_configs, "paths", path_values)
    previous_input = source.read_bytes()

    assert main(["analyze-quality"]) == 0
    quality = layout.quality_dir
    summary_path = quality / "summary.json"
    summary = json.loads(summary_path.read_bytes())
    assert summary["voices"]["rows"] == 3
    assert summary["voices"]["audio"]["decoded_files"] == 1
    assert summary["issues_by_rule"]["invalid_jsonl_row"] == 1
    assert summary["issues_by_rule"]["decode_error"] == 1
    issues = [
        json.loads(row) for row in (quality / "issues.jsonl").read_bytes().splitlines()
    ]
    assert (
        next(row for row in issues if row["rule"] == "invalid_jsonl_row")["line"] == 2
    )
    assert summary["review"]["pending"] == 1
    with (quality / "review_queue.csv").open(encoding="utf-8-sig", newline="") as file:
        task = next(csv.DictReader(file))
    assert task["source_voice_id"] == "source"
    assert task["source_audio_path"] == "raw/audio/Paimon/voice.wav"
    assert set(summary["input_sha256"]) == {
        "raw/voices.jsonl",
        "interim/segments/turns.jsonl",
    }
    results = quality / "review_results.csv"
    results.write_text(
        "sample_id,verdict,notes\n" + task["sample_id"] + ",pass,人工已试听\n",
        encoding="utf-8-sig",
    )
    completed = results.read_bytes()
    assert main(["analyze-quality"]) == 0
    summary = json.loads(summary_path.read_bytes())
    assert summary["review"]["verdicts"] == {"pass": 1}
    assert summary["review"]["pending"] == 0
    assert results.read_bytes() == completed
    assert source.read_bytes() == previous_input


def test_analyze_quality_reports_unavailable_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """清单不可用时通过命令退出码报告执行失败。"""
    pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setattr(
        quality_api, "paths", replace(paths, voice_dataset_dir=tmp_path)
    )
    assert main(["analyze-quality"]) == 1
