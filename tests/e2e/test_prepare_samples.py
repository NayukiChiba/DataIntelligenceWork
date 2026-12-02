"""用真实 WAV 和 FFmpeg 验证样本构造、去重和可重跑输出。"""

import json
import wave
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

import configs as runtime_configs
from configs import paths
from configs.configs import VoiceDataPaths
from src.api.processing import samples as samples_api
from src.launchers.cli import main


def write_audio(path: Path, sample: int, frames: int) -> str:
    """创建 8 kHz 双声道原始音频。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(sample.to_bytes(2, "little", signed=True) * frames * 2)
    return sha256(path.read_bytes()).hexdigest()


def test_prepare_samples_publishes_normalized_deduplicated_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """命令输出可读 WAV，排除重复和短样本，重复运行保持清单稳定。"""
    pytest.importorskip("imageio_ffmpeg")
    layout = VoiceDataPaths(tmp_path)
    path_values = replace(paths, voice_dataset_dir=tmp_path)
    monkeypatch.setattr(samples_api, "paths", path_values)
    monkeypatch.setattr(runtime_configs, "paths", path_values)
    raw_rows = []
    for name, value, frames in (
        ("a", 300, 10000),
        ("copy", 300, 10000),
        ("short", 400, 1000),
    ):
        relative = f"audio/Aether/{name}.wav"
        digest = write_audio(layout.raw_dir / relative, value, frames)
        raw_rows.append(
            {
                "id": name,
                "character": "空",
                "speakerEn": "Aether",
                "transcript": "走吧。",
                "recordingMode": "single",
                "audioStatus": "downloaded",
                "audioPath": relative,
                "audioInfo": {"sha256": digest},
                "training": {"eligible": True, "speaker": "Aether"},
            }
        )
    source = layout.raw_dir / "voices.jsonl"
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in raw_rows), encoding="utf-8"
    )
    layout.segments_dir.mkdir(parents=True)
    (layout.segments_dir / "turns.jsonl").touch()
    previous_input = source.read_bytes()

    assert main(["prepare-samples"]) == 0
    manifest = layout.processed_dir / "samples.jsonl"
    original = manifest.read_bytes()
    (row,) = [json.loads(line) for line in original.splitlines()]
    assert row["source_voice_id"] == "a"
    assert row["split"] == "train"
    assert row["duration_ms"] == 1250
    audio = layout.processed_dir / row["audio_path"]
    with wave.open(str(audio), "rb") as wav:
        assert wav.getparams()[:4] == (1, 2, 16000, 20000)
    assert sha256(audio.read_bytes()).hexdigest() == row["audio_sha256"]
    summary = json.loads((layout.processed_dir / "summary.json").read_bytes())
    assert summary["manifest_sha256"] == sha256(original).hexdigest()
    assert summary["excluded"] == {"duplicate_audio": 1, "too_short": 1}
    assert summary["settings"]["validation_ratio"] == 0.20
    assert {
        name: split["target_samples"] for name, split in summary["splits"].items()
    } == {
        "train": 1,
        "validation": 0,
        "test": 0,
    }
    assert all(split["sample_delta"] == 0 for split in summary["splits"].values())
    assert main(["prepare-samples"]) == 0
    assert manifest.read_bytes() == original
    assert source.read_bytes() == previous_input
    assert not list(tmp_path.rglob(".cache"))
    assert not list(layout.interim_dir.glob(".sample_build_*"))
