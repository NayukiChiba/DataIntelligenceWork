"""验证分析的统计口径、清单指纹和分组边界。"""

import json
from pathlib import Path

import pytest

from src.application.processing.data_analysis import analyze_samples
from src.domain.common import Fields
from src.infrastructure.processing.analysis_files import read_processed_samples


def sample(key: str, speaker: str, split: str, duration: int) -> Fields:
    """构造分组和音频文件均独立的分析夹具。"""
    return {
        "sample_id": key,
        "speaker": speaker,
        "split": split,
        "duration_ms": duration,
        "group_id": f"group-{key}",
        "source_voice_id": f"voice-{key}",
        "dialogue_group_id": None,
        "turn_index": None,
        "source_sha256": f"source-{key}",
        "audio_sha256": f"audio-{key}",
    }


def test_analysis_counts_sources_and_measures_duration_and_distribution() -> None:
    """统计行级来源、时长分位数和不同集合的角色比例。"""
    rows = [
        sample("a", "Paimon", "train", 1000),
        {**sample("b", "Aether", "train", 3000), "turn_index": 1},
        sample("c", "Paimon", "validation", 5000),
    ]
    summary = analyze_samples(rows, "manifest", {"too_short": 3}).summary
    assert summary["input_manifest_sha256"] == "manifest"
    assert summary["duration"]["median_ms"] == 3000
    assert summary["duration"]["p90_ms"] == 4600
    assert summary["splits"]["train"]["sources"] == {"raw": 1, "aligned": 1}
    assert summary["sources"]["aligned"]["duration"]["median_ms"] == 3000
    assert summary["speaker_distribution"]["median"] == 1.5
    assert (
        summary["speaker_distribution_difference"]["validation"]["total_variation"]
        == 0.5
    )
    assert summary["speaker_distribution_difference"]["test"]["total_variation"] is None
    assert summary["excluded"] == {"too_short": 3}


def test_analysis_rejects_a_dialogue_group_in_two_splits() -> None:
    """即使两个切片是不同源文件，也检测对话组跨集合。"""
    first = {**sample("a", "Paimon", "train", 1500), "dialogue_group_id": "shared"}
    second = {**sample("b", "Paimon", "test", 2000), "dialogue_group_id": "shared"}
    with pytest.raises(ValueError, match="跨集合.*dialogue_group_id"):
        analyze_samples([first, second], "manifest", {})


def test_reader_rejects_mismatched_preparation_report(tmp_path: Path) -> None:
    """当处理报告与正式清单属于不同版本时停止。"""
    (tmp_path / "samples.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "summary.json").write_text(
        json.dumps({"manifest_sha256": "old"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 不一致"):
        read_processed_samples(tmp_path)
