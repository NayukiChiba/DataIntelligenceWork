"""验证一键分析的文件布局和重复运行结果。"""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from configs import paths
from src.api.processing import analysis as analysis_api
from src.launchers.cli import main


def test_analyze_data_writes_figures_and_reproducible_statistics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """从正式清单生成可读取的 PNG 和稳定的统计，保留已有课程材料。"""
    pytest.importorskip("matplotlib")
    dataset = tmp_path / "dataset"
    outputs = tmp_path / "outputs"
    processed = dataset / "processed"
    processed.mkdir(parents=True)
    rows = [
        {
            "sample_id": key,
            "speaker": "Lumine",
            "split": split,
            "duration_ms": ms,
            "group_id": f"group-{key}",
            "source_voice_id": f"voice-{key}",
            "source_sha256": f"source-{key}",
            "audio_sha256": f"audio-{key}",
            "turn_index": turn,
            "dialogue_group_id": None,
        }
        for key, split, ms, turn in (
            ("a", "train", 1000, None),
            ("b", "validation", 3000, 1),
        )
    ]
    manifest = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    (processed / "samples.jsonl").write_bytes(manifest)
    (processed / "summary.json").write_text(
        json.dumps({"manifest_sha256": sha256(manifest).hexdigest()}),
        encoding="utf-8",
    )
    (outputs / "reports").mkdir(parents=True)
    presentation = outputs / "reports" / "notes.txt"
    presentation.write_text("course notes", encoding="utf-8")
    monkeypatch.setattr(
        analysis_api,
        "paths",
        replace(paths, voice_dataset_dir=dataset, outputs_dir=outputs),
    )

    assert main(["analyze-data"]) == 0
    result = outputs / "data_analysis.json"
    previous = result.read_bytes()
    summary = json.loads(previous)
    assert summary["samples"] == 2 and len(summary["figures"]) == 4
    assert all(
        (outputs / path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        for path in summary["figures"]
    )
    assert all(
        (outputs / name).is_dir()
        for name in ("figures", "reports", "weights", "videos")
    )
    assert presentation.read_text(encoding="utf-8") == "course notes"
    assert main(["analyze-data"]) == 0
    assert result.read_bytes() == previous
    assert (processed / "samples.jsonl").read_bytes() == manifest
