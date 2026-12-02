"""验证质量问题定位、样本去重和分层抽样。"""

from pathlib import Path, PurePosixPath

import pytest

from configs import alignment_config, quality_config
from configs.configs import VoiceDataPaths
from src.application.preprocessing.quality_review import select_review_queue
from src.application.preprocessing.voice_quality import (
    analyze_voice_quality,
    check_dialogue_groups,
)
from src.domain.acquisition.voice_models import AudioAsset
from src.domain.preprocessing.voice_quality import (
    AudioCheck,
    QualityRecord,
    VoiceManifest,
)
from src.infrastructure.preprocessing.quality_audio import resolve_audio


def test_audit_reports_duplicate_ids_conflicting_labels_and_bounds() -> None:
    """重复、缺失和超界记录应带上原始语音 ID 与对应轮次。"""
    asset = AudioAsset("unused", "abc", 12, "wav", 500, 16000, 1)
    first = "audio/Aether/first.wav"
    second = "audio/Lumine/second.wav"
    missing = "audio/Paimon/missing.wav"
    cut = "audio/Aether/cut.wav"
    raw = VoiceManifest(
        "raw",
        [
            (
                1,
                {
                    "id": "source",
                    "speakerEn": "Aether",
                    "audioPath": first,
                    "dialogueTurns": [
                        {"turnIndex": 1, "text": "台词", "speakerEn": "Aether"}
                    ],
                },
            ),
            (2, {"id": "source", "speakerEn": "Lumine", "audioPath": second}),
            (3, {"id": "missing", "speakerEn": "Paimon", "audioPath": missing}),
        ],
        [],
        PurePosixPath("raw/voices.jsonl"),
    )
    segment = {
        "sourceVoiceId": "source",
        "turnIndex": 1,
        "speakerEn": "Aether",
        "audioPath": cut,
        "text": "台词",
        "status": "aligned",
        "startMs": 0,
        "endMs": 600,
    }
    turns = VoiceManifest(
        "segments",
        [(1, segment), (2, segment)],
        [],
        PurePosixPath("interim/segments/turns.jsonl"),
    )
    audio = {
        ("voices", first): AudioCheck(f"raw/{first}", asset, decoded_duration_ms=500),
        ("voices", second): AudioCheck(f"raw/{second}", asset),
        ("voices", missing): AudioCheck(f"raw/{missing}", problem="missing_audio_file"),
        ("segments", cut): AudioCheck(
            f"interim/segments/{cut}", asset, wav_duration_ms=500
        ),
    }

    result = analyze_voice_quality(
        raw, turns, lambda _: audio, quality_config, alignment_config
    )
    issues = {(row.rule, row.source_voice_id, row.turn_index) for row in result.issues}
    assert ("duplicate_voice_id", "source", None) in issues
    assert ("duplicate_turn_id", "source", 1) in issues
    assert ("duplicate_audio_label_conflict", "source", None) in issues
    assert ("missing_audio_file", "missing", None) in issues
    assert ("segment_out_of_bounds", "source", 1) in issues
    assert ("segment_duration_mismatch", "source", 1) in issues
    assert result.summary["duplicates"]["label_conflicts"] == 1
    assert next(
        issue.path for issue in result.issues if issue.rule == "segment_out_of_bounds"
    ) == ("interim/segments/audio/Aether/cut.wav")


@pytest.mark.parametrize(
    "value", ["../a.wav", "audio/../../a.wav", "C:/audio/a.wav", "audio\\a.wav"]
)
def test_audit_rejects_path_outside_audio_directory(tmp_path: Path, value: str) -> None:
    """清单路径不能跳出音频目录。"""
    with pytest.raises(ValueError, match="音频路径"):
        resolve_audio(VoiceDataPaths(tmp_path), ("voices", value))


def test_audit_resolves_audio_relative_to_each_manifest(tmp_path: Path) -> None:
    """原始录音和切片可以使用相同的相对路径。"""
    layout = VoiceDataPaths(tmp_path)
    audio_ref = "audio/Aether/example.wav"
    assert resolve_audio(layout, ("voices", audio_ref)) == layout.raw_dir / audio_ref
    assert (
        resolve_audio(layout, ("segments", audio_ref))
        == layout.segments_dir / audio_ref
    )


def test_review_sampling_stable_and_tracks_shortfall() -> None:
    """输入顺序变化时保持相同任务，每轮只入选一次。"""
    rows = [
        {
            "sample_id": f"id-{index:02}",
            "source_voice_id": "source",
            "turn_index": index,
            "speaker": "Aether",
            "duration_ms": 100 * index,
            "clip_match_ratio": 0.9,
            "turn_match_ratio": 0.8 + index / 100,
        }
        for index in range(1, 13)
    ]
    settings, alignment = quality_config, alignment_config
    queue, buckets = select_review_queue([], rows, [], settings, alignment)
    assert select_review_queue([], list(reversed(rows)), [], settings, alignment) == (
        queue,
        buckets,
    )
    assert len(queue) == len({row["turn_index"] for row in queue})
    assert buckets["aligned_Aether_near_threshold"]["selected"] == 3
    assert buckets["aligned_Aether_short"]["shortfall"] == 3
    assert buckets["review_short_segment"]["shortfall"] == 4


def test_review_sampling_covers_different_speakers_for_each_reason() -> None:
    """有多种说话人时，待复核抽样须覆盖各角色。"""
    rows = [
        {
            "sample_id": f"{speaker}-{index}",
            "source_voice_id": speaker,
            "turn_index": index,
            "speaker": speaker,
            "reason": "turn_mismatch",
        }
        for speaker, count in (("Aether", 1), ("Lumine", 1), ("Paimon", 30))
        for index in range(1, count + 1)
    ]
    queue, _ = select_review_queue([], [], rows, quality_config, alignment_config)
    assert len(queue) == 4
    assert {row["speaker"] for row in queue} == {"Aether", "Lumine", "Paimon"}


def test_dialogue_groups_distinguish_aligned_and_unaligned_shared_text() -> None:
    """两个版本的同组台词可定位，并单列两侧都有切片的组。"""
    rows = [
        QualityRecord(
            "segments",
            line,
            {
                "speakerEn": "Paimon",
                "dialogueGroupId": "shared",
                "turnIndex": index,
                "sourceVoiceId": variant,
                "travelerVariantEn": variant,
                "text": text,
                "status": status,
            },
            PurePosixPath("interim/segments"),
            PurePosixPath("raw"),
        )
        for line, (variant, index, text, status) in enumerate(
            [
                ("Aether", 1, "你好。", "aligned"),
                ("Lumine", 1, "你好！", "aligned"),
                ("Aether", 2, "再见！", "aligned"),
                ("Lumine", 2, "再见！", "needs_review"),
            ],
            1,
        )
    ]
    metrics, issues = check_dialogue_groups(rows)
    assert metrics["cross_variant_paimon_text_groups"] == len(issues) == 2
    assert metrics["cross_variant_aligned_paimon_text_groups"] == 1
    assert {issue.details["aligned_in_both"] for issue in issues} == {True, False}
