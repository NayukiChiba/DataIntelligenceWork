"""筛选、去重并构造可用于说话人识别的样本清单。"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from src.application.preprocessing.quality_review import (
    REVIEW_VERDICTS,
    review_sample_id,
)
from src.domain.acquisition.voice_models import SPEAKER_PREFIX
from src.domain.common import Fields
from src.domain.preprocessing.voice_quality import VoiceManifest, get_text
from src.domain.processing.speaker_samples import (
    SPLITS,
    Candidate,
    NormalizedAudio,
    PreparedSample,
    group_samples,
    split_samples,
    split_target_counts,
)

if TYPE_CHECKING:
    from configs.configs import SamplePreparationConfig

INLINE_SPEAKER_PREFIX = re.compile(
    r"(?<=[。！？!?])(?=[ \t]*[\u3400-\u9fff·]{1,16}[ \t]*[：:])"
)
MACHINE_EXCLUSIONS = {
    "exclude_multiple_speakers",
    "transcript_uncertain",
    "speaker_uncertain",
    "source_audio_mismatch",
}
type Normalizer = Callable[
    [list[Candidate]], Iterable[tuple[Candidate, NormalizedAudio | str]]
]


@dataclass(frozen=True)
class SampleBuild:
    """一次正式样本构造的完整结果。

    Attributes:
        rows: 待发布的正式样本清单。
        exclusions: 未进入清单的记录及原因。
        summary: 样本、说话人和各集合的统计。
    """

    rows: list[Fields]
    exclusions: list[Fields]
    summary: Fields


def build_samples(
    raw: VoiceManifest,
    segments: VoiceManifest,
    prepare_audio: Normalizer,
    human_reviews: dict[str, str],
    machine_reviews: dict[str, str],
    settings: SamplePreparationConfig,
) -> SampleBuild:
    """应用筛选规则，构造可复现的训练、验证和测试清单。

    Args:
        raw: 原始语音清单。
        segments: 对齐后的对话切片清单。
        prepare_audio: 将候选音频标准化，返回音频元数据或排除原因。
        human_reviews: 按试听任务标识保存的人工复核结论。
        machine_reviews: 按试听任务标识保存的自动复核结论。
        settings: 样本门槛、采样率和划分比例。
    Returns:
        正式样本、被排除记录和处理摘要。
    """
    candidates, exclusions = select_candidates(raw, segments, settings)
    prepared = []
    excluded_audio_hashes = set()
    for candidate, audio in prepare_audio(candidates):
        if isinstance(audio, str):
            exclusions.append(excluded(candidate, audio))
            continue
        if (
            candidate.turn_index is None
            and candidate.original_sha256
            and candidate.original_sha256 != audio.source_sha256
        ):
            exclusions.append(excluded(candidate, "source_fingerprint_changed"))
            continue
        if (
            candidate.start_ms is not None
            and candidate.end_ms is not None
            and abs(audio.duration_ms - (candidate.end_ms - candidate.start_ms)) > 1
        ):
            exclusions.append(excluded(candidate, "segment_duration_mismatch"))
            continue
        reason = review_exclusion(candidate, audio, human_reviews, machine_reviews)
        if reason:
            # 将复核结论应用到内容相同的音频，避免通过重复标注绕过排除。
            excluded_audio_hashes.add(audio.sha256)
            exclusions.append(excluded(candidate, reason))
        elif audio.duration_ms < settings.min_duration_ms:
            exclusions.append(excluded(candidate, "too_short"))
        else:
            prepared.append(PreparedSample(candidate, audio))

    speakers_by_hash = defaultdict(set)
    for sample in prepared:
        speakers_by_hash[sample.audio.sha256].add(sample.candidate.speaker)
    groups = []
    # 先保留完整的同源分组关系，再在每组内筛选和去重。
    for group in group_samples(prepared):
        accepted = []
        accepted_hashes = set()
        for sample in sorted(
            group,
            key=lambda item: (
                item.candidate.turn_index is not None,
                item.candidate.key,
            ),
        ):
            digest = sample.audio.sha256
            if digest in excluded_audio_hashes:
                reason = "review_excluded_duplicate"
            elif len(speakers_by_hash[digest]) > 1:
                reason = "conflicting_speaker_labels"
            elif digest in accepted_hashes:
                reason = "duplicate_audio"
            else:
                accepted.append(sample)
                accepted_hashes.add(digest)
                continue
            exclusions.append(excluded(sample.candidate, reason))
        if accepted:
            groups.append(accepted)
    rows = []
    assignments, rare_speakers = split_samples(
        groups,
        settings.validation_ratio,
        settings.test_ratio,
        settings.seed,
    )
    manifest_dirs = {"voices": raw.path.parent, "segments": segments.path.parent}
    for group_id, split, group in assignments:
        for sample in group:
            candidate, audio = sample.candidate, sample.audio
            kind, origin = candidate.audio_ref
            rows.append(
                {
                    "sample_id": candidate.key,
                    "speaker": candidate.speaker,
                    "audio_path": (
                        PurePosixPath("audio")
                        / candidate.speaker
                        / f"{audio.sha256}.wav"
                    ).as_posix(),
                    "duration_ms": audio.duration_ms,
                    "split": split,
                    "group_id": group_id,
                    "source_voice_id": candidate.source_voice_id,
                    "turn_index": candidate.turn_index,
                    "dialogue_group_id": candidate.dialogue_group_id,
                    "source_audio_path": (manifest_dirs[kind] / origin).as_posix(),
                    "source_sha256": audio.source_sha256,
                    "audio_sha256": audio.sha256,
                    "text": candidate.text,
                }
            )
    rows.sort(
        key=lambda row: (SPLITS.index(row["split"]), row["speaker"], row["sample_id"])
    )
    exclusions.sort(key=lambda row: (row["id"], row["turn_index"] or 0, row["reason"]))
    targets = split_target_counts(
        len(rows), settings.validation_ratio, settings.test_ratio
    )
    return SampleBuild(
        rows, exclusions, summarize(rows, exclusions, rare_speakers, targets)
    )


def select_candidates(
    raw: VoiceManifest, segments: VoiceManifest, settings: SamplePreparationConfig
) -> tuple[list[Candidate], list[Fields]]:
    """读取原始单人候选和可对齐的切片，保留一条明确的排除理由。"""
    if raw.issues or segments.issues:
        raise ValueError("输入清单包含无法解析的记录，请先运行质量检查")
    voices = {}
    for line, row in raw.rows:
        voice_id = get_text(row, "id")
        if not voice_id or voice_id in voices:
            raise ValueError(f"原始语音清单第 {line} 行含重复或无效的 ID")
        voices[voice_id] = row
    names = {
        name
        for row in voices.values()
        for field in ("character", "speaker")
        if (name := get_text(row, field))
    }
    candidates = []
    exclusions = []
    for voice_id, row in voices.items():
        training = row.get("training")
        speaker = get_text(training, "speaker") if isinstance(training, dict) else None
        path = get_text(row, "audioPath")
        text = get_text(row, "transcript")
        if not isinstance(training, dict) or training.get("eligible") is not True:
            reason = (
                get_text(training, "exclusionReason")
                if isinstance(training, dict)
                else None
            )
            exclusions.append(reject(voice_id, None, reason or "raw_not_eligible"))
        elif (
            row.get("recordingMode") != "single"
            or row.get("audioStatus") != "downloaded"
            or row.get("speakerEn") != speaker
            or not valid_speaker(speaker)
            or not path
            or not text
        ):
            exclusions.append(reject(voice_id, None, "invalid_raw_label"))
        elif has_multiple_credits(text, names, get_text(row, "travelerVariant")):
            exclusions.append(reject(voice_id, None, "multiple_credited_speakers"))
        else:
            candidates.append(
                Candidate(
                    ("voices", path),
                    voice_id,
                    speaker,
                    text,
                    get_text(row, "dialogueGroupId"),
                    original_hash(row),
                )
            )
    seen_turns = set()
    for line, row in segments.rows:
        voice_id = get_text(row, "sourceVoiceId")
        index = row.get("turnIndex")
        if (
            not voice_id
            or type(index) is not int
            or index <= 0
            or (voice_id, index) in seen_turns
        ):
            raise ValueError(f"切片清单第 {line} 行含重复或无效的来源及轮次")
        seen_turns.add((voice_id, index))
        source = voices.get(voice_id)
        if reason := segment_exclusion(row, source, settings):
            exclusions.append(reject(voice_id, index, reason))
            continue
        candidates.append(
            Candidate(
                ("segments", row["audioPath"]),
                voice_id,
                row["speakerEn"],
                row["text"],
                get_text(source, "dialogueGroupId"),
                original_hash(source),
                index,
                row["startMs"],
                row["endMs"],
            )
        )
    return candidates, exclusions


def segment_exclusion(
    row: Fields, source: Fields | None, settings: SamplePreparationConfig
) -> str | None:
    """保留高匹配且与原始标注一致的逐轮切片。"""
    if row.get("status") != "aligned":
        return "segment_not_aligned"
    if source is None:
        return "segment_source_missing"
    match = (row.get("clipMatchRatio"), row.get("turnMatchRatio"))
    thresholds = (settings.clip_match_threshold, settings.turn_match_threshold)
    if not all(
        type(value) in (int, float) and threshold <= value <= 1
        for value, threshold in zip(match, thresholds, strict=True)
    ):
        return "alignment_below_threshold"
    start, end = row.get("startMs"), row.get("endMs")
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        return "invalid_segment_bounds"
    if (
        not valid_speaker(get_text(row, "speakerEn"))
        or not get_text(row, "audioPath")
        or not get_text(row, "text")
    ):
        return "invalid_segment_label"
    turns = source.get("dialogueTurns")
    if (
        not get_text(source, "dialogueGroupId")
        or row.get("dialogueGroupId") != source["dialogueGroupId"]
        or row.get("sourceAudioPath") != source.get("audioPath")
        or not isinstance(turns, list)
        or not any(
            isinstance(turn, dict)
            and all(
                turn.get(key) == row.get(key)
                for key in ("turnIndex", "speakerEn", "text")
            )
            for turn in turns
        )
    ):
        return "segment_source_mismatch"
    return None


def valid_speaker(value: str | None) -> bool:
    """校验英文角色名可作为跨平台音频子目录。"""
    return bool(
        value
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .'_&-]*", value)
        and value == value.rstrip(" .")
        and not PureWindowsPath(value).is_reserved()
    )


def has_multiple_credits(text: str, names: set[str], traveler: str | None) -> bool:
    """识别单条录音中句首及句中标注的已知角色名。"""
    adjusted = INLINE_SPEAKER_PREFIX.sub("\n", text)
    credits = {
        traveler if traveler and name in {"旅行者", "旅人"} else name
        for name in SPEAKER_PREFIX.findall(adjusted)
        if name in names
    }
    return len(credits) > 1


def original_hash(row: Fields) -> str | None:
    """读取质检过的原录音指纹，用于连接来源相同的样本。"""
    metadata = row.get("audioInfo")
    return get_text(metadata, "sha256") if isinstance(metadata, dict) else None


def review_exclusion(
    candidate: Candidate,
    audio: NormalizedAudio,
    human: dict[str, str],
    machine: dict[str, str],
) -> str | None:
    """用内容指纹匹配复核记录，有效的人工结论优先。"""
    raw_hash = (
        audio.source_sha256
        if candidate.turn_index is None
        else candidate.original_sha256
    )
    sample_id = review_sample_id(
        candidate.audio_ref[0],
        candidate.source_voice_id,
        candidate.turn_index,
        candidate.speaker,
        candidate.text,
        candidate.start_ms,
        candidate.end_ms,
        raw_hash,
        audio.source_sha256,
    )
    if (verdict := human.get(sample_id)) in REVIEW_VERDICTS:
        return None if verdict == "pass" else f"human_{verdict}"
    if (decision := machine.get(sample_id)) in MACHINE_EXCLUSIONS:
        return f"machine_{decision}"
    return None


def reject(voice_id: str, turn_index: int | None, reason: str) -> Fields:
    """记录可回查原始清单的排除项。"""
    return {"id": voice_id, "turn_index": turn_index, "reason": reason}


def excluded(candidate: Candidate, reason: str) -> Fields:
    """将排除原因关联到已构造的候选。"""
    return reject(candidate.source_voice_id, candidate.turn_index, reason)


def summarize(
    rows: list[Fields],
    exclusions: list[Fields],
    rare_speakers: list[str],
    targets: dict[str, int],
) -> Fields:
    """记录每个集合的样本数、角色覆盖、时长及排除原因。"""
    by_speaker = defaultdict(Counter)
    for row in rows:
        by_speaker[row["speaker"]][row["split"]] += 1
    splits = {}
    for split in SPLITS:
        items = [row for row in rows if row["split"] == split]
        splits[split] = {
            "samples": len(items),
            "target_samples": targets[split],
            "sample_delta": len(items) - targets[split],
            "speakers": len({row["speaker"] for row in items}),
            "groups": len({row["group_id"] for row in items}),
            "duration_ms": sum(row["duration_ms"] for row in items),
        }
    return {
        "samples": len(rows),
        "speakers": len(by_speaker),
        "splits": splits,
        "by_speaker": {
            speaker: {split: counts[split] for split in SPLITS}
            for speaker, counts in sorted(by_speaker.items())
        },
        "train_only_speakers": sorted(
            speaker
            for speaker, counts in by_speaker.items()
            if not counts["validation"] and not counts["test"]
        ),
        "low_group_count_speakers": rare_speakers,
        "excluded": dict(sorted(Counter(row["reason"] for row in exclusions).items())),
    }
