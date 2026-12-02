"""整理旅行者与派蒙的逐轮对齐结果。"""

from collections import Counter
from collections.abc import Callable
from itertools import batched
from pathlib import Path
from typing import Any, Protocol

from configs.configs import AlignmentConfig
from src.application.acquisition.raw_voices import RawVoiceReader
from src.domain.acquisition.voice_models import VoiceRecord
from src.domain.preprocessing.dialogue_alignment import (
    SAMPLE_RATE_HZ,
    SAMPLE_WIDTH_BYTES,
    AnalyzedDialogue,
    align_turns,
)

type SegmentRecord = dict[str, Any]
type AudioWriter = Callable[[str, str, int, bytes], str]


class DialogueRecognizer(Protocol):
    """为原始对话提供 PCM 音频和带时间戳的识别结果。"""

    def analyze_batch(self, paths: list[Path]) -> list[AnalyzedDialogue]:
        """分析一批原始对话。

        Args:
            paths: 原始音频文件路径。

        Returns:
            与输入路径顺序相同的音频分析结果。
        """
        ...


def split_traveler_dialogues(
    dataset: RawVoiceReader,
    recognizer: DialogueRecognizer,
    write_audio: AudioWriter,
    settings: AlignmentConfig,
    notify: Callable[[str], None],
    limit: int | None = None,
) -> tuple[list[SegmentRecord], dict[str, Any]]:
    """生成旅行者与派蒙的独立片段和逐轮复核记录。

    Args:
        dataset: 提供原始语音标注和音频路径。
        recognizer: 批量返回 PCM 与带时间戳的文字。
        write_audio: 保存合格片段并返回其相对路径。
        settings: 控制批量大小、对齐阈值和切分边界。
        notify: 接收对齐进度的回调。
        limit: 最多处理的对话数，省略时处理全部符合条件的对话。
    Returns:
        逐句标注和覆盖报告。缺少音频或对齐失败的句子保留复核原因。
    """
    sources = [
        row
        for row in dataset.read_voices()
        if row["travelerVariant"] and "派蒙" in row["speakers"] and row["dialogueTurns"]
    ][:limit]
    segments = []
    for index, batch in enumerate(batched(sources, settings.batch_size), 1):
        ready = []
        for source in batch:
            audio_path = source["audioPath"]
            if not audio_path:
                segments.extend(review_source(source, "audio_not_provided"))
                continue
            try:
                path = dataset.resolve_audio(audio_path)
            except FileNotFoundError:
                segments.extend(review_source(source, "audio_file_missing"))
            else:
                ready.append((source, path))
        analyzed = (
            recognizer.analyze_batch([path for _, path in ready]) if ready else []
        )
        for (source, _path), result in zip(ready, analyzed, strict=True):
            segments.extend(split_one(source, result, settings, write_audio))
        processed = min(index * settings.batch_size, len(sources))
        if index % 10 == 0 or processed == len(sources):
            notify(
                f"已对齐 {processed}/{len(sources)} 段对话，共 {len(segments)} 轮台词"
            )

    speakers = Counter(
        row["speakerEn"] for row in segments if row["status"] == "aligned"
    )
    reasons = Counter(row["reason"] for row in segments if row["reason"])
    summary = {
        "sourceDialogues": len(sources),
        "turns": len(segments),
        "exportedSegments": sum(speakers.values()),
        "segmentsBySpeaker": dict(sorted(speakers.items())),
        "reviewReasons": dict(sorted(reasons.items())),
        "sampleRateHz": SAMPLE_RATE_HZ,
        "modelSha256": settings.model_sha256,
        "clipMatchThreshold": settings.clip_match_threshold,
        "turnMatchThreshold": settings.turn_match_threshold,
    }
    return segments, summary


def split_one(
    source: VoiceRecord,
    result: AnalyzedDialogue,
    settings: AlignmentConfig,
    write_audio: AudioWriter,
) -> list[SegmentRecord]:
    """按对齐时间范围切分一段录音。"""
    if result.error:
        return review_source(source, "audio_read_error", result.error)
    if not result.characters:
        return review_source(source, "no_recognition_timestamps")
    turns = source["dialogueTurns"]
    duration_ms = len(result.pcm) * 1000 // (SAMPLE_RATE_HZ * SAMPLE_WIDTH_BYTES)
    clip_ratio, windows = align_turns(
        [turn["text"] for turn in turns],
        result.characters,
        duration_ms=duration_ms,
        clip_threshold=settings.clip_match_threshold,
        turn_threshold=settings.turn_match_threshold,
        padding_ms=settings.padding_ms,
        min_segment_ms=settings.min_segment_ms,
    )
    output = []
    for turn, window in zip(turns, windows, strict=True):
        row = make_segment_record(source, turn)
        row["clipMatchRatio"] = round(clip_ratio, 4)
        row["turnMatchRatio"] = round(window.match_ratio, 4)
        reason = window.reason
        speaker = turn["speakerEn"]
        if not speaker or turn["speaker"] not in {source["travelerVariant"], "派蒙"}:
            reason = "unknown_or_other_speaker"
        if reason is None and window.start_ms is not None and window.end_ms is not None:
            # 先由毫秒换算到采样点，再按位宽切出 PCM 字节。
            start_frame = window.start_ms * SAMPLE_RATE_HZ // 1000
            end_frame = window.end_ms * SAMPLE_RATE_HZ // 1000
            audio = result.pcm[
                start_frame * SAMPLE_WIDTH_BYTES : end_frame * SAMPLE_WIDTH_BYTES
            ]
            row.update(
                {
                    "startMs": window.start_ms,
                    "endMs": window.end_ms,
                    "audioPath": write_audio(
                        speaker, source["id"], turn["turnIndex"], audio
                    ),
                    "status": "aligned",
                }
            )
        else:
            row["reason"] = reason or "missing_boundary"
        output.append(row)
    return output


def review_source(
    source: VoiceRecord, reason: str, detail: str | None = None
) -> list[SegmentRecord]:
    """保留未能切分的台词及待复核原因。"""
    return [
        {**make_segment_record(source, turn), "reason": reason, "detail": detail}
        for turn in source["dialogueTurns"]
    ]


def make_segment_record(source: VoiceRecord, turn: dict[str, Any]) -> SegmentRecord:
    """生成可追溯到原始录音与轮次的标注。"""
    return {
        "schemaVersion": 1,
        "sourceVoiceId": source["id"],
        "sourceAudioPath": source["audioPath"],
        "sourceUrl": source["sourceUrl"],
        "dialogueGroupId": source["dialogueGroupId"],
        "travelerVariantEn": source["travelerVariantEn"],
        "topic": source["topic"],
        "turnIndex": turn["turnIndex"],
        "speaker": turn["speaker"],
        "speakerEn": turn["speakerEn"],
        "text": turn["text"],
        "startMs": None,
        "endMs": None,
        "audioPath": None,
        "clipMatchRatio": None,
        "turnMatchRatio": None,
        "status": "needs_review",
        "reason": None,
        "detail": None,
    }
