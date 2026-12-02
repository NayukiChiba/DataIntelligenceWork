"""核查语音清单、音频元数据、来源对齐与训练数据泄漏风险。"""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import PurePosixPath
from statistics import median
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from src.application.preprocessing.quality_review import (
    make_candidate,
    select_review_queue,
)
from src.domain.common import Fields
from src.domain.preprocessing.voice_quality import (
    AudioCheck,
    AudioRef,
    QualityIssue,
    QualityRecord,
    QualityReport,
    VoiceManifest,
    get_text,
)

if TYPE_CHECKING:
    from configs.configs import AlignmentConfig, QualityConfig

type AudioInspector = Callable[[Iterable[AudioRef]], dict[AudioRef, AudioCheck]]


def analyze_voice_quality(
    voices: VoiceManifest,
    segments: VoiceManifest,
    inspect_audio: AudioInspector,
    settings: QualityConfig,
    alignment: AlignmentConfig,
) -> QualityReport:
    """统计原始录音和逐轮切片，附上可定位的问题与试听任务。"""
    raw_dir = voices.path.parent
    raw_rows = [
        QualityRecord("voices", line, fields, raw_dir, raw_dir)
        for line, fields in voices.rows
    ]
    segment_rows = [
        QualityRecord("segments", line, fields, segments.path.parent, raw_dir)
        for line, fields in segments.rows
    ]
    # 一次收集两份清单引用的音频，便于质检后端按真实文件路径复用解码结果。
    probes = inspect_audio(
        ref for row in (*raw_rows, *segment_rows) if (ref := row.audio_ref)
    )
    issues = [*voices.issues, *segments.issues]
    sources = {}
    source_turns = {}
    training = []
    raw_review = []
    for row in raw_rows:
        audio = probes.get(row.audio_ref) if row.audio_ref else None
        issues.extend(check_raw(row, audio))
        voice_id = row.voice_id
        if voice_id:
            if voice_id in sources:
                issues.append(
                    row.issue("duplicate_voice_id", first_line=sources[voice_id].line)
                )
            else:
                sources[voice_id] = row
                turns, turn_issues = index_turns(row)
                source_turns[voice_id] = turns
                issues.extend(turn_issues)
        config = row.fields.get("training")
        if isinstance(config, dict) and config.get("eligible") is True:
            training.append((row, audio))
            if voice_id and row.speaker and playable(audio) and audio.asset.duration_ms:
                raw_review.append(make_candidate(row, audio, audio))

    # 先建立原始语音与轮次索引，切片检查据此核对说话人、边界和原录音。
    aligned_rows = []
    aligned_review = []
    needs_review = []
    turn_lines = {}
    for row in segment_rows:
        audio = probes.get(row.audio_ref) if row.audio_ref else None
        source = sources.get(row.voice_id)
        source_audio = (
            probes.get(source.audio_ref) if source and source.audio_ref else None
        )
        marks = source_turns.get(row.voice_id, {})
        issues.extend(
            check_segment(row, audio, source, source_audio, marks.get(row.turn_index))
        )
        key = (row.voice_id, row.turn_index)
        if all(key):
            if key in turn_lines:
                issues.append(
                    row.issue("duplicate_turn_id", first_line=turn_lines[key])
                )
            else:
                turn_lines[key] = row.line
        status = row.fields.get("status")
        if status == "aligned":
            aligned_rows.append((row, audio))
            if (
                all(key)
                and row.speaker
                and playable(audio)
                and playable(source_audio)
                and audio.asset.duration_ms
                and valid_bounds(row.fields)
                and all(
                    valid_ratio(row.fields.get(field))
                    for field in ("clipMatchRatio", "turnMatchRatio")
                )
            ):
                aligned_review.append(make_candidate(row, source_audio, audio))
        elif (
            status == "needs_review"
            and all(key)
            and row.speaker
            and playable(source_audio)
        ):
            if get_text(row.fields, "reason"):
                needs_review.append(make_candidate(row, source_audio, None))

    queue, buckets = select_review_queue(
        raw_review, aligned_review, needs_review, settings, alignment
    )
    duplicate_summary, duplicate_issues = find_duplicates(
        [*raw_rows, *segment_rows], probes
    )
    grouping_summary, grouping_issues = check_dialogue_groups(segment_rows)
    issues.extend(duplicate_issues)
    issues.extend(grouping_issues)
    durations = settings.short_duration_thresholds_ms
    return QualityReport(
        {
            "input_sha256": {
                voices.path.as_posix(): voices.sha256,
                segments.path.as_posix(): segments.sha256,
            },
            "voices": {
                "rows": len(raw_rows) + len(voices.issues),
                "unique_ids": len(sources),
                "recording_modes": count_field(raw_rows, "recordingMode"),
                "audio_statuses": count_field(raw_rows, "audioStatus"),
                "audio": audio_statistics(
                    (probes[ref] for ref in probes if ref[0] == "voices"),
                    durations,
                ),
                "training": candidate_statistics(training, durations),
            },
            "segments": {
                "rows": len(segment_rows) + len(segments.issues),
                "unique_turns": len(turn_lines),
                "statuses": count_field(segment_rows, "status"),
                "review_reasons": count_field(
                    (
                        row
                        for row in segment_rows
                        if row.fields.get("status") == "needs_review"
                    ),
                    "reason",
                ),
                "audio": audio_statistics(
                    (probes[ref] for ref in probes if ref[0] == "segments"),
                    durations,
                ),
                "aligned": candidate_statistics(aligned_rows, durations),
            },
            "duplicates": duplicate_summary,
            "grouping": grouping_summary,
            "issues_by_rule": dict(
                sorted(Counter(issue.rule for issue in issues).items())
            ),
            "review": {"buckets": buckets, "queued": len(queue)},
        },
        issues,
        queue,
    )


def check_raw(row: QualityRecord, audio: AudioCheck | None) -> Iterable[QualityIssue]:
    """核查原始录音必需字段、标签关系和本地音频。"""
    fields = row.fields
    bad_fields = [
        key
        for key in ("id", "character", "characterEn", "transcript")
        if not get_text(fields, key)
    ]
    if fields.get("schemaVersion") != 2:
        bad_fields.append("schemaVersion")
    if fields.get("language") != "zh-CN":
        bad_fields.append("language")
    if not valid_source_url(get_text(fields, "sourceUrl")):
        bad_fields.append("sourceUrl")
    mode = fields.get("recordingMode")
    if mode not in ("single", "mixed", "unknown"):
        bad_fields.append("recordingMode")
    if mode == "single":
        if not row.speaker or not get_text(fields, "speaker"):
            bad_fields.append("speaker/speakerEn")
        elif fields.get("speakersEn") != [row.speaker] or fields.get("speakers") != [
            fields["speaker"]
        ]:
            yield row.issue("speaker_label_mismatch", speakers_expected=[row.speaker])
        if (
            audio
            and row.speaker
            and PurePosixPath(audio.path).parent
            != row.manifest_dir / "audio" / row.speaker
        ):
            yield row.issue("speaker_path_mismatch", expected_speaker=row.speaker)
    if mode == "mixed":
        labels = fields.get("speakersEn")
        if (
            not isinstance(labels, list)
            or len(labels) < 2
            or not all(isinstance(label, str) and label.strip() for label in labels)
        ):
            bad_fields.append("speakersEn")
        elif len(set(labels)) != len(labels):
            yield row.issue("speaker_label_mismatch", reason="duplicate_mixed_label")
        if row.speaker or not get_text(fields, "dialogueGroupId"):
            yield row.issue("mixed_recording_label_mismatch")
        if audio and not PurePosixPath(audio.path).is_relative_to(
            row.manifest_dir / "audio" / "_dialogues"
        ):
            yield row.issue("mixed_audio_path_mismatch")
    status = fields.get("audioStatus")
    if status == "not_provided":
        yield row.issue("source_audio_not_provided")
        if row.audio_ref or fields.get("audioUrl"):
            yield row.issue("audio_status_mismatch", status=status)
    elif status in ("pending", "failed"):
        yield row.issue("audio_download_incomplete", status=status)
    elif status == "downloaded":
        if not row.audio_ref:
            yield row.issue("missing_audio_path")
    else:
        bad_fields.append("audioStatus")
    if fields.get("audioPath") is not None and not row.audio_ref:
        bad_fields.append("audioPath")
    if bad_fields:
        yield row.issue("invalid_voice_fields", fields=bad_fields)

    yield from check_audio(row, audio)
    if audio and audio.asset:
        asset = audio.asset
        recorded = fields.get("audioInfo")
        if isinstance(recorded, dict):
            actual = {
                "sha256": asset.sha256,
                "sizeBytes": asset.size_bytes,
                "format": asset.format,
                "durationMs": asset.duration_ms,
                "sampleRateHz": asset.sample_rate_hz,
                "channels": asset.channels,
            }
            differences = [
                key for key, value in actual.items() if recorded.get(key) != value
            ]
            if differences:
                yield row.issue("audio_metadata_mismatch", fields=differences)
        else:
            yield row.issue("missing_audio_metadata")

    training = fields.get("training")
    if not isinstance(training, dict) or type(training.get("eligible")) is not bool:
        yield row.issue("invalid_training_fields")
    elif training["eligible"] and (
        not row.speaker
        or mode != "single"
        or training.get("speaker") != row.speaker
        or status != "downloaded"
        or not audio
        or not audio.asset
        or training.get("groupId") != audio.asset.sha256
    ):
        yield row.issue("training_label_or_group_mismatch")


def index_turns(row: QualityRecord) -> tuple[dict[int, Fields], list[QualityIssue]]:
    """索引原始对话的轮次并记录异常字段。"""
    value = row.fields.get("dialogueTurns")
    if not isinstance(value, list):
        return {}, [row.issue("invalid_dialogue_turns")]
    turns = {}
    issues = []
    for turn in value:
        index = turn.get("turnIndex") if isinstance(turn, dict) else None
        if type(index) is not int or index <= 0 or not get_text(turn, "text"):
            issues.append(row.issue("invalid_dialogue_turn"))
        elif index in turns:
            issues.append(row.issue("duplicate_source_turn", duplicate_turn=index))
        else:
            turns[index] = turn
    return turns, issues


def check_segment(
    row: QualityRecord,
    audio: AudioCheck | None,
    source: QualityRecord | None,
    source_audio: AudioCheck | None,
    turn: Fields | None,
) -> Iterable[QualityIssue]:
    """核查切片能否从来源追踪，且对应音频和文字边界一致。"""
    fields = row.fields
    bad_fields = [
        key
        for key in ("sourceVoiceId", "speaker", "speakerEn", "text", "dialogueGroupId")
        if not get_text(fields, key)
    ]
    if not row.turn_index:
        bad_fields.append("turnIndex")
    if fields.get("schemaVersion") != 1:
        bad_fields.append("schemaVersion")
    if not valid_source_url(get_text(fields, "sourceUrl")):
        bad_fields.append("sourceUrl")
    if fields.get("travelerVariantEn") not in ("Aether", "Lumine"):
        bad_fields.append("travelerVariantEn")
    for key in ("clipMatchRatio", "turnMatchRatio"):
        if (
            fields.get("status") == "aligned" or fields.get(key) is not None
        ) and not valid_ratio(fields.get(key)):
            bad_fields.append(key)
    if bad_fields:
        yield row.issue("invalid_segment_fields", fields=bad_fields)

    if source is None:
        yield row.issue("source_voice_not_found")
    else:
        compared = {
            "sourceAudioPath": "audioPath",
            "sourceUrl": "sourceUrl",
            "dialogueGroupId": "dialogueGroupId",
            "travelerVariantEn": "travelerVariantEn",
        }
        mismatches = [
            key
            for key, source_key in compared.items()
            if fields.get(key) != source.fields.get(source_key)
        ]
        if mismatches:
            yield row.issue("segment_source_mismatch", fields=mismatches)
        if turn is None:
            yield row.issue("source_turn_not_found")
        else:
            mismatches = [
                key
                for key in ("speaker", "speakerEn", "text")
                if fields.get(key) != turn.get(key)
            ]
            if mismatches:
                yield row.issue("segment_turn_mismatch", fields=mismatches)

    if fields.get("status") == "needs_review":
        if (
            row.audio_ref
            or fields.get("startMs") is not None
            or fields.get("endMs") is not None
        ):
            yield row.issue("unexpected_review_audio")
        yield row.issue(
            "needs_review", reason=get_text(fields, "reason") or "unspecified"
        )
    elif fields.get("status") == "aligned":
        if not row.audio_ref:
            yield row.issue("missing_audio_path")
        if not playable(source_audio):
            yield row.issue("segment_source_audio_unavailable")
        if not valid_bounds(fields):
            yield row.issue("invalid_segment_bounds")
        else:
            start_ms, end_ms = fields["startMs"], fields["endMs"]
            if source_audio and source_audio.asset:
                source_ms = max(
                    source_audio.decoded_duration_ms or 0,
                    source_audio.asset.duration_ms or 0,
                )
                if source_ms and end_ms > source_ms:
                    yield row.issue(
                        "segment_out_of_bounds",
                        end_ms=end_ms,
                        source_duration_ms=source_ms,
                    )
            if (
                audio
                and audio.wav_duration_ms is not None
                and abs(audio.wav_duration_ms - (end_ms - start_ms)) > 1
            ):
                yield row.issue(
                    "segment_duration_mismatch",
                    duration_ms=audio.wav_duration_ms,
                    expected_ms=end_ms - start_ms,
                )
        if audio and audio.asset:
            if (
                audio.asset.format != "wav"
                or audio.asset.sample_rate_hz != 16000
                or audio.asset.channels != 1
                or audio.wav_sample_width != 2
            ):
                yield row.issue("invalid_segment_audio_format")
            if row.speaker and PurePosixPath(audio.path).parent != (
                row.manifest_dir / "audio" / row.speaker
            ):
                yield row.issue("speaker_path_mismatch", expected_speaker=row.speaker)
    else:
        yield row.issue("invalid_segment_status")
    yield from check_audio(row, audio)


def check_audio(row: QualityRecord, audio: AudioCheck | None) -> Iterable[QualityIssue]:
    """将文件检查结果关联到引用它的每条标注。"""
    if audio and audio.problem:
        yield row.issue(audio.problem, diagnostic=audio.detail)
    if audio and audio.asset and audio.asset.metadata_error:
        yield row.issue("audio_metadata_error", diagnostic=audio.asset.metadata_error)


def valid_source_url(value: str | None) -> bool:
    """检查来源链接的结构，避免重新请求上游。"""
    if not value:
        return False
    try:
        url = urlsplit(value)
        return url.scheme in ("http", "https") and bool(url.hostname)
    except ValueError:
        return False


def valid_ratio(value: object) -> bool:
    """判断文字对齐匹配率是否有效。"""
    return type(value) in (int, float) and 0 <= value <= 1


def valid_bounds(fields: Fields) -> bool:
    """判断毫秒边界是否构成正长度区间。"""
    start, end = fields.get("startMs"), fields.get("endMs")
    return type(start) is int and type(end) is int and 0 <= start < end


def playable(audio: AudioCheck | None) -> bool:
    """判断是否成功解码了音频。"""
    return bool(audio and audio.asset and not audio.problem)


def count_field(rows: Iterable[QualityRecord], key: str) -> dict[str, int]:
    """统计清单某个文本字段的取值。"""
    return dict(
        sorted(
            Counter(get_text(row.fields, key) or "unspecified" for row in rows).items()
        )
    )


def audio_statistics(
    probes: Iterable[AudioCheck], thresholds: tuple[int, ...]
) -> Fields:
    """按唯一音频路径统计可解码文件的技术属性。"""
    unique = {audio.path: audio for audio in probes}
    assets = [audio.asset for audio in unique.values() if playable(audio)]
    return {
        "referenced_paths": len(unique),
        "local_files": sum(audio.asset is not None for audio in unique.values()),
        "decoded_files": len(assets),
        "formats": dict(sorted(Counter(asset.format for asset in assets).items())),
        "sample_rates_hz": dict(
            sorted(
                Counter(
                    asset.sample_rate_hz for asset in assets if asset.sample_rate_hz
                ).items()
            )
        ),
        "channels": dict(
            sorted(
                Counter(asset.channels for asset in assets if asset.channels).items()
            )
        ),
        "duration": duration_statistics(
            [asset.duration_ms for asset in assets if asset.duration_ms is not None],
            thresholds,
        ),
    }


def candidate_statistics(
    pairs: list[tuple[QualityRecord, AudioCheck | None]], thresholds: tuple[int, ...]
) -> Fields:
    """按清单行统计训练候选数、角色和时长。"""
    counts = Counter(row.speaker or "unspecified" for row, _ in pairs)
    durations = Counter()
    samples = []
    for row, audio in pairs:
        if playable(audio) and audio.asset.duration_ms is not None:
            durations[row.speaker or "unspecified"] += audio.asset.duration_ms
            samples.append(audio.asset.duration_ms)
    return {
        "rows": len(pairs),
        "speakers": len(counts),
        "by_speaker": {
            speaker: {"rows": count, "duration_ms": durations[speaker]}
            for speaker, count in sorted(counts.items())
        },
        "duration": duration_statistics(samples, thresholds),
    }


def duration_statistics(durations: list[int], thresholds: tuple[int, ...]) -> Fields:
    """计算毫秒时长和累计短音频数。"""
    return {
        "samples": len(durations),
        "total_ms": sum(durations),
        "min_ms": min(durations, default=None),
        "median_ms": median(durations) if durations else None,
        "max_ms": max(durations, default=None),
        "below_ms": {
            threshold: sum(value < threshold for value in durations)
            for threshold in thresholds
        },
    }


def find_duplicates(
    rows: Iterable[QualityRecord], probes: dict[AudioRef, AudioCheck]
) -> tuple[Fields, list[QualityIssue]]:
    """按文件内容聚合完全重复的记录，并核对角色标签。"""
    fingerprints = defaultdict(list)
    for row in rows:
        audio = probes.get(row.audio_ref) if row.audio_ref else None
        if audio and audio.asset:
            fingerprints[audio.asset.sha256].append((row, audio.path))
    issues = []
    stats = Counter(
        voices_groups=0,
        voices_extra_rows=0,
        segments_groups=0,
        segments_extra_rows=0,
        cross_manifest_groups=0,
        label_conflicts=0,
    )
    for fingerprint, members in sorted(fingerprints.items()):
        if len(members) < 2:
            continue
        row, _ = members[0]
        kinds = Counter(record.manifest for record, _ in members)
        speakers = sorted({record.speaker for record, _ in members if record.speaker})
        for kind, count in kinds.items():
            if count > 1:
                stats[f"{kind}_groups"] += 1
                stats[f"{kind}_extra_rows"] += count - 1
        stats["cross_manifest_groups"] += len(kinds) > 1
        stats["label_conflicts"] += len(speakers) > 1
        issues.append(
            row.issue(
                "duplicate_audio_label_conflict"
                if len(speakers) > 1
                else "exact_audio_duplicate",
                sha256=fingerprint,
                speakers=speakers,
                members=[
                    {
                        "manifest": item.manifest,
                        "source_voice_id": item.voice_id,
                        "turn_index": item.turn_index,
                        "path": path,
                        "speaker": item.speaker,
                    }
                    for item, path in members
                ],
            )
        )
    return dict(stats), issues


def check_dialogue_groups(
    rows: Iterable[QualityRecord],
) -> tuple[Fields, list[QualityIssue]]:
    """定位同源轮次和空荧版本间需要一起划分的对话。"""
    groups = defaultdict(set)
    by_source = defaultdict(set)
    repeated = defaultdict(lambda: defaultdict(list))
    for row in rows:
        group = get_text(row.fields, "dialogueGroupId")
        if not group or not row.voice_id:
            continue
        groups[group].add(row.voice_id)
        by_source[row.voice_id].add(group)
        variant = get_text(row.fields, "travelerVariantEn")
        text = get_text(row.fields, "text")
        if row.speaker == "Paimon" and text and variant in ("Aether", "Lumine"):
            normalized = "".join(
                char for char in unicodedata.normalize("NFKC", text) if char.isalnum()
            ).casefold()
            if normalized:
                repeated[group, normalized][variant].append(row)

    issues = []
    aligned_groups = 0
    for (group, _), versions in sorted(repeated.items()):
        if len(versions) == 2:
            aligned_in_both = all(
                any(row.fields.get("status") == "aligned" for row in rows)
                for rows in versions.values()
            )
            aligned_groups += aligned_in_both
            issues.append(
                versions["Aether"][0].issue(
                    "cross_variant_paimon_text",
                    dialogue_group_id=group,
                    aligned_in_both=aligned_in_both,
                    turns_by_variant={
                        variant: [
                            {
                                "source_voice_id": row.voice_id,
                                "turn_index": row.turn_index,
                            }
                            for row in rows
                        ]
                        for variant, rows in sorted(versions.items())
                    },
                )
            )
    return {
        "source_dialogues": len(by_source),
        "dialogue_groups": len(groups),
        "groups_with_multiple_sources": sum(
            len(sources) > 1 for sources in groups.values()
        ),
        "sources_in_multiple_groups": sum(
            len(items) > 1 for items in by_source.values()
        ),
        "cross_variant_paimon_text_groups": len(issues),
        "cross_variant_aligned_paimon_text_groups": aligned_groups,
    }, issues
