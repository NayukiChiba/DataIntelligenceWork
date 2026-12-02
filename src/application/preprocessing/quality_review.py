"""从原始录音、自动切片与失败对话中生成可复现的试听任务。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
from typing import TYPE_CHECKING

from src.domain.common import Fields
from src.domain.preprocessing.voice_quality import AudioCheck, QualityRecord

if TYPE_CHECKING:
    from configs.configs import AlignmentConfig, QualityConfig

SPEAKERS = ("Aether", "Lumine", "Paimon")
REVIEW_REASONS = {
    "turn_mismatch": {"turn_mismatch", "clip_mismatch"},
    "unmatched_turn_edge": {"unmatched_turn_edge", "missing_boundary"},
    "short_segment": {"short_segment"},
}
REVIEW_VERDICTS = {
    "pass",
    "wrong_speaker",
    "speaker_bleed",
    "truncated",
    "overlap",
    "silence",
    "sound_effect",
    "other",
}


def make_candidate(
    record: QualityRecord, source: AudioCheck, audio: AudioCheck | None
) -> Fields:
    """用来源及切片指纹生成可与人工结果关联的样本。"""
    row = record.fields
    start_ms, end_ms = row.get("startMs"), row.get("endMs")
    key = (
        record.manifest,
        record.voice_id,
        record.turn_index,
        record.speaker,
        row.get("text") if record.turn_index else row.get("transcript"),
        start_ms,
        end_ms,
        source.asset.sha256 if source.asset else None,
        audio.asset.sha256 if audio and audio.asset else None,
    )
    fingerprint = review_sample_id(*key)
    return {
        "sample_id": fingerprint,
        "source_voice_id": record.voice_id,
        "turn_index": record.turn_index,
        "speaker": record.speaker,
        "source_audio_path": source.path,
        "audio_path": audio.path if audio else None,
        "text": key[4],
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": audio.asset.duration_ms if audio and audio.asset else None,
        "clip_match_ratio": row.get("clipMatchRatio"),
        "turn_match_ratio": row.get("turnMatchRatio"),
        "reason": row.get("reason"),
    }


def review_sample_id(*fields: object) -> str:
    """使用来源、标签、边界和内容指纹计算稳定的复核 ID。"""
    return sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


def select_review_queue(
    raw: list[Fields],
    aligned: list[Fields],
    review: list[Fields],
    settings: QualityConfig,
    alignment: AlignmentConfig,
) -> tuple[list[Fields], Fields]:
    """分层抽样，逐桶记录可用条数、入选数和缺额。"""
    random = Random(settings.seed)
    queue = []
    buckets = {}
    selected = set()

    def select(
        name: str, pool: list[Fields], quota: int, *, shuffle: bool = True
    ) -> None:
        candidates = {}
        for candidate in pool:
            key = (candidate["source_voice_id"], candidate["turn_index"])
            if key not in selected:
                candidates.setdefault(key, candidate)
        available = list(candidates)
        if shuffle:
            available.sort(key=lambda key: candidates[key]["sample_id"])
            random.shuffle(available)
        chosen = available[:quota]
        for key in chosen:
            queue.append({"bucket": name, **candidates[key]})
        selected.update(chosen)
        buckets[name] = {
            "target": quota,
            "available": len(available),
            "selected": len(chosen),
            "shortfall": quota - len(chosen),
        }

    counts = Counter(row["speaker"] for row in raw)
    by_speaker = defaultdict(list)
    for row in sorted(raw, key=lambda row: row["sample_id"]):
        by_speaker[row["speaker"]].append(row)
    rare = []
    for speaker in sorted(by_speaker, key=lambda name: (counts[name], name)):
        rare.append(random.choice(by_speaker[speaker]))
    # 优先保留稀有角色，避免被时长分层抢占。
    base, extra = divmod(settings.raw_samples, 3)
    select("raw_rare_speaker", rare, base, shuffle=False)
    duration_order = sorted(raw, key=lambda row: (row["duration_ms"], row["sample_id"]))
    quartile_size = (len(raw) + 3) // 4
    select("raw_short", duration_order[:quartile_size], base + (extra > 0))
    select(
        "raw_long", list(reversed(duration_order))[:quartile_size], base + (extra > 1)
    )

    for speaker in SPEAKERS:
        rows = [row for row in aligned if row["speaker"] == speaker]
        quartile_size = (len(rows) + 3) // 4
        by_margin = sorted(
            rows,
            key=lambda row: (
                min(
                    row["clip_match_ratio"] - alignment.clip_match_threshold,
                    row["turn_match_ratio"] - alignment.turn_match_threshold,
                ),
                row["sample_id"],
            ),
        )
        short = sorted(rows, key=lambda row: (row["duration_ms"], row["sample_id"]))
        for label, pool in (
            ("near_threshold", by_margin[:quartile_size]),
            ("high_match", list(reversed(by_margin))[:quartile_size]),
            ("short", short[:quartile_size]),
        ):
            select(
                f"aligned_{speaker}_{label}", pool, settings.aligned_samples_per_bucket
            )

    for label, reasons in REVIEW_REASONS.items():
        pool = sorted(
            (row for row in review if row["reason"] in reasons),
            key=lambda row: row["sample_id"],
        )
        random.shuffle(pool)
        first_by_speaker = {}
        for row in pool:
            first_by_speaker.setdefault(row["speaker"], row)
        select(
            f"review_{label}",
            [*first_by_speaker.values(), *pool],
            settings.review_samples_per_reason,
            shuffle=False,
        )
    return queue, buckets
