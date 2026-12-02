"""统计正式说话人样本的规模、时长和集合分布。"""

from collections import Counter
from dataclasses import dataclass
from statistics import median, quantiles

from src.domain.common import Fields
from src.domain.processing.speaker_samples import SPLITS

SOURCES = ("raw", "aligned")
GROUP_FIELDS = (
    "group_id",
    "source_voice_id",
    "dialogue_group_id",
    "source_sha256",
    "audio_sha256",
)


@dataclass(frozen=True)
class SampleAnalysis:
    """统计报告与绘制时长分布所需的样本数据。

    Attributes:
        summary: 可序列化的完整统计和输入指纹。
        durations_by_source: 按来源排列的时长数据，单位为毫秒。
    """

    summary: Fields
    durations_by_source: dict[str, list[int]]


def analyze_samples(
    rows: list[Fields], manifest_sha256: str, excluded: dict[str, int]
) -> SampleAnalysis:
    """统计可信清单中的角色、来源、时长和划分差异。"""
    if not rows:
        raise ValueError("正式样本清单为空")

    speakers_by_split = {split: Counter() for split in SPLITS}
    sources_by_split = {split: Counter() for split in SPLITS}
    durations_by_split = {split: [] for split in SPLITS}
    durations_by_source = {source: [] for source in SOURCES}
    groups_by_split = {split: set() for split in SPLITS}
    owners: dict[tuple[str, str], str] = {}
    sample_ids = set()
    for index, row in enumerate(rows, 1):
        sample_id, speaker, split = (
            row.get("sample_id"),
            row.get("speaker"),
            row.get("split"),
        )
        duration, turn_index = row.get("duration_ms"), row.get("turn_index")
        if (
            not isinstance(sample_id, str)
            or not sample_id.strip()
            or not isinstance(speaker, str)
            or not speaker.strip()
            or split not in SPLITS
            or type(duration) is not int
            or duration <= 0
            or (
                turn_index is not None
                and (type(turn_index) is not int or turn_index <= 0)
            )
        ):
            raise ValueError(f"第 {index} 条样本的标识、角色、集合、时长或轮次无效")
        if sample_id in sample_ids:
            raise ValueError(f"样本 ID 重复：{sample_id}")
        sample_ids.add(sample_id)

        for field in GROUP_FIELDS:
            value = row.get(field)
            if field == "dialogue_group_id" and value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"第 {index} 条样本缺少有效的 {field}")
            if owners.setdefault((field, value), split) != split:
                raise ValueError(f"样本分组跨集合：{field}={value}")

        source = "raw" if turn_index is None else "aligned"
        speakers_by_split[split][speaker] += 1
        sources_by_split[split][source] += 1
        durations_by_split[split].append(duration)
        durations_by_source[source].append(duration)
        groups_by_split[split].add(row["group_id"])

    speaker_totals = sum(speakers_by_split.values(), Counter())
    ranked = sorted(speaker_totals, key=lambda name: (-speaker_totals[name], name))
    summary = {
        "schema_version": 1,
        "input_manifest_sha256": manifest_sha256,
        "samples": len(rows),
        "speakers": len(ranked),
        "duration": describe_duration([row["duration_ms"] for row in rows]),
        "splits": {
            split: {
                "samples": len(durations_by_split[split]),
                "speakers": len(speakers_by_split[split]),
                "groups": len(groups_by_split[split]),
                "duration": describe_duration(durations_by_split[split]),
                "sources": {
                    source: sources_by_split[split][source] for source in SOURCES
                },
            }
            for split in SPLITS
        },
        "sources": {
            source: {
                "samples": len(durations_by_source[source]),
                "duration": describe_duration(durations_by_source[source]),
            }
            for source in SOURCES
        },
        "speaker_distribution": {
            "minimum": min(speaker_totals.values()),
            "median": median(speaker_totals.values()),
            "maximum": max(speaker_totals.values()),
            "below_20_samples": sum(count < 20 for count in speaker_totals.values()),
            "most_common": [ranked[0], speaker_totals[ranked[0]]],
            "least_common": [ranked[-1], speaker_totals[ranked[-1]]],
        },
        "by_speaker": {
            speaker: {
                "samples": speaker_totals[speaker],
                **{split: speakers_by_split[split][speaker] for split in SPLITS},
            }
            for speaker in sorted(ranked)
        },
        "speaker_distribution_difference": {
            split: compare_speakers(
                speakers_by_split["train"], speakers_by_split[split], ranked
            )
            for split in ("validation", "test")
        },
        "excluded": dict(sorted(excluded.items())),
        "cross_split_groups": 0,
    }
    return SampleAnalysis(summary, durations_by_source)


def describe_duration(durations: list[int]) -> Fields:
    """汇总毫秒时长。空集合无分位数，单条样本的分位数为该条时长。"""
    p90 = (
        quantiles(durations, n=10, method="inclusive")[-1]
        if len(durations) > 1
        else next(iter(durations), None)
    )
    return {
        "total_ms": sum(durations),
        "minimum_ms": min(durations, default=None),
        "median_ms": median(durations) if durations else None,
        "p90_ms": p90,
        "maximum_ms": max(durations, default=None),
    }


def compare_speakers(
    train: Counter[str], subset: Counter[str], speakers: list[str]
) -> Fields:
    """计算相对训练集的角色总变差和最大占比差异。"""
    train_count, subset_count = train.total(), subset.total()
    if not train_count or not subset_count:
        return {"total_variation": None, "largest_difference": None}
    differences = {
        speaker: subset[speaker] / subset_count - train[speaker] / train_count
        for speaker in speakers
    }
    largest = max(differences, key=lambda speaker: abs(differences[speaker]))
    return {
        "total_variation": round(
            sum(abs(value) for value in differences.values()) / 2, 8
        ),
        "largest_difference": {
            "speaker": largest,
            "percentage_points": round(100 * differences[largest], 4),
        },
    }
