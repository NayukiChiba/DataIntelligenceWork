"""定义说话人样本及防止来源跨集合泄漏的划分规则。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from random import Random

from src.domain.preprocessing.voice_quality import AudioRef

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Candidate:
    """保留来源和角色标签的一条样本候选。

    Attributes:
        audio_ref: 数据清单类型及其相对音频路径。
        source_voice_id: 原始录音标注 ID。
        speaker: 说话人的英文名。
        text: 标注台词。
        dialogue_group_id: 同内容的多人录音组。
        original_sha256: 原始录音的已知音频指纹。
        turn_index: 对齐切片在原始对话中的轮次。
        start_ms: 切片在原始录音中的起点。
        end_ms: 切片在原始录音中的终点。
    """

    audio_ref: AudioRef
    source_voice_id: str
    speaker: str
    text: str
    dialogue_group_id: str | None
    original_sha256: str | None
    turn_index: int | None = None
    start_ms: int | None = None
    end_ms: int | None = None

    @property
    def key(self) -> str:
        """返回由来源及轮次组成的稳定样本标识。"""
        if self.turn_index is None:
            return self.source_voice_id
        return f"{self.source_voice_id}:{self.turn_index}"


@dataclass(frozen=True)
class NormalizedAudio:
    """标准化后的 WAV 及其可追溯信息。

    Attributes:
        source_sha256: 转换前的音频文件指纹。
        sha256: 转换后 WAV 的文件指纹。
        duration_ms: 由采样帧数计算的时长，单位为毫秒。
    """

    source_sha256: str
    sha256: str
    duration_ms: int


@dataclass(frozen=True)
class PreparedSample:
    """完成筛选和标准化的一个有效样本。

    Attributes:
        candidate: 原始样本候选。
        audio: 标准化结果。
    """

    candidate: Candidate
    audio: NormalizedAudio


def group_samples(samples: list[PreparedSample]) -> list[list[PreparedSample]]:
    """按同源录音、对话组和音频指纹合并所有相连的记录。"""
    # 并查集保留间接同源关系，防止同一录音的样本落进不同集合。
    parents = list(range(len(samples)))
    first_index = {}

    def find(index: int) -> int:
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, sample in enumerate(samples):
        candidate, audio = sample.candidate, sample.audio
        keys = (
            ("source", candidate.source_voice_id),
            ("dialogue", candidate.dialogue_group_id),
            ("recording", candidate.original_sha256),
            ("recording", audio.source_sha256),
            ("normalized", audio.sha256),
        )
        for kind, value in keys:
            if value:
                previous = first_index.setdefault((kind, value), index)
                parents[find(index)] = find(previous)
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[find(index)].append(sample)
    return list(groups.values())


def split_samples(
    groups: list[list[PreparedSample]],
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[tuple[str, str, list[PreparedSample]]], list[str]]:
    """以整组为单位划分样本，尽量覆盖各集合且保证每类有训练音频。"""
    weighted = [
        (group, Counter(item.candidate.speaker for item in group)) for group in groups
    ]
    group_counts = Counter()
    sample_counts = Counter()
    for _, weights in weighted:
        group_counts.update(weights.keys())
        sample_counts.update(weights)
    rare = {speaker for speaker, count in group_counts.items() if count < len(SPLITS)}
    targets = {}
    for speaker, count in sample_counts.items():
        val = 0 if speaker in rare else max(1, round(count * validation_ratio))
        test = 0 if speaker in rare else max(1, round(count * test_ratio))
        targets[speaker] = {
            "train": max(1, count - val - test),
            "validation": val,
            "test": test,
        }

    weighted.sort(key=lambda entry: min(sample.candidate.key for sample in entry[0]))
    random = Random(seed)
    random.shuffle(weighted)
    # 优先划分涉及多个角色的大组，同等优先级沿用固定种子的打乱顺序。
    weighted.sort(key=lambda entry: (-len(entry[1]), -len(entry[0])))
    assigned = {split: Counter() for split in SPLITS}
    remaining = group_counts.copy()
    result = []
    for group, weights in weighted:
        remaining.subtract(weights.keys())
        required_train = any(
            speaker in rare
            or (remaining[speaker] == 0 and assigned["train"][speaker] == 0)
            for speaker in weights
        )
        if required_train:
            split = "train"
        else:

            def cost(option: str) -> float:
                return sum(
                    count
                    * (
                        2 * assigned[option][speaker]
                        + count
                        - 2 * targets[speaker][option]
                    )
                    / max(1, targets[speaker][option])
                    for speaker, count in weights.items()
                )

            split = min(SPLITS, key=cost)
        assigned[split].update(weights)
        keys = sorted(sample.candidate.key for sample in group)
        group_id = sha256("\n".join(keys).encode()).hexdigest()
        result.append((group_id, split, group))
    target_counts = split_target_counts(
        sum(sample_counts.values()), validation_ratio, test_ratio
    )
    _balance_split_counts(result, assigned, target_counts, rare)
    return result, sorted(rare)


def split_target_counts(
    sample_count: int, validation_ratio: float, test_ratio: float
) -> dict[str, int]:
    """分配整数目标条数，按小数余数从大到小补齐剩余名额。"""
    validation = Fraction(str(validation_ratio))
    test = Fraction(str(test_ratio))
    exact_counts = dict(
        zip(
            SPLITS,
            (
                sample_count * ratio
                for ratio in (1 - validation - test, validation, test)
            ),
            strict=True,
        )
    )
    targets = {split: int(exact_counts[split]) for split in SPLITS}
    remainder_order = sorted(
        SPLITS, key=lambda split: exact_counts[split] - targets[split], reverse=True
    )
    for split in remainder_order[: sample_count - sum(targets.values())]:
        targets[split] += 1
    return targets


def _balance_split_counts(
    assignments: list[tuple[str, str, list[PreparedSample]]],
    speaker_counts: dict[str, Counter[str]],
    targets: dict[str, int],
    train_only: set[str],
) -> None:
    """优先移动单条组缩小配额差距，保留集合已有的角色。"""
    delta = {split: speaker_counts[split].total() - targets[split] for split in SPLITS}
    if not any(delta.values()):
        return

    # 每次移动只缩小两端的差额，已跳过的组无需重新扫描。
    order = sorted(
        range(len(assignments)),
        key=lambda index: (len(assignments[index][2]), assignments[index][0]),
    )
    for index in order:
        group_id, source, group = assignments[index]
        size = len(group)
        if delta[source] < size:
            continue
        destination = next((split for split in SPLITS if delta[split] <= -size), None)
        if destination is None:
            continue
        weights = Counter(sample.candidate.speaker for sample in group)
        if train_only.intersection(weights) or any(
            speaker_counts[source][speaker] <= count
            for speaker, count in weights.items()
        ):
            continue

        assignments[index] = (group_id, destination, group)
        speaker_counts[source].subtract(weights)
        speaker_counts[destination].update(weights)
        delta[source] -= size
        delta[destination] += size
        if not any(delta.values()):
            break
