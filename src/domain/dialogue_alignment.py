"""将带时间戳的中文语音识别结果对齐到已有的台词轮次。"""

import unicodedata
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

SAMPLE_RATE_HZ = 16_000
SAMPLE_WIDTH_BYTES = 2


@dataclass(frozen=True)
class TimedCharacter:
    """语音识别结果中的一个字符及其时间范围。

    Attributes:
        text: 规范化后的单个文本字符。
        start_ms: 字符起点相对于原始录音的毫秒数。
        end_ms: 字符终点相对于原始录音的毫秒数。
    """

    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class TurnAlignment:
    """单轮台词的切分范围和对齐质量。

    Attributes:
        start_ms: 可导出片段的起点，待复核时为 None。
        end_ms: 可导出片段的终点，待复核时为 None。
        match_ratio: 本轮台词与识别结果相同的字符占比。
        reason: 待复核原因，对齐成功时为 None。
    """

    start_ms: int | None
    end_ms: int | None
    match_ratio: float
    reason: str | None = None


@dataclass(frozen=True)
class AnalyzedDialogue:
    """解码后的对话音频和文字时间线。

    Attributes:
        pcm: 16 kHz、单声道、16 位小端 PCM 数据。
        characters: 按时间顺序排列的识别字符。
        error: 音频无法处理时的原因，正常时为 None。
    """

    pcm: bytes
    characters: list[TimedCharacter]
    error: str | None = None


def normalize_text(text: str) -> str:
    """统一文本字符宽度并去除标点和空白。"""
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).lower() if char.isalnum()
    )


def align_turns(
    transcripts: list[str],
    recognized: list[TimedCharacter],
    *,
    duration_ms: int,
    clip_threshold: float,
    turn_threshold: float,
    padding_ms: int,
    min_segment_ms: int,
) -> tuple[float, list[TurnAlignment]]:
    """用全局字符对齐定位每轮台词，保留证据充分的边界。"""
    turns = [normalize_text(text) for text in transcripts]
    expected = "".join(turns)
    predicted = "".join(char.text for char in recognized)
    mapping = {}
    matched = set()
    for op in Levenshtein.opcodes(expected, predicted):
        src_len = op.src_end - op.src_start
        dest_len = op.dest_end - op.dest_start
        if op.tag == "equal" or (op.tag == "replace" and src_len == dest_len):
            mapping.update(
                zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end))
            )
            if op.tag == "equal":
                matched.update(range(op.src_start, op.src_end))
    denominator = max(len(expected), len(predicted))
    clip_ratio = len(matched) / denominator if denominator else 0.0
    windows = []
    offset = 0
    for text in turns:
        bounds = range(offset, offset + len(text))
        offset = bounds.stop
        ratio = sum(index in matched for index in bounds) / len(text) if text else 0.0
        anchors = [index for index in bounds if index in mapping]
        if clip_ratio < clip_threshold:
            windows.append(TurnAlignment(None, None, ratio, "clip_mismatch"))
            continue
        if not anchors or ratio < turn_threshold:
            windows.append(TurnAlignment(None, None, ratio, "turn_mismatch"))
            continue
        if anchors[0] - bounds.start > 1 or bounds.stop - 1 - anchors[-1] > 1:
            windows.append(TurnAlignment(None, None, ratio, "unmatched_turn_edge"))
            continue
        first, last = mapping[anchors[0]], mapping[anchors[-1]]
        first_start = recognized[first].start_ms
        last_end = recognized[last].end_ms
        prev_end = min(first_start, recognized[first - 1].end_ms) if first else 0
        next_start = (
            recognized[last + 1].start_ms if last + 1 < len(recognized) else duration_ms
        )
        left = (first_start + prev_end) // 2 if first else 0
        right = (
            min(next_start, (last_end + next_start) // 2)
            if last + 1 < len(recognized)
            else duration_ms
        )
        start = max(0, left, first_start - padding_ms)
        end = min(duration_ms, right, last_end + padding_ms)
        if end - start < min_segment_ms:
            windows.append(TurnAlignment(None, None, ratio, "short_segment"))
            continue
        windows.append(TurnAlignment(start, end, ratio))
    return clip_ratio, windows
