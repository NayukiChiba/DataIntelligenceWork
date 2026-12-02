"""判定系统播放音频是否足够响，并应用模型的角色接受阈值。"""

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from struct import iter_unpack
from typing import Literal

type LiveState = Literal["silence", "unknown", "detected"]
type ScorePcm = Callable[[bytes], tuple[str | None, float, str]]


@dataclass(frozen=True)
class LivePrediction:
    """一个系统音频窗口的识别结果。

    Attributes:
        state: 无声、待确认或已识别。
        speaker_en: 达到阈值的角色英文名。
        confidence: 最高类别分数，无声时为 None。
        model_run: 权重所属的训练运行标识，无声时为 None。
    """

    state: LiveState
    speaker_en: str | None = None
    confidence: float | None = None
    model_run: str | None = None


def recognize_live_pcm(
    pcm: bytes, *, rms_floor: float, threshold: float, score: ScorePcm
) -> LivePrediction:
    """在音频达到最低有效值时执行模型分类。"""
    if not pcm or len(pcm) % 2:
        raise ValueError("PCM 须包含完整的 16 位采样点")
    mean_square = sum(sample * sample for (sample,) in iter_unpack("<h", pcm)) / (
        len(pcm) // 2
    )
    if sqrt(mean_square) / 32768 < rms_floor:
        return LivePrediction("silence")
    label, confidence, run = score(pcm)
    if label is None or confidence < threshold:
        return LivePrediction("unknown", confidence=confidence, model_run=run)
    return LivePrediction("detected", label, confidence, run)
