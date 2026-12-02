"""执行说话人识别并应用置信度阈值。"""

from collections.abc import Callable
from pathlib import Path

from src.domain.common import Fields

type ScoredTurn = tuple[Fields, str | None, float | None]
type ScoreRecording = Callable[[Path, Path, Path | None, str, int], list[ScoredTurn]]


def predict_recording(
    audio_path: Path,
    checkpoint_path: Path,
    segments_path: Path | None,
    confidence_threshold: float,
    requested_device: str,
    timeout: int,
    *,
    score: ScoreRecording,
) -> list[Fields]:
    """调用模型并将低置信度的角色留待确认。

    Args:
        audio_path: 待识别的录音路径。
        checkpoint_path: 用于本次调用的最佳权重路径。
        segments_path: 可选的逐句时间轴 JSONL 路径。
        confidence_threshold: 接受最高分角色的最低置信度。
        requested_device: 运行设备，可为 auto、cpu 或 cuda。
        timeout: 单段音频的解码超时，单位为秒。
        score: 返回各句的最高分角色、置信度和时间范围。
    Returns:
        时间范围、台词、可接受的角色和置信度。
    """
    return [
        {
            **segment,
            "speakerEn": speaker
            if confidence is not None and confidence >= confidence_threshold
            else None,
            "confidence": confidence,
        }
        for segment, speaker, confidence in score(
            audio_path, checkpoint_path, segments_path, requested_device, timeout
        )
    ]
