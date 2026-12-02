"""组装 WAV、MP3 和逐句时间轴的说话人识别。"""

from functools import partial
from pathlib import Path

from configs import paths, quality_config, speaker_training_config
from configs.configs import OutputPaths
from src.api.training.model_registry import SpeakerModels
from src.application.training.speaker_prediction import predict_recording
from src.domain.common import Fields


def predict_speakers(
    audio_path: Path,
    *,
    segments: Path | None = None,
    checkpoint: Path | None = None,
    outputs_dir: Path | None = None,
) -> list[Fields]:
    """预测单段音频或已有时间轴中各句的角色。

    Args:
        audio_path: WAV 或 MP3 录音。
        segments: 可选的逐句 JSONL 时间轴。
        checkpoint: 显式使用的自研最佳检查点，默认使用当前实时模型。
        outputs_dir: 查找权重时使用的产物根目录。
    Returns:
        依照输入行顺序排列的时间范围、台词、角色和置信度。
    """
    from src.infrastructure.training.shared.recording import score_recording

    outputs = OutputPaths((outputs_dir or paths.outputs_dir).resolve())
    scorer = SpeakerModels(outputs).select(checkpoint)
    return predict_recording(
        audio_path,
        segments,
        max(speaker_training_config.confidence_threshold, scorer.threshold),
        score=partial(
            score_recording,
            timeout=quality_config.decode_timeout_seconds,
            scorer=scorer,
        ),
    )
