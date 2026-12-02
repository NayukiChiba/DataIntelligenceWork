"""组装说话人模型的训练与调用入口。"""

from collections.abc import Callable
from functools import partial
from pathlib import Path

from configs import paths, quality_config, speaker_training_config, swanlab_config
from configs.configs import OutputPaths, VoiceDataPaths
from src.domain.common import Fields
from src.domain.training.speaker_evaluation import SpeakerTrainingResult


def train_speaker_model(
    *,
    dataset_dir: Path | None = None,
    outputs_dir: Path | None = None,
    resume: Path | None = None,
    notify: Callable[[str], None] | None = None,
) -> SpeakerTrainingResult:
    """训练、验证并在固定测试集上评估说话人 CNN。

    Args:
        dataset_dir: 可选的语音数据集根目录。
        outputs_dir: 可选的本地产物根目录。
        resume: 用于续训的运行目录中的 last.pt。
        notify: 可选的进度回调。
    Returns:
        最佳轮次、测试指标、权重和报告。
    """
    from src.application.training.speaker_training import train_from_manifest
    from src.infrastructure.processing.analysis_files import read_processed_samples
    from src.infrastructure.training.swanlab_tracking import track_training
    from src.infrastructure.training.trainer import fit_speaker

    dataset = VoiceDataPaths((dataset_dir or paths.voice_dataset_dir).resolve())
    outputs = OutputPaths((outputs_dir or paths.outputs_dir).resolve())
    if outputs.root_dir.is_relative_to(dataset.root_dir):
        raise ValueError("训练产物目录必须位于数据集之外")
    progress = notify or (lambda _message: None)
    return train_from_manifest(
        dataset.processed_dir,
        read_samples=read_processed_samples,
        fit=partial(
            fit_speaker,
            dataset,
            outputs,
            speaker_training_config,
            resume,
            progress,
            tracker=partial(
                track_training,
                settings=swanlab_config,
                env_file=paths.env_file,
                notify=progress,
            ),
        ),
    )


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
        checkpoint: 可选最佳权重，省略时取最近完成的权重。
        outputs_dir: 查找默认权重时使用的本地产物根目录。
    Returns:
        依照输入行顺序的时间范围、台词、角色和置信度。
    """
    from src.application.training.speaker_prediction import predict_recording
    from src.infrastructure.training.predictor import score_recording
    from src.infrastructure.training.speaker_artifacts import latest_checkpoint

    outputs = OutputPaths((outputs_dir or paths.outputs_dir).resolve())
    weights = checkpoint or latest_checkpoint(outputs)
    settings = speaker_training_config
    return predict_recording(
        audio_path,
        weights,
        segments,
        settings.confidence_threshold,
        settings.device,
        quality_config.decode_timeout_seconds,
        score=score_recording,
    )
