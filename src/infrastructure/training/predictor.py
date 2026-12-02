"""使用 PyTorch 加载权重并计算各句的最高角色分数。"""

from itertools import batched
from pathlib import Path

import torch

from configs.configs import SpeakerTrainingConfig
from src.application.training.speaker_prediction import ScoredTurn
from src.domain.common import Fields
from src.domain.training.timeline import parse_timeline
from src.infrastructure.training.runtime import batch_logits, select_device
from src.infrastructure.training.speaker_artifacts import load_checkpoint
from src.infrastructure.training.speaker_cnn import SpeakerCnn
from src.infrastructure.training.speaker_features import (
    PCM_SAMPLE_WIDTH_BYTES,
    LogMelFrontend,
    decode_inference_audio,
    pad_window,
    window_offsets,
)

MIN_SEGMENT_MS = 1_000


class PcmSpeakerScorer:
    """复用权重和特征提取器，对单声道 PCM 音频计算分类分数。

    Attributes:
        settings: 写入检查点的原始特征与批量参数。
    """

    def __init__(
        self, checkpoint: Fields, settings: SpeakerTrainingConfig, requested_device: str
    ) -> None:
        """加载已验证的检查点及角色分类器。"""
        self.settings = settings
        self._labels = checkpoint["labels"]
        self._device = select_device(requested_device)
        self._model = SpeakerCnn(settings.n_mels, len(self._labels)).to(self._device)
        self._model.load_state_dict(checkpoint["model"])
        self._model.eval()
        if self._device.type == "cuda":
            self._model = self._model.to(memory_format=torch.channels_last)
        self._frontend = LogMelFrontend(settings).to(self._device)

    @torch.inference_mode()
    def score(self, pcm: bytes) -> tuple[str, float]:
        """按有效音频聚合各窗口 logits，返回最高分角色及置信度。

        Args:
            pcm: 已匹配检查点采样率的 16 位小端单声道音频。
        Returns:
            英文角色标签和最高 softmax 分数。
        """
        size = self.settings.window_seconds * self.settings.sample_rate_hz
        window_bytes = size * PCM_SAMPLE_WIDTH_BYTES
        offsets = (
            offset * PCM_SAMPLE_WIDTH_BYTES
            for offset in window_offsets(len(pcm) // PCM_SAMPLE_WIDTH_BYTES, size)
        )
        windows = (
            pad_window(pcm[offset : offset + window_bytes], size) for offset in offsets
        )
        logits = torch.cat(
            [
                batch_logits(
                    self._model, self._frontend, list(batch), self._device
                ).cpu()
                for batch in batched(windows, self.settings.batch_size)
            ]
        )
        confidence, index = logits.mean(0).softmax(0).max(0)
        return self._labels[index.item()], confidence.item()


def load_speaker_checkpoint(path: Path) -> tuple[Fields, SpeakerTrainingConfig]:
    """读取最佳权重，并恢复该权重依赖的特征参数。"""
    checkpoint = load_checkpoint(path)
    if checkpoint.get("kind") != "best":
        raise ValueError("模型调用请选择 best.pt")
    return checkpoint, SpeakerTrainingConfig(**checkpoint["settings"])


@torch.inference_mode()
def score_recording(
    audio_path: Path,
    checkpoint_path: Path,
    segments_path: Path | None,
    requested_device: str,
    timeout: int,
) -> list[ScoredTurn]:
    """用检查点的特征参数和角色表计算每句的最高角色分数。

    Args:
        audio_path: 待识别的本地音频。
        checkpoint_path: 本地最佳权重的文件路径。
        segments_path: 可选的逐句时间轴 JSONL 路径。
        requested_device: 运行设备，可为 auto、cpu 或 cuda。
        timeout: 单段音频的解码超时，单位为秒。
    Returns:
        按输入顺序排列的时间段、最高分角色和分数。
    """
    checkpoint, settings = load_speaker_checkpoint(checkpoint_path)
    sample_rate = settings.sample_rate_hz
    pcm = decode_inference_audio(
        audio_path,
        sample_rate,
        timeout,
        use_timeline_decoder=segments_path is not None,
    )
    sample_count = len(pcm) // PCM_SAMPLE_WIDTH_BYTES
    duration_ms = sample_count * 1000 // sample_rate
    timeline = segments_path.read_text(encoding="utf-8-sig") if segments_path else None
    segments = parse_timeline(timeline, duration_ms)
    scorer = PcmSpeakerScorer(checkpoint, settings, requested_device)
    predictions: list[ScoredTurn] = []
    for segment in segments:
        start, end = segment["startMs"], segment["endMs"]
        if end - start < MIN_SEGMENT_MS:
            predictions.append((segment, None, None))
            continue
        start_byte = (start * sample_rate // 1000) * PCM_SAMPLE_WIDTH_BYTES
        end_byte = (end * sample_rate // 1000) * PCM_SAMPLE_WIDTH_BYTES
        speaker, confidence = scorer.score(pcm[start_byte:end_byte])
        predictions.append((segment, speaker, confidence))
    return predictions
