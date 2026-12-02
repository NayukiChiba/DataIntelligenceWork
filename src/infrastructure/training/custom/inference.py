"""加载自研模型检查点并按校准阈值进行实时分类。"""

from math import isfinite
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from configs.configs import SpeakerTrainingConfig
from src.infrastructure.training.custom.model import build_custom_model
from src.infrastructure.training.shared.artifacts import load_checkpoint
from src.infrastructure.training.shared.audio import LogMelFrontend, pad_window
from src.infrastructure.training.shared.device import select_device
from src.infrastructure.training.shared.scoring import best_label

CUSTOM_MODEL_DIRECTORY = "speaker_custom"


class CustomSpeakerScorer:
    """在固定三秒条件下对系统音频输出角色和校准分数。

    Attributes:
        run_id: 当前运行标识。
        labels: 模型的角色索引表。
        threshold: 验证集选择的接受阈值。
    """

    def __init__(self, checkpoint_path: Path, requested_device: str) -> None:
        """加载已完成校准的自研模型。

        Args:
            checkpoint_path: 最佳轮次检查点。
            requested_device: auto、cuda 或 cpu。
        """
        checkpoint = load_checkpoint(checkpoint_path)
        if (
            not isinstance(checkpoint.get("architecture"), str)
            or checkpoint["kind"] != "best"
        ):
            raise ValueError("需要自研模型的最佳权重")
        settings = SpeakerTrainingConfig(**checkpoint["settings"])
        if (settings.sample_rate_hz, settings.window_seconds) != (16_000, 3):
            raise ValueError("实时自研模型需要 16 kHz 三秒输入")
        self.run_id = checkpoint["run_id"]
        self.labels = checkpoint["labels"]
        self.threshold = float(checkpoint.get("threshold", -1))
        self._temperature = float(checkpoint.get("temperature", 0))
        if not 0.5 <= self.threshold <= 1 or not (
            isfinite(self._temperature) and self._temperature > 0
        ):
            raise ValueError("自研模型校准信息无效")
        self._device = select_device(requested_device)
        self._frontend = LogMelFrontend(settings).to(self._device)
        self._model = build_custom_model(
            checkpoint["architecture"], settings.n_mels, len(self.labels)
        ).to(self._device)
        self._model.load_state_dict(checkpoint["model"])
        self._model.eval()

    @torch.inference_mode()
    def logits(self, pcm: bytes) -> NDArray[np.float32]:
        """为最近三秒的 PCM 计算温度缩放后的 logits。"""
        # 以最近三秒识别，兼容实时接口允许的最长四秒 PCM。
        audio, length = pad_window(pcm[-96_000:], 48_000)
        features, frames = self._frontend(
            audio.unsqueeze(0).to(self._device),
            torch.tensor([length], device=self._device),
        )
        with torch.autocast(
            self._device.type, dtype=torch.float16, enabled=self._device.type == "cuda"
        ):
            logits = self._model(features, frames)
        return (logits[0].float() / self._temperature).cpu().numpy()

    def predict(self, pcm: bytes) -> tuple[str, str | None, float]:
        """返回最高分角色、通过阈值的角色和校准置信度。"""
        label, score = best_label(self.logits(pcm), self.labels)
        return label, label if score >= self.threshold else None, score
