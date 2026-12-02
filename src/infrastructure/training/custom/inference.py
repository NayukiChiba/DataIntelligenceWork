"""加载自研模型检查点并按校准阈值进行实时分类。"""

from math import isfinite
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn import functional as F

from configs.configs import SpeakerTrainingConfig
from src.infrastructure.training.custom.model import build_custom_model
from src.infrastructure.training.shared.artifacts import load_checkpoint
from src.infrastructure.training.shared.audio import LogMelFrontend, pad_window
from src.infrastructure.training.shared.device import AudioWindow, select_device
from src.infrastructure.training.shared.scoring import best_label

CUSTOM_MODEL_DIRECTORY = "speaker_custom"
ENSEMBLE_ARCHITECTURE = "speaker_ensemble_v1"


def scale_by_frequency_consistency(
    scores: torch.Tensor, views: list[torch.Tensor], weight: float
) -> torch.Tensor:
    """按轻微频响扰动下的角色一致率缩放融合分数。

    Args:
        scores: 原始音频的融合得分。
        views: 两种频响变化后的融合得分。
        weight: 所有扰动均不支持原排序时的最大缩放幅度。
    Returns:
        保持原有角色排序的融合得分。
    """
    original = scores.argmax(1)
    agreements = torch.stack([(view.argmax(1) == original).float() for view in views])
    return scores * (1 - weight * (1 - agreements.mean(0)[:, None]))


def _frequency_view(
    waveform: torch.Tensor, lengths: torch.Tensor, coefficient: float
) -> torch.Tensor:
    """轻微改变频响并清除有效音频之外的填充。"""
    previous = F.pad(waveform[:, :-1], (1, 0))
    invalid = (
        torch.arange(waveform.shape[-1], device=waveform.device)[None, :]
        >= lengths[:, None]
    )
    return (waveform + coefficient * previous).masked_fill(invalid, 0)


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
        self._same_actor_roles: frozenset[str] = frozenset()
        self._same_actor_threshold = self.threshold
        group = checkpoint.get("same_actor_acceptance")
        if group is not None:
            if not isinstance(group, dict):
                raise ValueError("同演员角色的阈值信息无效")
            roles = group.get("roles")
            threshold = group.get("threshold")
            if (
                not isinstance(roles, list)
                or not roles
                or any(
                    not isinstance(role, str) or role not in self.labels
                    for role in roles
                )
                or not isinstance(threshold, (int, float))
                or not self.threshold <= threshold <= 1
            ):
                raise ValueError("同演员角色的列表或阈值无效")
            self._same_actor_roles = frozenset(roles)
            self._same_actor_threshold = float(threshold)
        self._device = select_device(requested_device)
        members, weights = [checkpoint], [1.0]
        self._frequency_weight = 0.0
        self._frequency_strength = 0.0
        if checkpoint["architecture"] == ENSEMBLE_ARCHITECTURE:
            payload = checkpoint["model"]
            members = payload.get("members")
            weights = payload.get("weights")
            self._frequency_weight = float(
                payload.get("frequency_consistency_weight", 0.0)
            )
            self._frequency_strength = float(
                payload.get("frequency_probe_strength", 0.0)
            )
            if (
                not isinstance(members, list)
                or not isinstance(weights, list)
                or len(members) != 2
                or len(weights) != 2
                or any(
                    not isinstance(weight, (int, float)) or not 0 < weight < 1
                    for weight in weights
                )
                or abs(sum(weights) - 1) > 1e-6
                or not 0 <= self._frequency_weight < 1
                or (self._frequency_weight and not 0 < self._frequency_strength < 1)
            ):
                raise ValueError("自研融合权重的成员或比例无效")
        self._members: list[tuple[LogMelFrontend, nn.Module, float]] = []
        for member, weight in zip(members, weights, strict=True):
            if not isinstance(member, dict) or not all(
                key in member for key in ("architecture", "settings", "model")
            ):
                raise ValueError("自研融合成员缺少架构、特征配置或权重")
            features = SpeakerTrainingConfig(**member["settings"])
            if (features.sample_rate_hz, features.window_seconds) != (16_000, 3):
                raise ValueError("自研融合成员需要 16 kHz 三秒输入")
            frontend = LogMelFrontend(features).to(self._device)
            model = build_custom_model(
                member["architecture"], features.n_mels, len(self.labels)
            ).to(self._device)
            model.load_state_dict(member["model"])
            self._members.append((frontend, model.eval(), weight))

    @torch.inference_mode()
    def logits(self, pcm: bytes) -> NDArray[np.float32]:
        """为最近三秒的 PCM 计算温度缩放后的 logits。"""
        # 以最近三秒识别，兼容实时接口允许的最长四秒 PCM。
        window = pad_window(pcm[-96_000:], 48_000)
        return (self.batch_logits([window])[0] / self._temperature).numpy()

    @torch.inference_mode()
    def batch_logits(
        self, windows: list[AudioWindow], *, frequency_coefficient: float = 0.0
    ) -> torch.Tensor:
        """对固定输入窗口计算未缩放的分类得分。

        Args:
            windows: 已补齐的波形与各自有效采样点数。
            frequency_coefficient: 复用同一波形处理生成单一频响测试视图。
        Returns:
            位于 CPU 的批量分类得分，按角色索引排列。
        """
        audio, lengths = zip(*windows, strict=True)
        waveform = torch.stack(audio).to(self._device)
        valid = torch.tensor(lengths, device=self._device)
        if frequency_coefficient:
            waveform = _frequency_view(waveform, valid, frequency_coefficient)
        scores = self._raw_scores(waveform, valid)
        if self._frequency_weight:
            views = [
                self._raw_scores(_frequency_view(waveform, valid, coefficient), valid)
                for coefficient in (-self._frequency_strength, self._frequency_strength)
            ]
            scores = scale_by_frequency_consistency(
                scores, views, self._frequency_weight
            )
        return scores.cpu()

    def _raw_scores(self, waveform: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """在当前设备上计算各来源加权后的分类得分。"""
        outputs = []
        for frontend, model, weight in self._members:
            features, frames = frontend(waveform, valid)
            with torch.autocast(
                self._device.type,
                dtype=torch.float16,
                enabled=self._device.type == "cuda",
            ):
                logits = model(features, frames)
            outputs.append(weight * logits.float())
        return torch.stack(outputs).sum(0)

    def predict(self, pcm: bytes) -> tuple[str, str | None, float]:
        """返回最高分角色、通过阈值的角色和校准置信度。"""
        label, score = best_label(self.logits(pcm), self.labels)
        return label, label if score >= self.threshold_for(label) else None, score

    def threshold_for(self, label: str, /) -> float:
        """返回该角色经过验证校准的接受阈值。

        Args:
            label: 模型预测的角色标签。
        Returns:
            适用的全局或同演员分组阈值。
        """
        return (
            self._same_actor_threshold
            if label in self._same_actor_roles
            else self.threshold
        )
