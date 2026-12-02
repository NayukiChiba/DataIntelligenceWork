"""使用随机初始化的残差时序网络识别角色。"""

import torch
from torch import nn

CUSTOM_ARCHITECTURE = "residual_tdnn_attention_v1"


def build_custom_model(architecture: str, n_mels: int, num_speakers: int) -> nn.Module:
    """按检查点架构版本构建自研模型。"""
    from src.infrastructure.training.custom.spectral_model import (
        SPECTRAL_ARCHITECTURE,
        SpectralSpeaker,
    )

    if architecture == CUSTOM_ARCHITECTURE:
        return CustomSpeaker(n_mels, num_speakers)
    if architecture == SPECTRAL_ARCHITECTURE:
        return SpectralSpeaker(n_mels, num_speakers)
    raise ValueError(f"未知自研模型架构：{architecture}")


class TemporalResidual(nn.Module):
    """对有效语音帧做带扩张率的时序卷积。"""

    def __init__(self, channels: int, dilation: int) -> None:
        """构建残差块。

        Args:
            channels: 输入和输出的共享通道数。
            dilation: 三点卷积的采样间距。
        """
        super().__init__()
        self.temporal = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """计算残差，将无效位置的激活清零。"""
        hidden = self.temporal(features).transpose(1, 2)
        hidden = nn.functional.gelu(self.norm(hidden)).transpose(1, 2)
        return (features + hidden).masked_fill(~mask, 0)


class CustomSpeaker(nn.Module):
    """从 Log-Mel 频谱端到端训练的 192 维角色声纹模型。"""

    def __init__(self, n_mels: int, num_speakers: int) -> None:
        """构建时序编码器、注意力池化和角色分类头。

        Args:
            n_mels: 输入频带数。
            num_speakers: 训练标签中的角色数。
        """
        super().__init__()
        self.stem = nn.Conv1d(n_mels, 128, 5, padding=2)
        self.blocks = nn.ModuleList(TemporalResidual(128, size) for size in (1, 2, 4))
        self.attention = nn.Sequential(
            nn.Conv1d(128, 64, 1), nn.Tanh(), nn.Conv1d(64, 1, 1)
        )
        self.embedding = nn.Sequential(
            nn.Linear(256, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.2)
        )
        self.classifier = nn.Linear(192, num_speakers)

    def forward(self, features: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """对有效时序做加权均值和标准差池化，再计算角色 logits。

        Args:
            features: 形状为批量、单通道、Mel 频带、帧数的频谱张量。
            frames: 每条频谱的有效帧数，至少为一。
        Returns:
            对应各角色的分类 logits。
        """
        mask = (
            torch.arange(features.shape[-1], device=features.device)[None]
            < frames[:, None]
        )[:, None]
        hidden = self.stem(features.squeeze(1).masked_fill(~mask, 0)).masked_fill(
            ~mask, 0
        )
        for block in self.blocks:
            hidden = block(hidden, mask)
        attention = (
            self.attention(hidden).float().masked_fill(~mask, -torch.inf).softmax(-1)
        )
        hidden = hidden.float()
        mean = (hidden * attention).sum(-1)
        variance = ((hidden - mean.unsqueeze(-1)).square() * attention).sum(-1)
        pooled = torch.cat((mean, variance.clamp_min(1e-6).sqrt()), dim=1)
        return self.classifier(self.embedding(pooled))
