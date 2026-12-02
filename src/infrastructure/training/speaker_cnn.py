"""使用三层时频卷积识别说话人。"""

import torch
from torch import nn


class SpeakerCnn(nn.Module):
    """卷积、时间统计池化及角色分类器。

    Attributes:
        encoder: 通道数为 32、64、128 的卷积特征提取器。
        classifier: 将时序特征映射到角色 logits 的全连接网络。
    """

    def __init__(self, n_mels: int, num_speakers: int) -> None:
        """设置模型频带数和角色数。

        Args:
            n_mels: 输入的 Mel 频带数。
            num_speakers: 分类角色数量。
        """
        super().__init__()
        blocks = []
        in_channels = 1
        for channels in (32, 64, 128):
            blocks.extend(
                [
                    nn.Conv2d(
                        in_channels, channels, kernel_size=3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, ceil_mode=True),
                ]
            )
            in_channels = channels
        self.encoder = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Linear(2 * 128 * ((n_mels + 7) // 8), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_speakers),
        )

    def forward(self, features: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """对有效时序特征做统计池化，输出角色分类分数。

        Args:
            features: 形状为批量、通道、Mel 频带、时间帧的频谱张量。
            frames: 每条频谱在卷积前的有效时间帧数。
        Returns:
            每条录音对应的角色 logits，保留输入批次顺序。
        """
        encoded = self.encoder(features).float()
        # 三层池化都向上取整，掩码需要按同样的规则缩短。
        pooled_frames = ((frames + 7) // 8).clamp(max=encoded.shape[-1])
        mask = (
            torch.arange(encoded.shape[-1], device=encoded.device)[None]
            < pooled_frames[:, None]
        )[:, None, None]
        scale = pooled_frames[:, None, None]
        mean = (encoded * mask).sum(dim=-1) / scale
        centered = (encoded - mean.unsqueeze(-1)) * mask
        variance = centered.square().sum(dim=-1) / scale
        deviation = variance.clamp_min(1e-6).sqrt()
        return self.classifier(torch.cat((mean, deviation), dim=1).flatten(1))
