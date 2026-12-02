"""从随机初始化学习局部时频结构和角色声纹。"""

import torch
from torch import nn
from torch.nn import functional as F

SPECTRAL_ARCHITECTURE = "spectral_residual_cosine_v2"
COSINE_SCALE = 20.0


def _mask(features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """返回广播到时频张量的有效帧掩码。"""
    time = torch.arange(features.shape[-1], device=features.device)
    return (time[None, :] < lengths[:, None])[:, None, None, :]


class SpectralResidual(nn.Module):
    """使用局部时频卷积和残差连接编码音色。

    Attributes:
        conv: 首层时频卷积，决定输出的时间和频率分辨率。
        norm: 首层卷积的批归一化。
        out: 保持输出分辨率的第二层卷积和批归一化。
        skip: 将残差分支对齐到主分支形状的投影。
        time_stride: 用于更新有效帧数的时间步幅。
    """

    def __init__(self, inputs: int, outputs: int, stride: tuple[int, int]) -> None:
        """构建两层卷积和可选的残差投影。

        Args:
            inputs: 输入通道数。
            outputs: 输出通道数。
            stride: 首层卷积在频率和时间方向的步幅。
        """
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(outputs)
        self.out = nn.Sequential(
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = (
            nn.Identity()
            if inputs == outputs and stride == (1, 1)
            else nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
        )
        self.time_stride = stride[1]

    def forward(
        self, features: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """传播卷积后的有效帧数，并清除无效激活。

        Args:
            features: 按批次、通道、频率和时间排列的特征。
            lengths: 每条样本的有效时间帧数。
        Returns:
            下采样后的特征和对应的有效帧数。
        """
        hidden = self.conv(features)
        lengths = (lengths + self.time_stride - 1) // self.time_stride
        mask = _mask(hidden, lengths)
        hidden = F.silu(self.norm(hidden)).masked_fill(~mask, 0)
        hidden = F.silu(self.out(hidden) + self.skip(features)).masked_fill(~mask, 0)
        return hidden, lengths


class SpectralSpeaker(nn.Module):
    """以时频残差骨干、注意力池化和余弦分类学习角色声纹。

    Attributes:
        stem: 对时频输入做初始卷积和下采样。
        blocks: 逐步提取局部音色特征的残差块。
        frame_projection: 将每帧的频率和通道特征映射到同一向量空间。
        attention: 对各个有效帧计算池化权重。
        embedding: 将池化的均值和标准差转换为声纹向量。
        classifier: 保存各角色的余弦分类权重。
    """

    def __init__(self, n_mels: int, num_speakers: int) -> None:
        """构建独立随机初始化的分类器。

        Args:
            n_mels: 输入 Mel 频带数。
            num_speakers: 正式训练角色数。
        """
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        layers = []
        channels = 32
        bands = (n_mels + 1) // 2
        for width, depth, stride in (
            (32, 2, (1, 1)),
            (48, 2, (2, 2)),
            (80, 3, (2, 2)),
            (128, 2, (2, 1)),
        ):
            layers.append(SpectralResidual(channels, width, stride))
            layers.extend(
                SpectralResidual(width, width, (1, 1)) for _ in range(depth - 1)
            )
            channels = width
            bands = (bands + stride[0] - 1) // stride[0]
        self.blocks = nn.ModuleList(layers)
        self.frame_projection = nn.Sequential(
            nn.Conv1d(channels * bands, 192, 1), nn.SiLU()
        )
        self.attention = nn.Sequential(
            nn.Conv1d(192, 64, 1), nn.Tanh(), nn.Conv1d(64, 1, 1)
        )
        self.embedding = nn.Sequential(nn.Linear(384, 192), nn.LayerNorm(192))
        self.classifier = nn.Linear(192, num_speakers, bias=False)

    def forward(self, features: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """对可用帧做统计池化，返回余弦分类 logits。

        Args:
            features: 按批次、单通道、Mel 频率和时间排列的 Log-Mel。
            frames: 每条样本在输入频谱中的有效时间帧数。
        Returns:
            按批次和角色索引排列的分类 logits。
        """
        return self.classify(self.encode(features, frames))

    def encode(self, features: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """从有效时频帧提取归一化的声纹。

        Args:
            features: 批量 Log-Mel 特征。
            frames: 各样本的有效时间帧数。
        Returns:
            每条语音的单位长度声纹向量。
        """
        hidden = self.stem(
            features.masked_fill(~_mask(features, frames), 0).contiguous(
                memory_format=torch.channels_last
            )
        )
        frames = (frames + 1) // 2
        hidden = hidden.masked_fill(~_mask(hidden, frames), 0)
        for block in self.blocks:
            hidden, frames = block(hidden, frames)
        frames_mask = _mask(hidden, frames).squeeze(2)
        hidden = self.frame_projection(hidden.flatten(1, 2))
        attention = (
            self.attention(hidden)
            .float()
            .masked_fill(~frames_mask, -torch.inf)
            .softmax(-1)
        )
        hidden = hidden.float()
        mean = (attention * hidden).sum(-1)
        variance = (attention * (hidden - mean.unsqueeze(-1)).square()).sum(-1)
        embedding = self.embedding(
            torch.cat((mean, variance.clamp_min(1e-6).sqrt()), dim=1)
        )
        return F.normalize(embedding.float())

    def classify(self, embedding: torch.Tensor) -> torch.Tensor:
        """按声纹与角色原型的余弦相似度分类。

        Args:
            embedding: 归一化的批量声纹向量。
        Returns:
            按批次和角色索引排列的分类 logits。
        """
        return (
            F.linear(
                embedding,
                F.normalize(self.classifier.weight.float()),
            )
            * COSINE_SCALE
        )
