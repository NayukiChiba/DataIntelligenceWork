"""定义说话人模型的评分契约和通用置信度计算。"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class SpeakerScorer(Protocol):
    """可为单个 PCM 窗口计算已校准分类分数的模型。

    Attributes:
        run_id: 训练权重的运行标识。
        labels: 分类索引对应的角色名。
        threshold: 模型验证阶段选择的接受阈值。
    """

    run_id: str
    labels: list[str]
    threshold: float

    def logits(self, pcm: bytes) -> NDArray[np.float32]:
        """返回一段 16 kHz 单声道 PCM 的分类 logits。"""
        ...

    def threshold_for(self, label: str, /) -> float:
        """返回该角色用于接受预测的置信阈值。"""
        ...


def best_label(logits: NDArray[np.float32], labels: list[str]) -> tuple[str, float]:
    """稳定计算最高分类概率并返回对应角色。"""
    index = int(logits.argmax())
    confidence = float(1 / np.exp(logits - logits[index]).sum())
    return labels[index], confidence
