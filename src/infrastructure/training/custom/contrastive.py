"""用同角色的不同台词约束自研声纹向量。"""

from collections import defaultdict
from collections.abc import Iterator
from itertools import batched
from random import Random

import torch

from src.infrastructure.training.shared.dataset import SpeakerExample


def paired_batches(
    examples: list[SpeakerExample], batch_size: int, random: Random
) -> Iterator[tuple[SpeakerExample, ...]]:
    """打散同角色的两条台词，使它们能在同批次提供正样本。

    Args:
        examples: 正式训练集的样本列表。
        batch_size: 每批最多使用的样本数，至少为两条。
        random: 当前训练轮次的随机源。
    Yields:
        批次中的样本，每条样本在一轮内出现一次。
    """
    by_speaker = defaultdict(list)
    for example in examples:
        by_speaker[example.label].append(example)
    pairs = []
    for group in by_speaker.values():
        random.shuffle(group)
        pairs.extend(batched(group, 2))
    random.shuffle(pairs)
    for batch in batched(pairs, batch_size // 2):
        yield tuple(example for group in batch for example in group)


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """最大化同角色样本相对其他样本的余弦相似度。

    Args:
        embeddings: 已做 L2 归一化的批量声纹。
        targets: 每条语音的角色索引。
        temperature: 缩放嵌入相似度的正数。
    Returns:
        有同角色配对的锚点上的平均对比损失。
    """
    if len(embeddings) < 2:
        return embeddings.sum() * 0
    similarities = embeddings @ embeddings.T / temperature
    self_mask = torch.eye(len(targets), dtype=torch.bool, device=targets.device)
    positives = (targets[:, None] == targets[None, :]) & ~self_mask
    counts = positives.sum(1)
    normalizer = similarities.masked_fill(self_mask, -torch.inf).logsumexp(1)
    positive_mean = similarities.masked_fill(~positives, 0).sum(1) / counts.clamp_min(1)
    has_positive = counts > 0
    losses = (normalizer - positive_mean).masked_fill(~has_positive, 0)
    return losses.sum() / has_positive.sum().clamp_min(1)
