"""学习同一配音演员的角色之间的分类边界。"""

import torch
from torch.nn import functional as F

from src.infrastructure.acquisition.voice_cast import SharedVoiceCast


def actor_role_mask(labels: list[str], cast: SharedVoiceCast) -> torch.Tensor:
    """构造每个角色的同演员角色掩码。

    Args:
        labels: 与分类器输出顺序一致的标签表。
        cast: 观测枢快照中的同配音角色及来源。
    Returns:
        行和列都是角色索引的布尔张量，每行包含角色自身。
    """
    indices = {label: index for index, label in enumerate(labels)}
    mask = torch.eye(len(labels), dtype=torch.bool)
    for roles in cast.values():
        group = torch.tensor([indices[label] for label in roles])
        mask[group[:, None], group[None, :]] = True
    return mask


def same_actor_role_loss(
    logits: torch.Tensor, targets: torch.Tensor, actor_mask: torch.Tensor
) -> torch.Tensor:
    """计算同演员角色之间的条件交叉熵。

    Args:
        logits: 使用训练分类边距的批量得分。
        targets: 此批语音的角色索引。
        actor_mask: 各角色对应的同演员标签范围。
    Returns:
        存在同演员角色的样本上的平均损失。
    """
    allowed = actor_mask[targets]
    shared = allowed.sum(1) > 1
    # 只有一类的行损失为零。全批次缺少同演员样本时仍返回有限损失。
    masked = logits.masked_fill(~allowed, -torch.inf)
    return F.cross_entropy(masked, targets, reduction="sum") / shared.sum().clamp_min(1)
