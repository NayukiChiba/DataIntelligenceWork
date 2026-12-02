"""管理说话人训练的运行目录、检查点及逐轮日志。"""

import io
import json
import pickle
from pathlib import Path

import torch

from src.domain.common import Fields
from src.infrastructure.common.atomic_file import write_file

MODEL_VERSION = 1


def save_checkpoint(path: Path, checkpoint: Fields) -> None:
    """原子发布仅包含权重、状态和基础类型的检查点。"""
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    write_file(path, buffer.getvalue())


def load_checkpoint(path: Path) -> Fields:
    """安全读取可移植到 CPU 的模型检查点。"""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError) as error:
        raise ValueError("无法读取说话人检查点") from error
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema_version") != MODEL_VERSION
    ):
        raise ValueError("检查点版本无效")
    labels = checkpoint.get("labels")
    if (
        checkpoint.get("kind") not in ("best", "last")
        or not isinstance(checkpoint.get("settings"), dict)
        or not isinstance(checkpoint.get("model"), dict)
        or not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("检查点缺少有效配置、标签或模型权重")
    return checkpoint


def write_json(path: Path, data: object) -> None:
    """以 UTF-8 原子写入结构化结果。"""
    write_file(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
