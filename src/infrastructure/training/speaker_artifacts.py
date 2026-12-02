"""管理说话人训练的运行目录、检查点及逐轮日志。"""

import io
import json
import pickle
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from configs.configs import OutputPaths
from src.domain.common import Fields
from src.infrastructure.common.atomic_file import write_file

MODEL_VERSION = 1


@dataclass(frozen=True)
class SpeakerRun:
    """一个训练运行的本地数据布局。

    Attributes:
        outputs: 项目的本地产物目录。
        run_id: 在权重、图表和报告之间共用的运行标识。
    """

    outputs: OutputPaths
    run_id: str

    def __post_init__(self) -> None:
        """校验运行标识和写入路径。"""
        if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z_[a-f0-9]{8}", self.run_id):
            raise ValueError("训练运行标识无效")
        if any(
            path.resolve() != path
            for path in (self.weights, self.figures, self.reports)
        ):
            raise ValueError("训练产物目录经过重定向")

    @property
    def weights(self) -> Path:
        """返回权重目录。"""
        return self.outputs.weights_dir / "speaker_cnn" / self.run_id

    @property
    def figures(self) -> Path:
        """返回图表目录。"""
        return self.outputs.figures_dir / "speaker_cnn" / self.run_id

    @property
    def reports(self) -> Path:
        """返回报告目录。"""
        return self.outputs.reports_dir / "speaker_cnn" / self.run_id


def new_run(outputs: OutputPaths) -> SpeakerRun:
    """为一次独立训练选择新目录。"""
    now = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return SpeakerRun(outputs, f"{now}_{uuid4().hex[:8]}")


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


def save_history(run: SpeakerRun, history: list[Fields]) -> None:
    """逐轮写出统计，续训时以最近一次完整检查点的历史为准。"""
    history_jsonl = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in history
    )
    write_file(run.reports / "history.jsonl", history_jsonl)


def mark_completed(run: SpeakerRun) -> None:
    """发布最近一次完整训练的最佳权重入口。"""
    write_json(
        run.outputs.weights_dir / "speaker_cnn" / "latest.json",
        {"run_id": run.run_id},
    )


def latest_checkpoint(outputs: OutputPaths) -> Path:
    """根据完成记录获取默认权重路径。"""
    latest = outputs.weights_dir / "speaker_cnn" / "latest.json"
    try:
        result = json.loads(latest.read_bytes())
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "尚无完成的说话人训练，请先运行 train-speaker"
        ) from error
    run_id = result.get("run_id") if isinstance(result, dict) else None
    if not isinstance(run_id, str):
        raise ValueError("最近训练记录中的运行标识无效")
    return SpeakerRun(outputs, run_id).weights / "best.pt"
