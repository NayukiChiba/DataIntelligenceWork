"""组装对话切分用例并导出音频与标注。"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from filelock import FileLock

from configs import alignment_config, paths
from src.infrastructure.acquisition.raw_voices import FileRawVoiceReader
from src.infrastructure.common.atomic_file import write_file


@dataclass(frozen=True)
class DialogueSplitResult:
    """本次切分写入的位置和覆盖统计。

    Attributes:
        output_dir: 保存切片、轮次清单和覆盖报告的目录。
        coverage: 切分用例生成的覆盖统计，与 coverage.json 一致。
    """

    output_dir: Path
    coverage: dict[str, Any]


def export_dialogue_segments(
    *,
    output_dir: Path | None = None,
    limit: int | None = None,
    notify: Callable[[str], None] | None = None,
) -> DialogueSplitResult:
    """识别旅行者与派蒙的原录音并按轮次导出切片。

    Args:
        output_dir: 自定义输出目录。默认使用数据集的 interim/segments/。
        limit: 试切的录音数，省略时处理全部录音。
        notify: 可选的字符串进度回调。
    Returns:
        切片位置和覆盖统计。
    Raises:
        ValueError: 输出目录与数据布局冲突，或试切数量无效。
        OSError: 读取输入、准备模型或写出文件失败。
    """
    layout = paths.voice_data
    destination = (output_dir or layout.segments_dir).resolve()
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("录音数量必须大于零")
    if destination.is_relative_to(layout.root_dir) and not (
        destination.is_relative_to(layout.interim_dir)
        and destination != layout.interim_dir
        and not destination.is_relative_to(layout.quality_dir)
        and not destination.is_relative_to(layout.models_dir)
    ):
        raise ValueError("数据集内的切片输出必须使用 interim/ 下的独立目录。")

    from src.application.preprocessing.dialogue_segments import split_traveler_dialogues
    from src.infrastructure.preprocessing.dialogue_audio import (
        ParaformerRecognizer,
        write_wav,
    )

    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / "split.lock", timeout=0):
        settings = alignment_config
        model = ParaformerRecognizer(
            layout.models_dir / "paraformer_zh_2023_09_14", settings
        )
        records, coverage = split_traveler_dialogues(
            FileRawVoiceReader(layout.raw_dir),
            model,
            partial(write_wav, destination),
            settings,
            notify=notify or (lambda _message: None),
            limit=limit,
        )
        write_file(
            destination / "turns.jsonl",
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in records
            ),
        )
        write_file(
            destination / "coverage.json",
            json.dumps(coverage, ensure_ascii=False, indent=2) + "\n",
        )
    return DialogueSplitResult(destination, coverage)
