"""从命令行切分旅行者与派蒙对话。"""

import json
import sys
from functools import partial
from pathlib import Path

from filelock import FileLock, Timeout

from configs.configs import APP_CONFIG, PATHS
from src.api import create_voice_service
from src.application.dialogue_segments import split_traveler_dialogues
from src.infrastructure.atomic_file import write_file
from src.infrastructure.dialogue_audio import ParaformerRecognizer, write_wav


def run_dialogue_split(output_dir: Path | None, limit: int | None) -> int:
    """运行本地对话切分并写出独立的标注文件。"""
    dataset_dir = PATHS.voice_dataset_dir
    destination = (output_dir or dataset_dir / "segments").resolve()
    if destination == dataset_dir or destination.is_relative_to(dataset_dir / "audio"):
        print("切片输出目录必须和原始语音数据分开。", file=sys.stderr)
        return 1
    cache = dataset_dir / ".cache"
    try:
        destination.mkdir(parents=True, exist_ok=True)
        with FileLock(destination / "split.lock", timeout=0):
            service = create_voice_service()
            settings = APP_CONFIG.alignment
            model = ParaformerRecognizer(
                cache / "alignment-models" / "paraformer-zh-2023-09-14",
                cache / "dialogue-timestamps",
                settings,
            )
            records, report = split_traveler_dialogues(
                service.dataset,
                model,
                partial(write_wav, destination),
                settings,
                notify=lambda message: print(message, flush=True),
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
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            )
    except (OSError, Timeout, ValueError) as error:
        print(f"切分失败：{error}", file=sys.stderr)
        return 1
    print(
        f"已导出 {report['exportedSegments']}/{report['turns']} 轮台词。结果目录：{destination}"
    )
    return 0
