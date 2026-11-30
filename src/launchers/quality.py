"""从命令行执行语音数据质量分析。"""

import csv
import subprocess
import sys

from filelock import Timeout

from configs.configs import PATHS
from src.api import run_voice_quality


def run_quality() -> int:
    """输出检查进度，并用退出码区分分析完成和执行失败。"""
    try:
        result = run_voice_quality(notify=lambda message: print(message, flush=True))
    except ModuleNotFoundError as error:
        if error.name != "imageio_ffmpeg":
            raise
        print(
            "请使用 uv run --extra quality -m main analyze-quality。", file=sys.stderr
        )
        return 1
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        csv.Error,
        Timeout,
    ) as error:
        print(f"质量分析失败：{error}", file=sys.stderr)
        return 1
    summary = result.summary
    print(
        f"已分析 {summary['voices']['rows']} 条原始语音和 {summary['segments']['rows']} 轮对话，"
        f"生成 {len(result.issues)} 条检查发现和 {len(result.review_queue)} 条试听任务。"
    )
    print(f"质量报告：{PATHS.voice_dataset_dir / 'quality' / 'summary.json'}")
    return 0
