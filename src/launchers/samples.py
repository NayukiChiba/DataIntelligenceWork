"""通过统一命令入口构造说话人识别样本。"""

import csv
import subprocess
import sys

from filelock import Timeout

from configs.configs import PATHS
from src.api import prepare_voice_samples


def run_sample_preparation() -> int:
    """执行样本构造并打印各集合的实际数量。"""
    try:
        result = prepare_voice_samples(
            notify=lambda message: print(message, flush=True)
        )
    except ModuleNotFoundError as error:
        if error.name != "imageio_ffmpeg":
            raise
        print(
            "请使用 uv run --extra quality -m main prepare-samples。", file=sys.stderr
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
        print(f"样本构造失败：{error}", file=sys.stderr)
        return 1
    splits = result.summary["splits"]
    print(
        f"已构造 {result.summary['samples']} 条样本，覆盖 {result.summary['speakers']} 个说话人。"
        f"训练 {splits['train']['samples']}、验证 {splits['validation']['samples']}、"
        f"测试 {splits['test']['samples']}。"
    )
    print(f"样本清单：{PATHS.voice_data.processed_dir / 'samples.jsonl'}")
    return 0
