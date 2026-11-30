"""定义说话人模型的训练与调用参数。"""

from argparse import ArgumentParser
from pathlib import Path


def add_training_arguments(parser: ArgumentParser) -> None:
    """添加续训检查点参数。"""
    parser.add_argument("--resume", type=Path, help="从运行目录中的 last.pt 续训")


def add_prediction_arguments(parser: ArgumentParser) -> None:
    """添加录音、时间轴及模型权重参数。"""
    parser.add_argument("audio", type=Path, help="要识别的 WAV 或 MP3")
    parser.add_argument(
        "--segments", type=Path, help="逐句 startMs/endMs 的 JSONL 时间轴"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="指定 best.pt，默认取最近完成的模型"
    )
