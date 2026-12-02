"""定义说话人模型的训练与调用参数。"""

from argparse import ArgumentParser
from pathlib import Path


def add_prediction_arguments(parser: ArgumentParser) -> None:
    """添加录音、时间轴及模型权重参数。"""
    parser.add_argument("audio", type=Path, help="要识别的 WAV 或 MP3")
    parser.add_argument(
        "--segments", type=Path, help="逐句 startMs/endMs 的 JSONL 时间轴"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="指定自研 best.pt，默认使用当前实时模型"
    )
