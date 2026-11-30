"""定义数据采集和对话切分的命令参数。"""

import argparse
from pathlib import Path


def add_collect_arguments(parser: argparse.ArgumentParser) -> None:
    """添加采集的输出目录和来源选择参数。"""
    parser.add_argument(
        "--output-dir", type=Path, help="采集输出目录，默认为数据集的 raw/"
    )
    parser.add_argument(
        "--offline-pages", action="store_true", help="使用已保存的观测枢词条和名称快照"
    )
    parser.add_argument(
        "--metadata-only", action="store_true", help="只生成标注和覆盖报告"
    )
    parser.add_argument(
        "--saved-pages", type=parse_saved_pages, help="导入按词条 ID 命名的观测枢 JSON"
    )


def add_split_arguments(parser: argparse.ArgumentParser) -> None:
    """添加切分输出目录和试切数量。"""
    parser.add_argument(
        "--output-dir", type=Path, help="切片输出目录，默认为数据集的 interim/segments/"
    )
    parser.add_argument("--limit", type=parse_dialogue_limit, help="仅测试前若干段对话")


def parse_saved_pages(value: str) -> Path:
    """检查词条 JSON 导入目录是否存在。"""
    path = Path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError("必须是现有目录")
    return path


def parse_dialogue_limit(value: str) -> int:
    """检查试切所选的录音数量。"""
    try:
        limit = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("录音数量必须是整数") from error
    if limit <= 0:
        raise argparse.ArgumentTypeError("录音数量必须大于零")
    return limit
