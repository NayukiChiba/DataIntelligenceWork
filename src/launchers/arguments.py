"""统一定义项目的启动参数和子命令。"""

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """注册 Web、TUI 和各数据处理命令的参数。"""
    server_options = argparse.ArgumentParser(
        add_help=False, argument_default=argparse.SUPPRESS
    )
    server_options.add_argument("--host", help="覆盖 API 服务的监听地址")
    server_options.add_argument(
        "--port", type=parse_port, help="覆盖 API 服务的监听端口"
    )
    parser = argparse.ArgumentParser(
        prog="uv run -m main",
        description="启动数据智能项目。省略子命令时启动 HTTP 服务。",
        parents=[server_options],
    )
    commands = parser.add_subparsers(dest="command", title="子命令")
    commands.add_parser("serve", parents=[server_options], help="启动 HTTP 服务")
    commands.add_parser("tui", help="打开终端界面")

    collect = commands.add_parser("collect", help="采集和整理中文角色语音")
    collect.add_argument(
        "--output-dir", type=Path, help="采集输出目录，默认为数据集的 raw/"
    )
    collect.add_argument(
        "--offline-pages", action="store_true", help="使用已保存的观测枢词条和名称快照"
    )
    collect.add_argument(
        "--metadata-only", action="store_true", help="只生成标注和覆盖报告"
    )
    collect.add_argument(
        "--saved-pages", type=parse_saved_pages, help="导入按词条 ID 命名的观测枢 JSON"
    )

    split = commands.add_parser("split-dialogues", help="切分旅行者和派蒙的中文对话")
    split.add_argument(
        "--output-dir", type=Path, help="切片输出目录，默认为数据集的 interim/segments/"
    )
    split.add_argument("--limit", type=parse_dialogue_limit, help="仅测试前若干段对话")
    commands.add_parser("analyze-quality", help="检查语音清单和音频，生成质量报告")
    commands.add_parser("prepare-samples", help="筛选、标准化并划分说话人样本")
    return parser


def parse_port(value: str) -> int:
    """解析服务端口。"""
    try:
        port = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("端口必须是整数") from error
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("端口必须介于 1 和 65535 之间")
    return port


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
