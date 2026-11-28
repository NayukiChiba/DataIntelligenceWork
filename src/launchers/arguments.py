"""统一定义项目的启动参数和子命令。"""

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """注册 Web、TUI 和采集子命令及其参数。"""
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
        "--output-dir", type=Path, help="输出目录，默认使用 paths.yaml 中的语音数据目录"
    )
    collect.add_argument(
        "--offline-pages", action="store_true", help="只使用本地观测枢词条缓存"
    )
    collect.add_argument(
        "--metadata-only", action="store_true", help="只生成标注和覆盖报告"
    )
    collect.add_argument(
        "--saved-pages", type=parse_saved_pages, help="导入按词条 ID 命名的观测枢 JSON"
    )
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
