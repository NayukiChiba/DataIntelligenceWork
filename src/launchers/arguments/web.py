"""定义默认 Web 启动和 serve 子命令共用的参数。"""

import argparse


def build_web_options() -> argparse.ArgumentParser:
    """创建可由默认入口和 serve 复用的监听参数组合。"""
    parser = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--host", help="覆盖 API 服务的监听地址")
    parser.add_argument("--port", type=parse_port, help="覆盖 API 服务的监听端口")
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
