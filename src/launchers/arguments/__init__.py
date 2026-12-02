"""注册统一入口的命令并组合各模块定义的参数。"""

import argparse

from src.launchers.arguments.data import add_collect_arguments, add_split_arguments
from src.launchers.arguments.speaker import (
    add_prediction_arguments,
    add_training_arguments,
)
from src.launchers.arguments.web import build_web_options

__all__ = ["build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """注册 Web、TUI 和各数据处理命令的参数。"""
    server_options = build_web_options()
    parser = argparse.ArgumentParser(
        prog="uv run -m main",
        description="启动数据智能项目。Windows 上直接运行会打开悬浮窗和本地 API。",
        parents=[server_options],
    )
    commands = parser.add_subparsers(dest="command", title="子命令")
    commands.add_parser("serve", parents=[server_options], help="启动 HTTP 服务")
    commands.add_parser("tui", help="打开终端界面")

    collect = commands.add_parser("collect", help="采集和整理中文角色语音")
    add_collect_arguments(collect)
    split = commands.add_parser("split-dialogues", help="切分旅行者和派蒙的中文对话")
    add_split_arguments(split)
    commands.add_parser("analyze-quality", help="检查语音清单和音频，生成质量报告")
    commands.add_parser("prepare-samples", help="筛选、标准化并划分说话人样本")
    commands.add_parser("analyze-data", help="分析正式样本并导出图表")
    train = commands.add_parser("train-speaker", help="训练、验证和评估说话人 CNN")
    add_training_arguments(train)
    commands.add_parser("train-live-speaker", help="训练实时说话人识别的 CAM++ 分类头")
    predict = commands.add_parser(
        "predict-speaker", help="识别单段录音或已有时间轴的说话人"
    )
    add_prediction_arguments(predict)
    return parser
