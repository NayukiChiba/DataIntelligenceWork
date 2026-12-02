"""注册统一入口的命令并组合各模块定义的参数。"""

import argparse

from src.launchers.arguments.data import add_collect_arguments, add_split_arguments
from src.launchers.arguments.speaker import (
    add_prediction_arguments,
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
    commands.add_parser(
        "train-cam-speaker",
        aliases=["train-live-speaker"],
        help="拟合 CAM++ 基线分类头",
    )
    custom = commands.add_parser(
        "train-custom-speaker",
        aliases=["train-speaker"],
        help="训练自研说话人模型",
    )
    custom.add_argument(
        "--validation-only", action="store_true", help="选型实验暂不运行固定测试"
    )
    custom.add_argument(
        "--initialize-from",
        metavar="RUN_ID",
        help="从已完成的同源自研权重初始化，重新训练优化器",
    )
    combine_custom = commands.add_parser(
        "combine-custom-speaker", help="在验证集融合两份自研时频权重"
    )
    combine_custom.add_argument("reference_run", help="参考自研运行标识")
    combine_custom.add_argument("independent_run", help="第二份自研运行标识")
    evaluate_custom = commands.add_parser(
        "evaluate-custom-speaker", help="评估自研模型并按门槛发布"
    )
    evaluate_custom.add_argument("run_id", help="已完成训练的自研模型运行标识")
    predict = commands.add_parser(
        "predict-speaker", help="识别单段录音或已有时间轴的说话人"
    )
    add_prediction_arguments(predict)
    return parser
