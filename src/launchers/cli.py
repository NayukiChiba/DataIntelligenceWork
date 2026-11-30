"""分发启动命令并执行命令行采集。"""

import argparse
import sys
from collections.abc import Sequence

from src.launchers.arguments import build_parser


def main(argv: Sequence[str] | None = None) -> int:
    """解析参数并启动对应模式。"""
    args = build_parser().parse_args(argv)
    if args.command == "collect":
        return run_collection(args)
    if args.command == "analyze-quality":
        from src.launchers.quality import run_quality

        return run_quality()
    if args.command == "prepare-samples":
        from src.launchers.samples import run_sample_preparation

        return run_sample_preparation()
    if args.command == "split-dialogues":
        try:
            from src.launchers.dialogue_split import run_dialogue_split
        except ImportError:
            print(
                "请使用 uv run --extra alignment -m main split-dialogues 启动切分。",
                file=sys.stderr,
            )
            return 1
        return run_dialogue_split(args.output_dir, args.limit)
    if args.command == "tui":
        from src.launchers.tui import run_tui

        run_tui()
        return 0

    from src.launchers.web import run_web

    run_web(host=getattr(args, "host", None), port=getattr(args, "port", None))
    return 0


def run_collection(args: argparse.Namespace) -> int:
    """执行采集并输出进度，有缺项时返回非零状态。"""
    from configs.configs import PATHS
    from src.api import CollectionBusy, VoiceSourceError, create_voice_service

    layout = PATHS.voice_data
    output_dir = (args.output_dir or layout.raw_dir).resolve()
    if output_dir.is_relative_to(layout.root_dir) and not output_dir.is_relative_to(
        layout.raw_dir
    ):
        print("数据集内的采集输出目录必须位于 raw/。", file=sys.stderr)
        return 1
    try:
        result = create_voice_service(output_dir).collect(
            offline_pages=args.offline_pages,
            metadata_only=args.metadata_only,
            saved_dir=args.saved_pages,
            notify=lambda message: print(message, flush=True),
        )
    except (CollectionBusy, VoiceSourceError, OSError, ValueError) as error:
        print(f"采集失败：{error}", file=sys.stderr)
        return 1
    report = result.coverage
    print(
        f"共 {report['annotationRows']} 条标注，音频已保存 "
        f"{report['downloadedFiles']}/{report['uniqueAudioUrls']} 个。"
    )
    print(f"覆盖报告：{output_dir / 'coverage.json'}")
    return 0 if result.complete else 2
