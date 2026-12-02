"""分发启动命令并处理命令行输入输出。"""

import argparse
import csv
import json
import subprocess
import sys
import wave
from collections.abc import Sequence
from pathlib import Path

from filelock import Timeout

from src.launchers.arguments import build_parser

SYNC_DEPENDENCIES_HINT = "请先运行 uv sync --locked 安装项目依赖。"


def main(argv: Sequence[str] | None = None) -> int:
    """解析参数并启动对应模式。"""
    args = build_parser().parse_args(argv)
    if args.command == "collect":
        return run_collection(args)
    if args.command == "analyze-quality":
        return run_quality()
    if args.command == "prepare-samples":
        return run_sample_preparation()
    if args.command == "analyze-data":
        return run_data_analysis()
    if args.command in {"train-cam-speaker", "train-live-speaker"}:
        return run_cam_speaker_training()
    if args.command in {"train-custom-speaker", "train-speaker"}:
        return run_custom_speaker_training(args.validation_only, args.initialize_from)
    if args.command == "combine-custom-speaker":
        return run_custom_speaker_combination(args.reference_run, args.independent_run)
    if args.command == "evaluate-custom-speaker":
        return run_custom_speaker_evaluation(args.run_id)
    if args.command == "predict-speaker":
        return run_speaker_prediction(args.audio, args.segments, args.checkpoint)
    if args.command == "split-dialogues":
        return run_dialogue_split(args.output_dir, args.limit)
    if args.command == "tui":
        from src.launchers.tui import run_tui

        run_tui()
        return 0

    host, port = getattr(args, "host", None), getattr(args, "port", None)
    if (
        args.command is None
        and host is None
        and port is None
        and sys.platform == "win32"
    ):
        from src.launchers.desktop import run_desktop

        return run_desktop()

    from src.launchers.web import run_web

    run_web(host=host, port=port)
    return 0


def run_collection(args: argparse.Namespace) -> int:
    """执行采集并输出进度，有缺项时返回非零状态。"""
    from configs import paths
    from src.api import CollectionBusy, VoiceSourceError, create_voice_service

    layout = paths.voice_data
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


def run_dialogue_split(output_dir: Path | None, limit: int | None) -> int:
    """执行切分并向终端报告导出结果。"""
    from src.api import export_dialogue_segments

    try:
        result = export_dialogue_segments(
            output_dir=output_dir,
            limit=limit,
            notify=lambda message: print(message, flush=True),
        )
    except ImportError:
        print(SYNC_DEPENDENCIES_HINT, file=sys.stderr)
        return 1
    except (OSError, Timeout, ValueError) as error:
        print(f"切分失败：{error}", file=sys.stderr)
        return 1
    report = result.coverage
    print(
        f"已导出 {report['exportedSegments']}/{report['turns']} 轮台词。"
        f"结果目录：{result.output_dir}"
    )
    return 0


def run_quality() -> int:
    """输出质量检查进度，并返回对应的命令退出码。"""
    from configs import paths
    from src.api import run_voice_quality

    try:
        result = run_voice_quality(notify=lambda message: print(message, flush=True))
    except ModuleNotFoundError as error:
        if error.name != "imageio_ffmpeg":
            raise
        print(SYNC_DEPENDENCIES_HINT, file=sys.stderr)
        return 1
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        csv.Error,
        Timeout,
    ) as error:
        print(f"质量分析失败：{error}", file=sys.stderr)
        return 1
    summary = result.summary
    print(
        f"已分析 {summary['voices']['rows']} 条原始语音和 {summary['segments']['rows']} 轮对话，"
        f"生成 {len(result.issues)} 条检查发现和 {len(result.review_queue)} 条试听任务。"
    )
    print(f"质量报告：{paths.voice_data.quality_dir / 'summary.json'}")
    return 0


def run_sample_preparation() -> int:
    """执行样本构造并输出各集合的实际数量。"""
    from configs import paths
    from src.api import prepare_voice_samples

    try:
        result = prepare_voice_samples(
            notify=lambda message: print(message, flush=True)
        )
    except ModuleNotFoundError as error:
        if error.name != "imageio_ffmpeg":
            raise
        print(SYNC_DEPENDENCIES_HINT, file=sys.stderr)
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
    print(f"样本清单：{paths.voice_data.processed_dir / 'samples.jsonl'}")
    return 0


def run_data_analysis() -> int:
    """运行正式样本分析并显示输出位置。"""
    from src.api import analyze_prepared_samples

    try:
        result = analyze_prepared_samples()
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print(SYNC_DEPENDENCIES_HINT, file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, Timeout) as error:
        print(f"数据分析失败：{error}", file=sys.stderr)
        return 1
    summary = result.summary
    print(
        f"已分析 {summary['samples']:,} 条样本，覆盖 {summary['speakers']} 个说话人。"
    )
    print(f"{len(result.figure_paths)} 张图表已写入 {result.figure_paths[0].parent}")
    print(f"统计：{result.summary_path}")
    return 0


def run_speaker_prediction(
    audio: Path, segments: Path | None, checkpoint: Path | None
) -> int:
    """调用模型并在标准输出发布 JSON。"""
    from src.api import predict_speakers

    try:
        predictions = predict_speakers(audio, segments=segments, checkpoint=checkpoint)
    except ModuleNotFoundError as error:
        if error.name not in {"torch", "torchaudio", "imageio_ffmpeg"}:
            raise
        print(SYNC_DEPENDENCIES_HINT, file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"说话人调用失败：{error}", file=sys.stderr)
        return 1
    print(json.dumps(predictions, ensure_ascii=False, indent=2))
    return 0


def run_cam_speaker_training() -> int:
    """训练用于系统音频识别的声纹分类头。"""
    from src.api import train_cam_speaker

    try:
        result = train_cam_speaker(lambda message: print(message, flush=True))
    except (OSError, ValueError, RuntimeError, Timeout, wave.Error) as error:
        print(f"实时说话人训练失败：{error}", file=sys.stderr)
        return 1
    clean = result["test"]["clean"]
    noisy = result["test"]["noisy"]
    print(
        f"实时分类头 {result['run_id']}。固定测试集准确率 {clean['accuracy']:.2%}，模拟混音 {noisy['accuracy']:.2%}。"
    )
    return 0


def run_custom_speaker_training(
    validation_only: bool, initialize_from: str | None
) -> int:
    """运行自研训练并输出验证或测试指标。

    Args:
        validation_only: 只评估验证集时为真。
        initialize_from: 可选的自研权重运行标识。
    Returns:
        训练进程的退出码。
    """
    from src.api.training.custom import train_custom_speaker

    try:
        result = train_custom_speaker(
            lambda message: print(message, flush=True),
            validation_only=validation_only,
            initialize_from=initialize_from,
        )
    except (OSError, ValueError, RuntimeError, wave.Error) as error:
        print(f"自研说话人训练失败：{error}", file=sys.stderr)
        return 1
    if validation_only:
        clean, mixed = result["validation"]["clean"], result["validation"]["mixed"]
        print(
            f"自研模型 {result['run_id']} | 验证干净 {clean['accuracy']:.2%} | 验证混音 {mixed['accuracy']:.2%}"
        )
        return 0
    clean, mixed = result["test"]["clean"], result["test"]["mixed"]
    print(
        f"自研模型 {result['run_id']} | 干净 {clean['correct']}/{clean['samples']} | 混音 {mixed['correct']}/{mixed['samples']}"
    )
    return 0


def run_custom_speaker_combination(reference_run: str, independent_run: str) -> int:
    """在验证集融合两份已完成的自研权重。

    Args:
        reference_run: 参考权重运行标识。
        independent_run: 第二份自研权重运行标识。
    Returns:
        融合命令的退出码。
    """
    from src.api.training.ensemble import combine_custom_speakers

    try:
        result = combine_custom_speakers(
            reference_run, independent_run, lambda message: print(message, flush=True)
        )
    except (OSError, ValueError, RuntimeError, KeyError, wave.Error) as error:
        print(f"自研模型融合失败：{error}", file=sys.stderr)
        return 1
    clean, mixed = result["validation"]["clean"], result["validation"]["mixed"]
    print(
        f"融合候选 {result['run_id']} | 验证干净 {clean['accuracy']:.2%} | 验证混音 {mixed['accuracy']:.2%}"
    )
    return 0


def run_custom_speaker_evaluation(run_id: str) -> int:
    """复测自研模型并输出门槛判断。"""
    from src.api.training.custom import evaluate_custom_speaker

    try:
        result = evaluate_custom_speaker(
            run_id, lambda message: print(message, flush=True)
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.TimeoutExpired,
    ) as error:
        print(f"自研说话人评估失败：{error}", file=sys.stderr)
        return 1
    story = result["custom_story"]
    print(
        f"剧情正确 {story['correct']}/{story['known']} | 误判 {story['wrong']} | 待确认 {story['rejected']}"
    )
    print(
        "悬浮窗模型：" + ("已发布自研模型" if result["promoted"] else "继续使用 CAM++")
    )
    return 0
