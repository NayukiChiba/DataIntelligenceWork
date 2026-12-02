"""组装本地质量分析用例和文件报告。"""

import subprocess
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path

from filelock import FileLock

from configs import alignment_config, paths, quality_config
from configs.configs import VoiceDataPaths
from src.application.preprocessing.voice_quality import analyze_voice_quality
from src.domain.preprocessing.voice_quality import QualityReport
from src.infrastructure.preprocessing.quality_audio import inspect_audio
from src.infrastructure.preprocessing.quality_files import (
    read_voice_manifest,
    write_quality_report,
)


def run_voice_quality(
    dataset_dir: Path | None = None, notify: Callable[[str], None] | None = None
) -> QualityReport:
    """对项目语音数据集执行质量分析并保存报告。

    Args:
        dataset_dir: 使用标准目录布局的数据集路径，默认读取配置。
        notify: 可选的进度回调。
    Returns:
        质量摘要、问题明细和试听任务。
    Raises:
        OSError: 无法读取数据、启动解码器或保存输出。
        ValueError: 输入目录或人工复核 CSV 无效。
    """
    from imageio_ffmpeg import get_ffmpeg_exe

    layout = VoiceDataPaths(Path(dataset_dir or paths.voice_dataset_dir).resolve())
    output_dir = layout.quality_dir
    if output_dir.resolve() != output_dir:
        raise ValueError("质量报告目录必须直接位于数据集的 interim/quality/ 内")
    settings = quality_config
    alignment = alignment_config
    notify = notify or (lambda _message: None)
    voices = read_voice_manifest(
        layout.raw_dir / "voices.jsonl", layout.root_dir, "voices"
    )
    segments = read_voice_manifest(
        layout.segments_dir / "turns.jsonl", layout.root_dir, "segments"
    )
    executable = get_ffmpeg_exe()
    version = subprocess.run(
        [executable, "-version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=settings.decode_timeout_seconds,
        check=True,
    ).stdout.splitlines()
    if not version:
        raise ValueError("无法读取 FFmpeg 版本")
    output_dir.mkdir(exist_ok=True)
    with FileLock(output_dir / "quality.lock", timeout=0):
        notify(f"已读取原始语音和对话轮次，开始使用 {version[0]} 检查音频")
        report = analyze_voice_quality(
            voices,
            segments,
            partial(
                inspect_audio,
                layout,
                executable=executable,
                workers=settings.decode_workers,
                timeout=settings.decode_timeout_seconds,
                notify=notify,
            ),
            settings,
            alignment,
        )
        report.summary.update(
            {
                "schema_version": 1,
                "decoder": version[0],
                "settings": asdict(settings),
                "alignment_thresholds": {
                    "clip_match_threshold": alignment.clip_match_threshold,
                    "turn_match_threshold": alignment.turn_match_threshold,
                },
            }
        )
        write_quality_report(report, output_dir)
    return report
