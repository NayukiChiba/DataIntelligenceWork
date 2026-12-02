"""组装说话人样本构造用例与本地音频处理器。"""

import subprocess
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from configs import paths, quality_config, sample_preparation_config
from configs.configs import VoiceDataPaths
from src.application.processing.sample_preparation import SampleBuild, build_samples
from src.infrastructure.acquisition.raw_voices import RAW_VOICES_LOCK_NAME
from src.infrastructure.preprocessing.quality_files import read_voice_manifest
from src.infrastructure.processing.sample_files import (
    normalize_audio,
    publish_samples,
    read_review_file,
)


def prepare_voice_samples(
    dataset_dir: Path | None = None,
    notify: Callable[[str], None] | None = None,
) -> SampleBuild:
    """从原始标注和对齐切片生成正式说话人样本。

    Args:
        dataset_dir: 包含各阶段目录的数据集根目录，默认读取配置。
        notify: 接收处理进度的可选回调。
    Returns:
        样本清单、排除记录和汇总。
    """
    from imageio_ffmpeg import get_ffmpeg_exe

    layout = VoiceDataPaths((dataset_dir or paths.voice_dataset_dir).resolve())
    notify = notify or (lambda _message: None)
    settings = sample_preparation_config
    quality = quality_config
    executable = get_ffmpeg_exe()
    version = subprocess.run(
        [executable, "-version"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=quality.decode_timeout_seconds,
        check=True,
    ).stdout.splitlines()
    if not version:
        raise ValueError("无法读取 FFmpeg 版本")

    output = layout.processed_dir
    for path in (output, layout.interim_dir / "sample_preparation"):
        if path.resolve() != path:
            raise ValueError(f"样本处理目录经过重定向：{path}")
    layout.raw_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    # 锁住两个上游清单，确保样本与摘要引用的是同一次读取的数据版本。
    with (
        FileLock(output / ".build.lock", timeout=0),
        FileLock(layout.raw_dir / RAW_VOICES_LOCK_NAME, timeout=0),
        FileLock(layout.segments_dir / "split.lock", timeout=0),
        TemporaryDirectory(
            dir=layout.interim_dir, prefix=".sample_build_"
        ) as staging_dir,
    ):
        raw = read_voice_manifest(
            layout.raw_dir / "voices.jsonl", layout.root_dir, "voices"
        )
        segments = read_voice_manifest(
            layout.segments_dir / "turns.jsonl", layout.root_dir, "segments"
        )
        human, human_hash = read_review_file(
            layout.quality_dir / "review_results.csv", "verdict"
        )
        machine, machine_hash = read_review_file(
            layout.quality_dir / "automated_review_results.csv", "decision"
        )
        staging = Path(staging_dir)
        result = build_samples(
            raw,
            segments,
            partial(
                normalize_audio,
                layout,
                staging,
                executable,
                settings.sample_rate_hz,
                quality.decode_workers,
                quality.decode_timeout_seconds,
                notify,
            ),
            human,
            machine,
            settings,
        )
        if not result.rows:
            raise ValueError("没有满足条件的样本，请检查标注与筛选阈值")
        result.summary.update(
            {
                "schema_version": 1,
                "decoder": version[0],
                "input_sha256": {
                    raw.path.as_posix(): raw.sha256,
                    segments.path.as_posix(): segments.sha256,
                },
                "review_sha256": {
                    "review_results.csv": human_hash,
                    "automated_review_results.csv": machine_hash,
                },
                "settings": asdict(settings),
            }
        )
        publish_samples(layout, staging, result)
    return result
