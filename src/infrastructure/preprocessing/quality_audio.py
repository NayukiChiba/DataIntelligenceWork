"""读取音频技术属性，并用 FFmpeg 完整解码到空输出。"""

import subprocess
import wave
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path, PureWindowsPath

from configs.configs import VoiceDataPaths
from src.domain.preprocessing.voice_quality import AudioCheck, AudioRef
from src.infrastructure.common.audio_format import identify_audio, read_audio_asset


def inspect_audio(
    layout: VoiceDataPaths,
    refs: Iterable[AudioRef],
    executable: str,
    workers: int,
    timeout: int,
    notify: Callable[[str], None],
) -> dict[AudioRef, AudioCheck]:
    """在同一轮检查中复用同一个音频文件的解码结果。"""
    pending: dict[Path, list[AudioRef]] = {}
    results = {}
    for ref in sorted(set(refs)):
        try:
            path = resolve_audio(layout, ref)
        except (OSError, ValueError) as error:
            results[ref] = AudioCheck(
                ref[1], problem="invalid_audio_path", detail=str(error)
            )
        else:
            pending.setdefault(path, []).append(ref)

    def check(path: Path) -> AudioCheck:
        return inspect_file(layout.root_dir, path, executable, timeout)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, (path, result) in enumerate(
            zip(pending, executor.map(check, pending), strict=True), 1
        ):
            for ref in pending[path]:
                results[ref] = result
            if index % 1000 == 0 or index == len(pending):
                notify(f"已检查 {index}/{len(pending)} 个音频路径")
    return results


def resolve_audio(layout: VoiceDataPaths, ref: AudioRef) -> Path:
    """把标注内的相对路径限制在对应清单的音频目录内。"""
    kind, value = ref
    relative = Path(value)
    if (
        not relative.parts
        or relative.parts[0] != "audio"
        or ".." in relative.parts
        or "\\" in value
        or PureWindowsPath(value).drive
        or ":" in value
        or "\0" in value
    ):
        raise ValueError("音频路径必须位于清单所在目录的 audio/ 内")
    base = layout.raw_dir if kind == "voices" else layout.segments_dir
    path = (base / relative).resolve()
    if path == base / "audio" or not path.is_relative_to(base / "audio"):
        raise ValueError("音频路径指向音频目录外部")
    return path


def inspect_file(
    dataset_dir: Path, path: Path, executable: str, timeout: int
) -> AudioCheck:
    """读取文件属性并区分访问、解码、空音频等问题。"""
    relative = path.relative_to(dataset_dir).as_posix()
    try:
        asset = read_audio_asset(path, dataset_dir)
        with path.open("rb") as audio:
            detected = identify_audio(audio.read(16))
        asset = replace(asset, format=detected.lstrip(".") if detected else "unknown")
    except FileNotFoundError:
        return AudioCheck(relative, problem="missing_audio_file")
    except OSError as error:
        return AudioCheck(relative, problem="audio_read_error", detail=error.strerror)

    wav_duration_ms = sample_width = None
    if asset.format == "wav":
        try:
            with wave.open(str(path), "rb") as wav_file:
                wav_duration_ms = wav_file.getnframes() * 1000 / wav_file.getframerate()
                sample_width = wav_file.getsampwidth()
        except (EOFError, OSError, wave.Error, ZeroDivisionError):
            pass
    try:
        process = subprocess.run(
            [
                executable,
                "-hide_banner",
                "-loglevel",
                "error",
                "-xerror",
                "-nostdin",
                "-threads",
                "1",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-progress",
                "pipe:1",
                "-nostats",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return AudioCheck(
            relative, asset, problem="decode_timeout", detail=f"{timeout} 秒"
        )

    durations = [
        int(value)
        for line in process.stdout.splitlines()
        for key, _, value in [line.partition("=")]
        if key == "out_time_us" and value.isdecimal()
    ]
    decoded_ms = max(durations, default=0) / 1000
    problem = detail = None
    if process.returncode:
        problem = "decode_error"
        detail = process.stderr.strip().replace(str(path), relative)
    elif not decoded_ms:
        problem = "empty_audio"
    return AudioCheck(
        relative, asset, decoded_ms, wav_duration_ms, sample_width, problem, detail
    )
