"""读取音频容器信息及对话时间轴所用的 PCM。"""

from hashlib import file_digest
from pathlib import Path

from mutagen import File, MutagenError
from mutagen.oggopus import OggOpus

from src.domain.acquisition.voice_models import AudioAsset

AUDIO_EXTENSIONS = {".mp3", ".ogg", ".wav", ".opus", ".m4a", ".flac"}


def decode_dialogue_pcm(path: Path, sample_rate_hz: int) -> bytes:
    """解码生成时间轴与按时间轴取样共用的单声道 PCM。

    Args:
        path: 要解码的本地音频文件。
        sample_rate_hz: 目标采样率，单位为赫兹。
    Returns:
        小端 16 位单声道 PCM 数据。
    Raises:
        FileNotFoundError: 音频文件不存在。
        ValueError: 音频无法解码或没有采样点。
    """
    import miniaudio
    import numpy as np

    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        audio = miniaudio.decode_file(
            str(path),
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=sample_rate_hz,
        )
    except miniaudio.DecodeError as error:
        raise ValueError(f"无法解码音频：{path.name}") from error
    if not audio.samples:
        raise ValueError(f"音频没有采样点：{path.name}")
    return np.asarray(audio.samples, dtype="<i2").tobytes()


def read_audio_asset(path: Path, output_dir: Path) -> AudioAsset:
    """计算音频指纹并读取时长、采样率和声道数。"""
    with path.open("rb") as audio:
        fingerprint = file_digest(audio, "sha256").hexdigest()
    duration_ms = sample_rate = channels = None
    error = None
    try:
        track = File(path)
        if track is None:
            raise ValueError("无法识别音频元数据")
        duration_ms = round(track.info.length * 1000)
        sample_rate = (
            48_000
            if isinstance(track, OggOpus)
            else getattr(track.info, "sample_rate", None)
        )
        channels = getattr(track.info, "channels", None)
        if not sample_rate or not channels or duration_ms <= 0:
            raise ValueError("音频时长、采样率或声道数缺失")
    except (MutagenError, ValueError, OverflowError) as exc:
        error = str(exc)
    return AudioAsset(
        path.relative_to(output_dir).as_posix(),
        fingerprint,
        path.stat().st_size,
        path.suffix.lstrip("."),
        duration_ms,
        sample_rate,
        channels,
        error,
    )


def identify_audio(data: bytes) -> str | None:
    """识别音频文件头并返回实际的扩展名。"""
    if len(data) < 16:
        return None
    if data.startswith(b"OggS"):
        return ".ogg"
    if data.startswith(b"ID3") or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return ".mp3"
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return ".wav"
    if data.startswith(b"fLaC"):
        return ".flac"
    if data[4:8] == b"ftyp":
        return ".m4a"
    return None
