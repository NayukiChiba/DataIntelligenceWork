"""识别语音文件的实际容器格式。"""

from hashlib import file_digest
from pathlib import Path

from mutagen import File, MutagenError
from mutagen.oggopus import OggOpus

from src.domain.voice_models import AudioAsset

AUDIO_EXTENSIONS = {".mp3", ".ogg", ".wav", ".opus", ".m4a", ".flac"}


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
