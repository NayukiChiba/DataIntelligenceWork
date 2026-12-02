"""读取本地音频并生成说话人模型使用的 Log-Mel 特征。"""

import subprocess
import wave
from collections.abc import Iterator
from pathlib import Path
from random import Random

import torch
from torch import nn
from torchaudio.transforms import MelSpectrogram

from configs.configs import SpeakerTrainingConfig
from src.infrastructure.common.audio_format import decode_dialogue_pcm

PCM_SAMPLE_WIDTH_BYTES = 2


class LogMelFrontend(nn.Module):
    """生成 Log-Mel 并标记每个窗口的有效帧。

    Attributes:
        transform: TorchAudio Mel 频谱变换。
        n_fft: 频谱分析的 FFT 大小。
        hop_length: 相邻分析帧间的采样点数。
    """

    def __init__(self, settings: SpeakerTrainingConfig) -> None:
        """按统一训练配置构造特征提取器。

        Args:
            settings: 音频采样率和频谱参数。
        """
        super().__init__()
        self.n_fft = settings.n_fft
        self.hop_length = settings.hop_length
        self.transform = MelSpectrogram(
            sample_rate=settings.sample_rate_hz,
            n_fft=settings.n_fft,
            win_length=settings.win_length,
            hop_length=settings.hop_length,
            n_mels=settings.n_mels,
            power=2.0,
            center=False,
        )

    def forward(
        self, audio: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算 Log-Mel 并在有效帧上归一化。

        Args:
            audio: 批量音频，短片段已补齐到固定窗口长度。
            lengths: 每段音频在补齐前的有效采样点数。
        Returns:
            带单通道维的频谱和每段音频的有效帧数。
        """
        values = self.transform(audio).clamp_min(1e-6).log()
        frames = ((lengths - self.n_fft) // self.hop_length + 1).clamp(
            min=1, max=values.shape[-1]
        )
        # 补零产生的时间帧不参与均值和方差统计。
        mask = (
            torch.arange(values.shape[-1], device=values.device)[None] < frames[:, None]
        )[:, None]
        scale = frames[:, None, None] * values.shape[1]
        mean = (values * mask).sum(dim=(1, 2), keepdim=True) / scale
        centered = (values - mean) * mask
        variance = centered.square().sum(dim=(1, 2), keepdim=True) / scale
        features = centered * variance.clamp_min(1e-5).rsqrt()
        return features.unsqueeze(1), frames


def read_window(
    path: Path, sample_rate: int, size: int, random: Random
) -> tuple[torch.Tensor, int]:
    """按确定的随机顺序从每个训练样本读取一个窗口。"""
    with wave.open(str(path), "rb") as audio:
        length = validate_wave(audio, path, sample_rate)
        if length > size:
            audio.setpos(random.randrange(length - size + 1))
        return pad_window(audio.readframes(size), size)


def iter_windows(
    path: Path, sample_rate: int, size: int
) -> Iterator[tuple[torch.Tensor, int]]:
    """读取标准化 WAV，按完整覆盖的窗口依次返回。"""
    with wave.open(str(path), "rb") as audio:
        length = validate_wave(audio, path, sample_rate)
        for offset in window_offsets(length, size):
            audio.setpos(offset)
            yield pad_window(audio.readframes(size), size)


def window_offsets(length: int, size: int) -> Iterator[int]:
    """在保留完整尾部的前提下选择最少的窗口。"""
    # 最后一个窗口贴住录音末尾，长录音的尾部也能获得模型评分。
    last = max(length - size, 0)
    yield from range(0, last, size)
    yield last


def pad_window(pcm: bytes, size: int) -> tuple[torch.Tensor, int]:
    """把小端 16 位 PCM 转成固定长度的浮点张量。"""
    length, remainder = divmod(len(pcm), PCM_SAMPLE_WIDTH_BYTES)
    if not 0 < length <= size or remainder:
        raise ValueError("PCM 窗口的字节数无效")
    audio = torch.zeros(size, dtype=torch.float32)
    audio[:length] = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768
    return audio, length


def validate_wave(audio: wave.Wave_read, path: Path, sample_rate: int) -> int:
    """读取已经标准化的 WAV 头部。"""
    expected = (1, PCM_SAMPLE_WIDTH_BYTES, sample_rate)
    frames = audio.getnframes()
    if audio.getparams()[:3] != expected or frames <= 0:
        raise ValueError(f"正式样本的 WAV 格式无效：{path.name}")
    return frames


def decode_inference_audio(
    path: Path, sample_rate: int, timeout: int, *, use_timeline_decoder: bool = False
) -> bytes:
    """按调用类型将录音转换为统一采样率的单声道 PCM。

    Args:
        path: 要识别的 WAV 或 MP3 文件。
        sample_rate: 目标采样率，单位为赫兹。
        timeout: 单段模式下 FFmpeg 的超时时间，单位为秒。
        use_timeline_decoder: 是否沿用生成对话时间轴时的解码方式。
    Returns:
        小端 16 位单声道 PCM 数据。
    Raises:
        FileNotFoundError: 录音文件不存在。
        ValueError: 文件类型不支持或音频数据无效。
        subprocess.TimeoutExpired: 单段录音的解码超时。
    """

    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in {".wav", ".mp3"}:
        raise ValueError("模型调用支持 WAV 或 MP3 录音")
    if use_timeline_decoder:
        return decode_dialogue_pcm(path, sample_rate)

    from imageio_ffmpeg import get_ffmpeg_exe

    result = subprocess.run(
        [
            get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode or not result.stdout or len(result.stdout) % 2:
        raise ValueError(f"无法解码音频：{path.name}")
    return result.stdout
