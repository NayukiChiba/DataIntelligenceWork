"""定义 CAM++ 和自研模型使用的同一三秒评估音频配方。"""

import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

BENCHMARK_SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = BENCHMARK_SAMPLE_RATE_HZ * 3
MIX_SNR_DB = 3


def read_benchmark_window(
    processed_dir: Path, relative_path: str
) -> NDArray[np.float32]:
    """读取首个三秒窗口，短样本使用实际长度。"""
    path = (processed_dir / relative_path).resolve()
    if not path.is_relative_to(processed_dir / "audio"):
        raise ValueError("说话人音频路径越过正式样本目录")
    with wave.open(str(path), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, BENCHMARK_SAMPLE_RATE_HZ):
            raise ValueError(f"实时样本的 WAV 格式无效：{path.name}")
        return (
            np.frombuffer(audio.readframes(WINDOW_SAMPLES), dtype="<i2").astype(
                np.float32
            )
            / 32768
        )


def make_benchmark_background() -> NDArray[np.float32]:
    """用固定种子合成有音高、节奏和噪声的背景声。"""
    rng = np.random.default_rng(20261202)
    time = np.arange(WINDOW_SAMPLES, dtype=np.float32) / BENCHMARK_SAMPLE_RATE_HZ
    tones = sum(
        np.sin(2 * np.pi * frequency * time)
        for frequency in (131, 196, 262, 330, 392, 523)
    )
    background = tones * (0.55 + 0.45 * np.sin(2 * np.pi * 1.5 * time))
    background = background + rng.standard_normal(WINDOW_SAMPLES) * 0.12
    return (background / np.sqrt(np.mean(background * background))).astype(np.float32)


def mix_benchmark_background(
    audio: NDArray, background: NDArray, index: int
) -> NDArray[np.float32]:
    """在固定信噪比下混入背景，并同步缩放以避免削波。"""
    noise = np.roll(background, index * 199)[: len(audio)]
    mixed = audio + noise * np.sqrt(np.mean(audio * audio)) * (10 ** (-MIX_SNR_DB / 20))
    return (mixed * min(1.0, 0.98 / np.max(np.abs(mixed)))).astype(np.float32)
