"""使用 PyTorch 加载权重并计算各句的最高角色分数。"""

from itertools import batched
from pathlib import Path

import torch

from configs.configs import SpeakerTrainingConfig
from src.application.training.speaker_prediction import ScoredTurn
from src.domain.training.timeline import parse_timeline
from src.infrastructure.training.runtime import batch_logits, select_device
from src.infrastructure.training.speaker_artifacts import load_checkpoint
from src.infrastructure.training.speaker_cnn import SpeakerCnn
from src.infrastructure.training.speaker_features import (
    LogMelFrontend,
    decode_inference_audio,
    pad_window,
    window_offsets,
)


@torch.inference_mode()
def score_recording(
    audio_path: Path,
    checkpoint_path: Path,
    segments_path: Path | None,
    requested_device: str,
    timeout: int,
) -> list[ScoredTurn]:
    """用检查点的特征参数和角色表计算每句的最高角色分数。

    Args:
        audio_path: 待识别的本地音频。
        checkpoint_path: 本地最佳权重的文件路径。
        segments_path: 可选的逐句时间轴 JSONL 路径。
        requested_device: 运行设备，可为 auto、cpu 或 cuda。
        timeout: 单段音频的解码超时，单位为秒。
    Returns:
        按输入顺序排列的时间段、最高分角色和分数。
    """
    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint.get("kind") != "best":
        raise ValueError("模型调用请选择 best.pt")
    settings = SpeakerTrainingConfig(**checkpoint["settings"])
    labels = checkpoint["labels"]
    pcm = decode_inference_audio(
        audio_path,
        settings.sample_rate_hz,
        timeout,
        use_timeline_decoder=segments_path is not None,
    )
    duration_ms = (len(pcm) // 2) * 1000 // settings.sample_rate_hz
    timeline = segments_path.read_text(encoding="utf-8-sig") if segments_path else None
    segments = parse_timeline(timeline, duration_ms)
    device = select_device(requested_device)
    model = SpeakerCnn(settings.n_mels, len(labels)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    frontend = LogMelFrontend(settings).to(device)
    size = settings.window_seconds * settings.sample_rate_hz
    predictions: list[ScoredTurn] = []
    for segment in segments:
        start, end = segment["startMs"], segment["endMs"]
        if end - start < 1000:
            predictions.append((segment, None, None))
            continue
        begin = start * settings.sample_rate_hz // 1000
        stop = end * settings.sample_rate_hz // 1000
        audio = pcm[2 * begin : 2 * stop]
        windows = (
            pad_window(audio[2 * offset : 2 * (offset + size)], size)
            for offset in window_offsets(len(audio) // 2, size)
        )
        logits = torch.cat(
            [
                batch_logits(model, frontend, list(batch), device).cpu()
                for batch in batched(windows, settings.batch_size)
            ]
        )
        confidence, index = logits.mean(0).softmax(0).max(0)
        predictions.append((segment, labels[index.item()], confidence.item()))
    return predictions
