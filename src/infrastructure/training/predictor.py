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
    PCM_SAMPLE_WIDTH_BYTES,
    LogMelFrontend,
    decode_inference_audio,
    pad_window,
    window_offsets,
)

MIN_SEGMENT_MS = 1_000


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
    # 特征参数和角色顺序以检查点为准，保证与权重训练时的定义一致。
    settings = SpeakerTrainingConfig(**checkpoint["settings"])
    labels = checkpoint["labels"]
    sample_rate = settings.sample_rate_hz
    pcm = decode_inference_audio(
        audio_path,
        sample_rate,
        timeout,
        use_timeline_decoder=segments_path is not None,
    )
    sample_count = len(pcm) // PCM_SAMPLE_WIDTH_BYTES
    duration_ms = sample_count * 1000 // sample_rate
    timeline = segments_path.read_text(encoding="utf-8-sig") if segments_path else None
    segments = parse_timeline(timeline, duration_ms)
    device = select_device(requested_device)
    model = SpeakerCnn(settings.n_mels, len(labels)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    frontend = LogMelFrontend(settings).to(device)
    window_samples = settings.window_seconds * sample_rate
    window_bytes = window_samples * PCM_SAMPLE_WIDTH_BYTES
    predictions: list[ScoredTurn] = []
    for segment in segments:
        start, end = segment["startMs"], segment["endMs"]
        if end - start < MIN_SEGMENT_MS:
            predictions.append((segment, None, None))
            continue
        start_byte = (start * sample_rate // 1000) * PCM_SAMPLE_WIDTH_BYTES
        end_byte = (end * sample_rate // 1000) * PCM_SAMPLE_WIDTH_BYTES
        clip = pcm[start_byte:end_byte]
        clip_samples = len(clip) // PCM_SAMPLE_WIDTH_BYTES
        byte_offsets = (
            offset * PCM_SAMPLE_WIDTH_BYTES
            for offset in window_offsets(clip_samples, window_samples)
        )
        windows = (
            pad_window(clip[offset : offset + window_bytes], window_samples)
            for offset in byte_offsets
        )
        logits = torch.cat(
            [
                batch_logits(model, frontend, list(batch), device).cpu()
                for batch in batched(windows, settings.batch_size)
            ]
        )
        # 与固定测试集一致，先聚合各窗口 logits，再计算整句角色置信度。
        confidence, index = logits.mean(0).softmax(0).max(0)
        predictions.append((segment, labels[index.item()], confidence.item()))
    return predictions
