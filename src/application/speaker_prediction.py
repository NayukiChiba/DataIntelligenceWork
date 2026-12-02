"""识别单段录音或给定时间轴中的逐句说话人。"""

import json
from itertools import batched
from pathlib import Path

import torch

from configs.configs import SpeakerTrainingConfig
from src.application.speaker_training import batch_logits, select_device
from src.domain.voice_quality import Fields
from src.infrastructure.speaker_artifacts import load_checkpoint
from src.infrastructure.speaker_cnn import SpeakerCnn
from src.infrastructure.speaker_features import (
    LogMelFrontend,
    decode_inference_audio,
    pad_window,
    window_offsets,
)


@torch.inference_mode()
def predict_recording(
    audio_path: Path,
    checkpoint_path: Path,
    segments_path: Path | None,
    confidence_threshold: float,
    requested_device: str,
    timeout: int,
) -> list[Fields]:
    """按模型特征配置识别指定录音，在低置信度时留待确认。"""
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
    segments = read_timeline(segments_path, duration_ms)
    device = select_device(requested_device)
    model = SpeakerCnn(settings.n_mels, len(labels)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    frontend = LogMelFrontend(settings).to(device)
    size = settings.window_seconds * settings.sample_rate_hz
    predictions = []
    for segment in segments:
        start, end = segment["startMs"], segment["endMs"]
        if end - start < 1000:
            predictions.append({**segment, "speakerEn": None, "confidence": None})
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
        score = confidence.item()
        predictions.append(
            {
                **segment,
                "speakerEn": labels[index.item()]
                if score >= confidence_threshold
                else None,
                "confidence": score,
            }
        )
    return predictions


def read_timeline(path: Path | None, duration_ms: int) -> list[Fields]:
    """读取单录音时间轴并保留输入行顺序。"""
    if path is None:
        return [{"startMs": 0, "endMs": duration_ms, "text": None}]
    segments = []
    for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"时间轴第 {index} 行须为 JSON 对象") from error
        if not isinstance(row, dict):
            raise ValueError(f"时间轴第 {index} 行须为 JSON 对象")
        start, end, text = row.get("startMs"), row.get("endMs"), row.get("text")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= duration_ms
            or (text is not None and not isinstance(text, str))
        ):
            raise ValueError(f"时间轴第 {index} 行的范围或台词无效")
        segments.append({"startMs": start, "endMs": end, "text": text})
    if not segments:
        raise ValueError("时间轴为空")
    return segments
