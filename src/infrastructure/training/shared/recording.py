"""统一解码单段录音或带逐句时间轴的对话。"""

from pathlib import Path

import numpy as np

from src.application.training.speaker_prediction import ScoredTurn
from src.domain.training.timeline import parse_timeline
from src.infrastructure.training.shared.audio import (
    PCM_SAMPLE_WIDTH_BYTES,
    decode_inference_audio,
    window_offsets,
)
from src.infrastructure.training.shared.scoring import SpeakerScorer, best_label

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 3 * SAMPLE_RATE_HZ
MIN_SEGMENT_MS = 1_000


def score_recording(
    audio_path: Path, segments_path: Path | None, timeout: int, scorer: SpeakerScorer
) -> list[ScoredTurn]:
    """按整段或逐句聚合模型的三秒窗口 logits。

    Args:
        audio_path: WAV 或 MP3 录音。
        segments_path: 可选的逐句时间轴 JSONL 文件。
        timeout: 解码超时秒数。
        scorer: 已选定的说话人模型。
    Returns:
        按时间轴顺序排列的片段、可接受的角色及其置信度。
    """
    pcm = decode_inference_audio(
        audio_path,
        SAMPLE_RATE_HZ,
        timeout,
        use_timeline_decoder=segments_path is not None,
    )
    duration_ms = len(pcm) // PCM_SAMPLE_WIDTH_BYTES * 1000 // SAMPLE_RATE_HZ
    timeline = segments_path.read_text(encoding="utf-8-sig") if segments_path else None
    predictions: list[ScoredTurn] = []
    for segment in parse_timeline(timeline, duration_ms):
        start, end = segment["startMs"], segment["endMs"]
        if end - start < MIN_SEGMENT_MS:
            predictions.append((segment, None, None))
            continue
        start_sample, end_sample = (
            start * SAMPLE_RATE_HZ // 1000,
            end * SAMPLE_RATE_HZ // 1000,
        )
        frames = end_sample - start_sample
        # 长句保留覆盖尾部的窗口，全部窗口等权聚合。
        logits = [
            scorer.logits(
                pcm[
                    (start_sample + offset) * PCM_SAMPLE_WIDTH_BYTES : min(
                        start_sample + offset + WINDOW_SAMPLES, end_sample
                    )
                    * PCM_SAMPLE_WIDTH_BYTES
                ]
            )
            for offset in window_offsets(frames, WINDOW_SAMPLES)
        ]
        speaker, confidence = best_label(np.mean(logits, axis=0), scorer.labels)
        accepted = speaker if confidence >= scorer.threshold_for(speaker) else None
        predictions.append((segment, accepted, confidence))
    return predictions
