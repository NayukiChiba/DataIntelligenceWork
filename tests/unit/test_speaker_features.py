"""验证频谱张量、有效帧和窗口覆盖。"""

import wave
from dataclasses import replace
from pathlib import Path

import pytest

from configs import speaker_training_config


def test_log_mel_masks_padding_and_matches_classifier_shape() -> None:
    """输入长度影响有效帧，三层卷积保留固定分类维度。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from src.infrastructure.training.speaker_cnn import SpeakerCnn
    from src.infrastructure.training.speaker_features import (
        LogMelFrontend,
        pad_window,
        window_offsets,
    )

    settings = replace(speaker_training_config, n_mels=16, window_seconds=1)
    padded, length = pad_window(b"\x01\x00" * 8000, 16000)
    assert length == 8000 and not padded[8000:].any()
    frontend = LogMelFrontend(settings)
    features, frames = frontend(
        torch.stack((padded, torch.ones(16000))), torch.tensor([8000, 16000])
    )
    assert features.shape == (2, 1, 16, 97)
    assert frames.tolist() == [47, 97] and not features[0, ..., 47:].any()
    logits = SpeakerCnn(16, 3)(features, frames)
    assert logits.shape == (2, 3) and torch.isfinite(logits).all()
    assert list(window_offsets(16001, 16000)) == [0, 1]
    assert list(window_offsets(32000, 16000)) == [0, 16000]


def test_timeline_inference_uses_dialogue_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """按时间轴识别时复用生成切片的解码配置。"""
    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from src.infrastructure.common.audio_format import decode_dialogue_pcm
    from src.infrastructure.training.speaker_features import decode_inference_audio

    source = tmp_path / "dialogue.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
        stream.writeframes((b"\x00\x00\x11\x00" * 11025))

    def reject_ffmpeg(*args, **kwargs):
        pytest.fail("时间轴调用应沿用对话切片的解码器")

    monkeypatch.setattr(
        "src.infrastructure.training.speaker_features.subprocess.run", reject_ffmpeg
    )
    expected = decode_dialogue_pcm(source, 16000)
    assert expected
    assert (
        decode_inference_audio(source, 16000, 1, use_timeline_decoder=True) == expected
    )
