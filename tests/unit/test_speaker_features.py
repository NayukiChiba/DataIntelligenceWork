"""验证频谱张量、有效帧和窗口覆盖。"""

from dataclasses import replace

import pytest

from configs.configs import APP_CONFIG


def test_log_mel_masks_padding_and_matches_classifier_shape() -> None:
    """输入长度影响有效帧，三层卷积保留固定分类维度。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from src.infrastructure.speaker_cnn import SpeakerCnn
    from src.infrastructure.speaker_features import (
        LogMelFrontend,
        pad_window,
        window_offsets,
    )

    settings = replace(APP_CONFIG.speaker_training, n_mels=16, window_seconds=1)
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
