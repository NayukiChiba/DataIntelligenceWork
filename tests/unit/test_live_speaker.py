"""验证系统音频推理的静音和置信度处理。"""

from struct import pack

from configs._loader import load_yaml
from src.application.training.live_speaker import recognize_live_pcm


def test_silent_audio_does_not_load_speaker_model() -> None:
    """静音窗口直接返回，无需加载权重。"""

    def score(_pcm: bytes) -> tuple[str, float, str]:
        raise AssertionError("静音窗口不应调用角色模型")

    result = recognize_live_pcm(
        bytes(32_000),
        rms_floor=load_yaml("live_speaker.yaml")["rms_floor"],
        threshold=0.5,
        score=score,
    )
    assert result.state == "silence"
    assert result.speaker_en is None
    assert result.confidence is None


def test_quiet_playback_reaches_model_with_default_threshold() -> None:
    """有效值约 0.0055 的音频达到默认静音门槛。"""
    pcm = pack("<hh", 180, -180) * 8_000
    result = recognize_live_pcm(
        pcm,
        rms_floor=load_yaml("live_speaker.yaml")["rms_floor"],
        threshold=0.5,
        score=lambda _: ("Paimon", 0.8, "run"),
    )
    assert (result.state, result.speaker_en) == ("detected", "Paimon")


def test_live_speaker_preserves_confidence_for_uncertain_audio() -> None:
    """低于阈值时只报告模型分数，合格时报告角色。"""
    pcm = pack("<h", 5_000) * 16_000
    low = recognize_live_pcm(
        pcm, rms_floor=0.008, threshold=0.5, score=lambda _: ("Paimon", 0.42, "run")
    )
    high = recognize_live_pcm(
        pcm, rms_floor=0.008, threshold=0.5, score=lambda _: ("Paimon", 0.8, "run")
    )
    assert (low.state, low.speaker_en, low.confidence) == ("unknown", None, 0.42)
    assert (high.state, high.speaker_en, high.confidence) == ("detected", "Paimon", 0.8)


def test_live_model_rejection_is_preserved_above_legacy_threshold() -> None:
    """实时模型主动拒识时，API 不用 CNN 阈值把它改为已识别。"""
    pcm = pack("<h", 5_000) * 16_000
    result = recognize_live_pcm(
        pcm, rms_floor=0.008, threshold=0.5, score=lambda _: (None, 0.8, "campp")
    )
    assert (result.state, result.speaker_en, result.confidence) == (
        "unknown",
        None,
        0.8,
    )
