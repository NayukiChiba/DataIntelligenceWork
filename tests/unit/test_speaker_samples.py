"""验证同源分组、稀有角色保护和复核结论。"""

from src.application.quality_review import review_sample_id
from src.application.sample_preparation import has_multiple_credits, review_exclusion
from src.domain.speaker_samples import (
    Candidate,
    NormalizedAudio,
    PreparedSample,
    group_samples,
    split_samples,
)


def test_groups_connect_same_source_dialogue_and_audio() -> None:
    """重复音频连接的多个对话组只能进入同一个集合。"""
    rows = [
        PreparedSample(
            Candidate(("segments", "one"), "a", "Aether", "甲", "first", None, 1),
            NormalizedAudio("a1", "copy", 1000),
        ),
        PreparedSample(
            Candidate(("segments", "two"), "b", "Aether", "甲", "second", None, 1),
            NormalizedAudio("b1", "copy", 1000),
        ),
        PreparedSample(
            Candidate(("segments", "three"), "b", "Paimon", "乙", "second", None, 2),
            NormalizedAudio("b2", "b2", 1000),
        ),
        PreparedSample(
            Candidate(("segments", "four"), "c", "Paimon", "丙", "first", None, 1),
            NormalizedAudio("c1", "c1", 1000),
        ),
    ]
    groups = group_samples(rows)
    assert len(groups) == 1
    assigned, rare = split_samples(groups, 0.1, 0.1, 42)
    assert assigned[0][1:] == ("train", rows)
    assert rare == ["Aether", "Paimon"]


def test_sample_split_is_reproducible_and_covers_common_speaker() -> None:
    """固定种子下划分可复现，独立组充足的角色进入三个集合。"""
    rows = [
        PreparedSample(
            Candidate(
                ("voices", f"audio/{index}"), str(index), "Lumine", "台词", None, None
            ),
            NormalizedAudio(str(index), str(index), 1000),
        )
        for index in range(10)
    ]
    groups = group_samples(rows)
    result = split_samples(groups, 0.1, 0.1, 42)
    assert split_samples(list(reversed(groups)), 0.1, 0.1, 42) == result
    assert {split for _, split, _ in result[0]} == {"train", "validation", "test"}
    assert result[1] == []


def test_review_exclusion_uses_content_and_human_precedence() -> None:
    """复核结论只适用原音频，人工结论优先。"""
    candidate = Candidate(
        ("voices", "audio/Ajaw/test.wav"), "a", "Ajaw", "啊", None, "same"
    )
    audio = NormalizedAudio("same", "converted", 1200)
    sample_id = review_sample_id(
        "voices", "a", None, "Ajaw", "啊", None, None, "same", "same"
    )
    machine = {sample_id: "exclude_multiple_speakers"}
    assert (
        review_exclusion(candidate, audio, {}, machine)
        == "machine_exclude_multiple_speakers"
    )
    assert (
        review_exclusion(candidate, audio, {sample_id: "wrong_speaker"}, machine)
        == "human_wrong_speaker"
    )
    assert review_exclusion(candidate, audio, {sample_id: "pass"}, machine) is None
    assert (
        review_exclusion(
            candidate, NormalizedAudio("changed", "converted", 1200), {}, machine
        )
        is None
    )


def test_inline_known_speaker_credits_detect_multiple_roles() -> None:
    """同一行句号后出现另一位已知说话人时识别为多人。"""
    assert has_multiple_credits("阿乔：嘁！基尼奇：走吧。", {"阿乔", "基尼奇"}, None)
    assert not has_multiple_credits("我想问：你在听吗？", {"基尼奇"}, None)
    assert not has_multiple_credits("旅行者：嗯。空：走吧。", {"旅行者", "空"}, "空")
