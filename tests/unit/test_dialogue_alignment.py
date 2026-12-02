"""验证切分边界和未通过对齐的处理。"""

import pytest

from src.domain.preprocessing.dialogue_alignment import (
    TimedCharacter,
    TurnAlignment,
    align_turns,
    normalize_text,
)


def align_example(
    transcripts: list[str], recognized: str
) -> tuple[float, list[TurnAlignment]]:
    """为每个识别字符提供固定的 200 毫秒时长。"""
    timeline = [
        TimedCharacter(char, index * 200, (index + 1) * 200)
        for index, char in enumerate(recognized)
    ]
    return align_turns(
        transcripts,
        timeline,
        duration_ms=len(recognized) * 200,
        clip_threshold=0.7,
        turn_threshold=0.8,
        padding_ms=50,
        min_segment_ms=250,
    )


def test_normalize_text_removes_punctuation_and_normalizes_width() -> None:
    """标点、空格及全角字符不会干扰匹配。"""
    assert normalize_text("Ａ，蒙德！ １２？") == "a蒙德12"


def test_adjacent_turns_use_non_overlapping_windows() -> None:
    """相邻说话人的切分区间共享边界。"""
    score, windows = align_example(
        ["蒙德有很多风车呢。", "这里风很大。"], "蒙德有很多风车呢这里风很大"
    )

    assert score == 1.0
    assert [(window.start_ms, window.end_ms) for window in windows] == [
        (0, 1600),
        (1600, 2600),
    ]
    assert all(window.reason is None for window in windows)


def test_minor_recognition_substitution_keeps_reliable_boundaries() -> None:
    """单个同音字错认仍可通过上下文定位台词。"""
    score, windows = align_example(
        ["派蒙，可以走了。", "当然，跟我来。"], "派梦可以走了当然跟我来"
    )

    assert 0.8 < score < 1.0
    assert windows[0].match_ratio == pytest.approx(5 / 6)
    assert all(window.reason is None for window in windows)


def test_unmatched_clip_does_not_assign_a_boundary() -> None:
    """整段识别文字明显不符时标记待复核。"""
    score, (window,) = align_example(["没有匹配的台词。"], "完全不同")

    assert score < 0.7
    assert window.reason == "clip_mismatch"
    assert window.start_ms is None and window.end_ms is None


def test_single_character_turn_below_duration_limit_is_reviewed() -> None:
    """台词正确但时长不足时，仍保留待复核原因。"""
    score, (window,) = align_example(["嗯。"], "嗯")

    assert score == 1.0
    assert window.reason == "short_segment"
    assert window.start_ms is None and window.end_ms is None
