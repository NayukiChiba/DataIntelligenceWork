"""验证说话人分类的汇总与混淆计数。"""

import pytest

from src.domain.training.speaker_evaluation import speaker_metrics, top_confusions


def test_metrics_include_zero_support_classes() -> None:
    """计算所有角色的 Macro-F1，并对零分母返回零。"""
    labels = ["Aether", "Paimon", "Oz"]
    counts = [[2, 1, 0], [0, 1, 0], [0, 0, 0]]
    summary = speaker_metrics(counts, labels, 0.2)
    assert summary["accuracy"] == 0.75
    assert summary["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 3)
    assert summary["by_speaker"]["Oz"] == {
        "support": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert top_confusions(counts, labels) == [("Aether", "Paimon", 1)]
