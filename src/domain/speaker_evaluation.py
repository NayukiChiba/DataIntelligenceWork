"""计算说话人分类的准确率、Macro-F1 和角色级指标。"""

from dataclasses import dataclass
from pathlib import Path

from src.domain.voice_quality import Fields


@dataclass(frozen=True)
class SpeakerTrainingResult:
    """完成一次训练后发布的最佳轮次、测试结果和本地产物。

    Attributes:
        run_id: 本次训练的运行标识。
        best_epoch: 按验证 Macro-F1 选择的最佳轮次。
        best_validation_macro_f1: 最佳验证 Macro-F1。
        test_metrics: 固定测试集上的实测指标。
        checkpoint_path: 最佳权重文件。
        report_path: Markdown 训练报告。
        figures_dir: 曲线与混淆图目录。
    """

    run_id: str
    best_epoch: int
    best_validation_macro_f1: float
    test_metrics: Fields
    checkpoint_path: Path
    report_path: Path
    figures_dir: Path


def speaker_metrics(
    confusion: list[list[int]], labels: list[str], mean_loss: float
) -> Fields:
    """按真值为行、预测为列的混淆矩阵计算指标。"""
    per_speaker = {}
    for index, label in enumerate(labels):
        support = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        correct = confusion[index][index]
        per_speaker[label] = {
            "support": support,
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / support if support else 0.0,
            "f1": 2 * correct / (support + predicted) if support + predicted else 0.0,
        }
    total = sum(item["support"] for item in per_speaker.values())
    correct = sum(row[index] for index, row in enumerate(confusion))
    return {
        "samples": total,
        "loss": mean_loss,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(item["f1"] for item in per_speaker.values()) / len(labels),
        "by_speaker": per_speaker,
    }


def top_confusions(
    confusion: list[list[int]], labels: list[str], limit: int = 12
) -> list[tuple[str, str, int]]:
    """列出测试中次数最多的角色误判。"""
    mistakes = [
        (labels[actual], labels[predicted], count)
        for actual, row in enumerate(confusion)
        for predicted, count in enumerate(row)
        if actual != predicted and count
    ]
    return sorted(mistakes, key=lambda item: (-item[2], item[0], item[1]))[:limit]
