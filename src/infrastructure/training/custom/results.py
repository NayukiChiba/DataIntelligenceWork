"""从自研模型的逐轮指标生成与云端同源的曲线。"""

import io
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.domain.common import Fields
from src.infrastructure.common.atomic_file import write_file


def write_custom_figures(
    directory: Path, history: list[Fields], best_epoch: int
) -> None:
    """将同一份本地逐轮记录绘制为独立的 PNG 图。"""
    epochs = [row["step"] for row in history]
    curves = [
        ("loss", "Cross-entropy loss"),
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("coverage", "Acceptance coverage at 0.5"),
        ("learning_rate", "Learning rate"),
        ("epoch_seconds", "Epoch duration (s)"),
    ]
    if "train/contrastive_loss" in history[0]["metrics"]:
        curves.append(("contrastive_loss", "Supervised contrastive loss"))
    if "train/same_actor_loss" in history[0]["metrics"]:
        curves.append(("same_actor_loss", "Same-actor classification loss"))
    if "validation_clean/same_actor_accuracy" in history[0]["metrics"]:
        curves.append(("same_actor_accuracy", "Same-actor validation accuracy"))
    for key, title in curves:
        figure = Figure(figsize=(8, 4.4), layout="constrained")
        axis = figure.subplots()
        if key in ("learning_rate", "epoch_seconds"):
            columns = ((key, title),)
        elif key in ("contrastive_loss", "same_actor_loss"):
            columns = ((f"train/{key}", "Train"),)
        elif key == "same_actor_accuracy":
            columns = (
                (f"validation_clean/{key}", "Validation clean"),
                (f"validation_mixed/{key}", "Validation mixed"),
            )
        else:
            columns = tuple(
                (f"{split}/{key}", name)
                for split, name in (
                    ("train", "Train"),
                    ("validation_clean", "Validation clean"),
                    ("validation_mixed", "Validation mixed"),
                )
            )
        for column, name in columns:
            axis.plot(epochs, [row["metrics"][column] for row in history], label=name)
        axis.axvline(
            best_epoch,
            linestyle="--",
            color="#555555",
            label=f"Best epoch {best_epoch}",
        )
        axis.set(title=title, xlabel="Epoch", ylabel=title)
        if key in ("accuracy", "macro_f1", "coverage", "same_actor_accuracy"):
            axis.set_ylim(0, 1)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.legend(frameon=False)
        axis.grid(alpha=0.25)
        payload = io.BytesIO()
        figure.savefig(payload, format="png", dpi=170)
        write_file(directory / f"{key}.png", payload.getvalue())


def write_ensemble_figure(path: Path, rows: list[Fields], samples: int) -> None:
    """绘制两份自研权重各自及不同比例下的验证准确率。

    Args:
        path: PNG 图表位置。
        rows: 按参考权重排列的验证正确计数。
        samples: 每种验证条件的样本数。
    """
    figure = Figure(figsize=(8, 4.4), layout="constrained")
    axis = figure.subplots()
    weights = [row["reference_weight"] for row in rows]
    for key, title in (
        ("clean_correct", "Validation clean"),
        ("mixed_correct", "Validation mixed"),
    ):
        axis.plot(
            weights, [row[key] / samples for row in rows], marker="o", label=title
        )
    axis.set(
        xlabel="Reference model weight", ylabel="Accuracy", title="Ensemble validation"
    )
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xticks(weights)
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    payload = io.BytesIO()
    figure.savefig(payload, format="png", dpi=170)
    write_file(path, payload.getvalue())
