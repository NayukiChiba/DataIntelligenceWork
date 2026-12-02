"""发布说话人模型的曲线、测试明细和课程报告。"""

import io
import json
import os
from pathlib import Path, PurePath

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.domain.common import Fields
from src.domain.training.speaker_evaluation import top_confusions
from src.infrastructure.common.atomic_file import write_file
from src.infrastructure.training.speaker_artifacts import SpeakerRun, write_json


def write_training_results(
    run: SpeakerRun,
    best: Fields,
    history: list[Fields],
    metrics: Fields,
    confusion: list[list[int]],
    predictions: list[Fields],
    device_name: str,
    counts: dict[str, int],
) -> Path:
    """保存完整的评估证据和可直接用于课程汇报的图表。"""
    labels = best["labels"]
    errors = top_confusions(confusion, labels)
    figures = {
        "loss.png": plot_history(history, "loss", "Cross-entropy loss", best["epoch"]),
        "accuracy.png": plot_history(history, "accuracy", "Accuracy", best["epoch"]),
        "macro_f1.png": plot_history(history, "macro_f1", "Macro-F1", best["epoch"]),
        "learning_rate.png": plot_history(
            history, "learning_rate", "Learning rate", best["epoch"]
        ),
        "test_confusions.png": plot_confusions(errors),
    }
    for filename, figure in figures.items():
        stream = io.BytesIO()
        FigureCanvasAgg(figure).print_figure(stream, format="png", dpi=180)
        write_file(run.figures / filename, stream.getvalue())
    write_json(
        run.reports / "test_metrics.json",
        {
            **metrics,
            "best_epoch": best["epoch"],
            "best_validation_macro_f1": best["validation_macro_f1"],
            "manifest_sha256": best["manifest_sha256"],
            "device_name": device_name,
            "splits": counts,
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
        },
    )
    write_json(
        run.reports / "confusion_matrix.json", {"labels": labels, "counts": confusion}
    )
    write_file(
        run.reports / "test_predictions.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
    )
    report = run.reports / "training_report.md"
    best_record = history[best["epoch"] - 1]["validation"]
    guide = [
        "# 说话人模型训练报告",
        "",
        f"运行标识 `{run.run_id}`。设备为 {device_name}，PyTorch 版本为 `{torch.__version__}`。",
        f"正式样本清单 SHA-256 为 `{best['manifest_sha256']}`。",
        "",
        "## 数据与模型",
        "",
        f"- 训练 {counts['train']:,} 条，验证 {counts['validation']:,} 条，测试 {counts['test']:,} 条，"
        f"共 {len(labels)} 个角色。",
        "- 输入是 Log-Mel。三层卷积提取时频特征，有效帧的均值和标准差经全连接层映射为角色 logits。",
        "- 使用 AdamW、余弦学习率调度和按训练集类别频数平方根倒数加权的交叉熵。"
        "曲线中的损失统一使用未加权交叉熵。"
        "训练统计基于当前裁剪，验证和测试统计基于整条音频的窗口聚合。",
        "",
        "## 实测结果",
        "",
        f"执行 {len(history)} 轮训练，累计 {sum(row['seconds'] for row in history) / 60:.2f} 分钟。"
        f"第 {best['epoch']} 轮的验证 Macro-F1 最高，使用其权重进行固定测试集评估。",
        "",
        "| 集合 | Loss | Accuracy | Macro-F1 |",
        "| --- | ---: | ---: | ---: |",
        f"| 验证 | {best_record['loss']:.4f} | {best_record['accuracy']:.2%} | {best_record['macro_f1']:.4f} |",
        f"| 测试 | {metrics['loss']:.4f} | {metrics['accuracy']:.2%} | {metrics['macro_f1']:.4f} |",
        "",
        f"测试集达到 {best['settings']['confidence_threshold']:.0%} 调用阈值的样本占 "
        f"{metrics['accepted_fraction']:.2%}。该阈值用于标记待确认片段。",
        "",
        "## 曲线与误分",
        "",
    ]
    for filename, caption in (
        ("loss.png", "训练与验证 Loss"),
        ("accuracy.png", "训练与验证 Accuracy"),
        ("macro_f1.png", "训练与验证 Macro-F1"),
        ("learning_rate.png", "学习率"),
        ("test_confusions.png", "测试集常见误分"),
    ):
        figure_path = PurePath(
            os.path.relpath(run.figures / filename, run.reports)
        ).as_posix()
        guide.extend([f"![{caption}]({figure_path})", ""])
    if errors:
        guide.extend(
            ["| 实际角色 | 预测角色 | 次数 | 样本示例 |", "| --- | --- | ---: | --- |"]
        )
        for actual, predicted, count in errors[:5]:
            example = next(
                item
                for item in predictions
                if item["expected"] == actual and item["predicted"] == predicted
            )
            guide.append(
                f"| {actual} | {predicted} | {count} | `{example['sample_id']}` |"
            )
        guide.append("")
    guide.extend(
        [
            "逐轮统计见 [history.jsonl](history.jsonl)，角色级精确率、召回率和 F1 见 "
            "[test_metrics.json](test_metrics.json)，完整混淆计数见 [confusion_matrix.json](confusion_matrix.json)。",
            "",
            "## 运行配置",
            "",
            "```json",
            json.dumps(best["settings"], ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    write_file(report, "\n".join(guide))
    return report


def plot_history(
    history: list[Fields], key: str, title: str, best_epoch: int
) -> Figure:
    """绘制某项逐轮统计并标记最佳验证轮次。"""
    figure = Figure(figsize=(8, 4.2), layout="constrained")
    axis = figure.subplots()
    epochs = [row["epoch"] for row in history]
    if key == "learning_rate":
        axis.plot(
            epochs,
            [row[key] for row in history],
            color="#285879",
            marker="o",
            label="AdamW",
        )
    else:
        axis.plot(
            epochs,
            [row["train"][key] for row in history],
            color="#285879",
            marker="o",
            label="Train",
        )
        axis.plot(
            epochs,
            [row["validation"][key] for row in history],
            color="#A85E36",
            marker="o",
            label="Validation",
        )
    axis.axvline(
        best_epoch, color="#247A70", linestyle="--", label=f"Best epoch {best_epoch}"
    )
    axis.set(title=title, ylabel=title, xlabel="Epoch")
    if key in ("accuracy", "macro_f1"):
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    return figure


def plot_confusions(errors: list[tuple[str, str, int]]) -> Figure:
    """绘制测试集最高频的错分角色对。"""
    figure = Figure(figsize=(9, 5.1), layout="constrained")
    axis = figure.subplots()
    axis.set(title="Most frequent test errors", xlabel="Samples")
    if errors:
        names = [f"{actual} → {predicted}" for actual, predicted, _ in errors]
        bars = axis.barh(names, [count for _, _, count in errors], color="#285879")
        axis.bar_label(bars, padding=4)
        axis.margins(x=0.15)
        axis.invert_yaxis()
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="x", alpha=0.25)
    else:
        axis.text(
            0.5,
            0.5,
            "No test errors",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_yticks([])
    return figure
