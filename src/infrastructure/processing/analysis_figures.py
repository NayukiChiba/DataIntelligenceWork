"""使用无窗口绘图后端生成数据分析图表。"""

from io import BytesIO

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from src.application.processing.data_analysis import SOURCES, SampleAnalysis
from src.domain.common import Fields
from src.domain.processing.speaker_samples import SPLITS

SPLIT_LABELS = ("Train", "Validation", "Test")
SPLIT_COLORS = ("#285879", "#247A70", "#A85E36")
SOURCE_LABELS = {"raw": "Raw single-speaker recordings", "aligned": "Aligned turns"}
SOURCE_COLORS = {"raw": "#285879", "aligned": "#A85E36"}


def render_analysis_figures(analysis: SampleAnalysis) -> dict[str, bytes]:
    """生成可用于报告和幻灯片的四张 PNG。"""
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#203240",
            "axes.axisbelow": True,
            "figure.facecolor": "#FFFFFF",
            "axes.titleweight": "bold",
        }
    ):
        charts = {
            "split_overview.png": split_overview(analysis.summary),
            "speaker_distribution.png": speaker_distribution(analysis.summary),
            "duration_by_source.png": duration_by_source(analysis),
            "source_mix.png": source_mix(analysis.summary),
        }
        result = {}
        for filename, figure in charts.items():
            buffer = BytesIO()
            FigureCanvasAgg(figure).print_figure(buffer, format="png", dpi=200)
            result[filename] = buffer.getvalue()
        return result


def split_overview(summary: Fields) -> Figure:
    """并排展示各集合的样本量和总时长。"""
    figure = Figure(figsize=(9, 3.7), layout="constrained")
    figure.suptitle("Dataset size by split", fontsize=15, fontweight="bold")
    count_axis, hours_axis = figure.subplots(ncols=2)
    splits = summary["splits"]
    volumes = [splits[split]["samples"] for split in SPLITS]
    hours = [splits[split]["duration"]["total_ms"] / 3_600_000 for split in SPLITS]
    for axis, values, label, values_text in (
        (count_axis, volumes, "Samples", [f"{value:,}" for value in volumes]),
        (hours_axis, hours, "Hours of audio", [f"{value:.2f}" for value in hours]),
    ):
        bars = axis.bar(SPLIT_LABELS, values, color=SPLIT_COLORS, width=0.57)
        axis.bar_label(bars, labels=values_text, padding=4)
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#DCE5EC")
        axis.margins(y=0.18)
    count_axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return figure


def speaker_distribution(summary: Fields) -> Figure:
    """按样本量降序展示角色分布，标出最大、最小和中位数。"""
    figure = Figure(figsize=(8, 4.2), layout="constrained")
    axis = figure.subplots()
    ranking = sorted(
        ((name, counts["samples"]) for name, counts in summary["by_speaker"].items()),
        key=lambda item: (-item[1], item[0]),
    )
    axis.plot(
        range(1, len(ranking) + 1),
        [n for _, n in ranking],
        color=SPLIT_COLORS[0],
        linewidth=2,
    )
    median_count = summary["speaker_distribution"]["median"]
    axis.axhline(
        median_count,
        color=SPLIT_COLORS[1],
        linestyle="--",
        label=f"Median {median_count:g}",
    )
    extremes = [(1, ranking[0], (9, 0), "left")]
    if len(ranking) > 1:
        extremes.append((len(ranking), ranking[-1], (-9, 5), "right"))
    for x, (name, count), offset, alignment in extremes:
        axis.scatter([x], [count], color=SOURCE_COLORS["aligned"], zorder=3)
        axis.annotate(
            f"{name} ({count:,})",
            (x, count),
            xytext=offset,
            textcoords="offset points",
            ha=alignment,
        )
    axis.set(
        title="Speaker sample counts",
        xlabel="Speaker rank",
        ylabel="Samples (log scale)",
        yscale="log",
    )
    axis.grid(axis="y", color="#DCE5EC")
    axis.margins(y=0.16)
    axis.legend(frameon=False)
    return figure


def duration_by_source(analysis: SampleAnalysis) -> Figure:
    """用累计占比比较来源间的时长差异。"""
    figure = Figure(figsize=(8, 4.2), layout="constrained")
    axis = figure.subplots()
    for source in SOURCES:
        durations = sorted(analysis.durations_by_source[source])
        if not durations:
            continue
        seconds = [value / 1000 for value in durations]
        fractions = [index / len(seconds) for index in range(1, len(seconds) + 1)]
        axis.step(
            [seconds[0], *seconds],
            [0, *fractions],
            where="post",
            linewidth=2,
            label=SOURCE_LABELS[source],
            color=SOURCE_COLORS[source],
        )
    axis.set(
        title="Audio duration by source",
        xlabel="Duration in seconds (log scale)",
        ylabel="Cumulative share of samples",
        xscale="log",
        ylim=(0, 1.02),
    )
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(color="#DCE5EC")
    axis.legend(frameon=False, loc="lower right")
    return figure


def source_mix(summary: Fields) -> Figure:
    """对比各集合内原始录音与切片的样本占比。"""
    figure = Figure(figsize=(8, 3.8), layout="constrained")
    axis = figure.subplots()
    splits = summary["splits"]
    offsets = [0.0] * len(SPLITS)
    for source in SOURCES:
        shares = [
            splits[split]["sources"][source] / splits[split]["samples"]
            if splits[split]["samples"]
            else 0
            for split in SPLITS
        ]
        axis.barh(
            SPLIT_LABELS,
            shares,
            left=offsets,
            height=0.49,
            color=SOURCE_COLORS[source],
            label=SOURCE_LABELS[source],
        )
        for index, share in enumerate(shares):
            if share >= 0.1:
                axis.text(
                    offsets[index] + share / 2,
                    index,
                    f"{share:.1%}",
                    color="white",
                    ha="center",
                    va="center",
                )
        offsets = [left + width for left, width in zip(offsets, shares, strict=True)]
    axis.set(title="Audio source mix by split", xlabel="Share of samples", xlim=(0, 1))
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(axis="x", color="#DCE5EC")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False, ncols=2)
    return figure
