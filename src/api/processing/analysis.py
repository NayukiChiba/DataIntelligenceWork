"""组装正式样本分析并导出图表和统计。"""

from dataclasses import dataclass
from pathlib import Path

from configs import paths
from configs.configs import OutputPaths, VoiceDataPaths
from src.application.processing.data_analysis import analyze_samples
from src.domain.common import Fields
from src.infrastructure.processing.analysis_files import (
    publish_analysis,
    read_processed_samples,
)


@dataclass(frozen=True)
class DataAnalysisResult:
    """正式样本的统计及分析产物位置。

    Attributes:
        summary: 来源、时长和角色分布统计。
        summary_path: 统计 JSON 文件路径。
        figure_paths: 导出的 PNG 路径。
    """

    summary: Fields
    summary_path: Path
    figure_paths: tuple[Path, ...]


def analyze_prepared_samples(
    *,
    dataset_dir: Path | None = None,
    outputs_dir: Path | None = None,
) -> DataAnalysisResult:
    """读取正式样本清单并生成所配置的分析产物。

    Args:
        dataset_dir: 可选语音数据集根目录。
        outputs_dir: 可选本地产物根目录。
    Returns:
        统计和四张图表的写入位置。
    Raises:
        ValueError: 输入数据无效、分组跨集合或输出位于数据集内。
        OSError: 输入无法读取或输出无法写入。
    """
    from src.infrastructure.processing.analysis_figures import render_analysis_figures

    dataset = VoiceDataPaths((dataset_dir or paths.voice_dataset_dir).resolve())
    outputs = OutputPaths((outputs_dir or paths.outputs_dir).resolve())
    if outputs.root_dir.is_relative_to(dataset.root_dir):
        raise ValueError("分析产物目录必须位于数据集目录之外")
    rows, fingerprint, excluded = read_processed_samples(dataset.processed_dir)
    analysis = analyze_samples(rows, fingerprint, excluded)
    figures = render_analysis_figures(analysis)
    summary_path, figure_paths = publish_analysis(outputs, analysis.summary, figures)
    return DataAnalysisResult(analysis.summary, summary_path, figure_paths)
