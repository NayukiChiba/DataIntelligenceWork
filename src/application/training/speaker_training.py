"""验证正式样本清单并启动说话人模型训练。"""

from collections.abc import Callable
from pathlib import Path

from src.application.processing.data_analysis import analyze_samples
from src.domain.common import Fields
from src.domain.training.speaker_evaluation import SpeakerTrainingResult

type ReadSamples = Callable[[Path], tuple[list[Fields], str, dict[str, int]]]
type FitSpeaker = Callable[[list[Fields], str], SpeakerTrainingResult]


def train_from_manifest(
    processed_dir: Path, *, read_samples: ReadSamples, fit: FitSpeaker
) -> SpeakerTrainingResult:
    """校验固定集合清单，然后使用原始行和指纹训练。

    Args:
        processed_dir: 保存正式样本清单和摘要的目录。
        read_samples: 读取样本、校验配套摘要并返回输入指纹和排除计数。
        fit: 使用已验证的样本和指纹执行模型训练。
    Returns:
        训练权重及固定测试集的评估结果。
    """
    manifest, fingerprint, excluded = read_samples(processed_dir)
    analyze_samples(manifest, fingerprint, excluded)
    return fit(manifest, fingerprint)
