"""将已校验的固定划分映射为标准化 WAV 和角色索引。"""

from dataclasses import dataclass
from pathlib import Path

from src.domain.common import Fields
from src.domain.processing.speaker_samples import SPLITS


@dataclass(frozen=True)
class SpeakerExample:
    """正式清单中一个可加载的说话人样本。

    Attributes:
        sample_id: 可回查清单的唯一标识。
        audio_path: 解析后的标准化 WAV 路径。
        label: 按英文角色名排序的分类索引。
        duration_ms: 正式清单记录的录音长度，单位为毫秒。
    """

    sample_id: str
    audio_path: Path
    label: int
    duration_ms: int


def load_examples(
    processed_dir: Path, rows: list[Fields]
) -> tuple[dict[str, list[SpeakerExample]], list[str]]:
    """将三个集合转换为共享标签表的本地 WAV 引用。"""
    labels = sorted({row["speaker"] for row in rows})
    if {row["speaker"] for row in rows if row["split"] == "train"} != set(labels):
        raise ValueError("验证或测试集合含有训练集未覆盖的角色")
    indices = {label: index for index, label in enumerate(labels)}
    splits = {split: [] for split in SPLITS}
    audio_root = processed_dir / "audio"
    for row in rows:
        path = (processed_dir / row["audio_path"]).resolve()
        if not path.is_relative_to(audio_root) or not path.is_file():
            raise ValueError(f"样本音频无法访问：{row['sample_id']}")
        splits[row["split"]].append(
            SpeakerExample(
                row["sample_id"], path, indices[row["speaker"]], row["duration_ms"]
            )
        )
    if any(not examples for examples in splits.values()):
        raise ValueError("完整训练需要非空的训练、验证和测试集合")
    return splits, labels
