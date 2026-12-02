"""组装固定数据划分的实时角色模型训练入口。"""

from collections.abc import Callable

from filelock import FileLock

from configs import live_speaker_config, paths
from src.application.processing.data_analysis import analyze_samples
from src.domain.common import Fields
from src.infrastructure.processing.analysis_files import read_processed_samples


def train_live_reference(notify: Callable[[str], None]) -> Fields:
    """训练用于实时识别的 CAM++ 分类头并返回评估报告。

    Args:
        notify: 接收提取声纹进度的回调。
    Returns:
        权重标识、验证选择与固定测试指标。
    """
    from src.infrastructure.training.live_embedding import (
        LIVE_EMBEDDING_HEAD,
        SpeakerEmbeddingEncoder,
    )
    from src.infrastructure.training.live_embedding_training import (
        extract_embeddings,
        publish_live_head,
    )

    layout = paths.voice_data
    head = paths.outputs.weights_dir / LIVE_EMBEDDING_HEAD
    report = (
        paths.outputs.reports_dir / "speaker_realtime_eval" / "camplus_calibrated.json"
    )
    head.parent.mkdir(parents=True, exist_ok=True)
    settings = live_speaker_config
    with FileLock(head.with_suffix(".lock"), timeout=0):
        rows, fingerprint, excluded = read_processed_samples(layout.processed_dir)
        analyze_samples(rows, fingerprint, excluded)
        encoder = SpeakerEmbeddingEncoder(
            layout.models_dir / settings.embedding_model,
            settings.embedding_sha256,
            settings.embedding_threads,
        )
        labels, embeddings = extract_embeddings(
            layout.processed_dir, rows, encoder, notify
        )
        return publish_live_head(
            labels, embeddings, encoder.sha256, fingerprint, head, report
        )
