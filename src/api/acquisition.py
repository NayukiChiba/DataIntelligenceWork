"""组装原始语音采集与查询服务。"""

from pathlib import Path

from configs.configs import APP_CONFIG, PATHS
from src.application.acquisition.service import VoiceService


def create_voice_service(output_dir: Path | None = None) -> VoiceService:
    """为 HTTP、CLI、TUI 和 Python 调用方构造原始语音服务。

    Args:
        output_dir: 原始数据目录，省略时使用配置的 raw/。
    Returns:
        支持本地查询和语音采集的服务。
    """
    from src.infrastructure.acquisition.character_names import GenshinCharacterNames
    from src.infrastructure.acquisition.dataset import FileVoiceDataset
    from src.infrastructure.acquisition.observatory import ObservatoryVoiceSource

    dataset = FileVoiceDataset(
        output_dir if output_dir is not None else PATHS.voice_data.raw_dir,
        APP_CONFIG.voices,
    )
    source = ObservatoryVoiceSource(
        dataset.sources_dir / "observatory", APP_CONFIG.voices
    )
    names = GenshinCharacterNames(
        dataset.sources_dir / "character_names.json", APP_CONFIG.voices
    )
    return VoiceService(source, dataset, names)
