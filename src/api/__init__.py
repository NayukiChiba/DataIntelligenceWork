"""项目对内提供的 Python 接口。"""

from pathlib import Path

from src.api.quality import run_voice_quality
from src.api.samples import prepare_voice_samples
from src.application.sample_preparation import SampleBuild
from src.application.voice_collection import (
    CollectionBusy,
    CollectionResult,
    VoiceCoverage,
    VoiceService,
    VoiceSourceError,
)
from src.domain.voice_models import VoiceRecord
from src.domain.voice_quality import QualityReport

__all__ = [
    "CollectionBusy",
    "CollectionResult",
    "QualityReport",
    "SampleBuild",
    "VoiceCoverage",
    "VoiceRecord",
    "VoiceService",
    "VoiceSourceError",
    "create_voice_service",
    "prepare_voice_samples",
    "run_voice_quality",
]


def create_voice_service(output_dir: Path | None = None) -> VoiceService:
    """为 HTTP、命令行、终端和 Python 调用方组装语音服务。"""
    from configs.configs import APP_CONFIG, PATHS
    from src.infrastructure.character_names import GenshinCharacterNames
    from src.infrastructure.file_voice_dataset import FileVoiceDataset
    from src.infrastructure.observatory_voice_source import ObservatoryVoiceSource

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
