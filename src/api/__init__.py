"""项目对内提供的 Python 接口。"""

from src.api.acquisition import create_voice_service
from src.api.analysis import DataAnalysisResult, analyze_prepared_samples
from src.api.dialogues import DialogueSplitResult, export_dialogue_segments
from src.api.quality import run_voice_quality
from src.api.samples import prepare_voice_samples
from src.application.acquisition.contracts import (
    CollectionBusy,
    CollectionResult,
    VoiceSourceError,
)
from src.application.acquisition.service import VoiceService
from src.application.sample_preparation import SampleBuild
from src.domain.voice_models import VoiceCoverage, VoiceRecord
from src.domain.voice_quality import QualityReport

__all__ = [
    "CollectionBusy",
    "CollectionResult",
    "DataAnalysisResult",
    "DialogueSplitResult",
    "QualityReport",
    "SampleBuild",
    "VoiceCoverage",
    "VoiceRecord",
    "VoiceService",
    "VoiceSourceError",
    "analyze_prepared_samples",
    "create_voice_service",
    "export_dialogue_segments",
    "prepare_voice_samples",
    "run_voice_quality",
]
