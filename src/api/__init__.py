"""项目对内提供的 Python 接口。"""

from src.api.acquisition.service import create_voice_service
from src.api.preprocessing.dialogues import (
    DialogueSplitResult,
    export_dialogue_segments,
)
from src.api.preprocessing.quality import run_voice_quality
from src.api.processing.analysis import DataAnalysisResult, analyze_prepared_samples
from src.api.processing.samples import prepare_voice_samples
from src.api.training.cam import train_cam_speaker
from src.api.training.custom import evaluate_custom_speaker, train_custom_speaker
from src.api.training.ensemble import combine_custom_speakers
from src.api.training.speaker import predict_speakers
from src.application.acquisition.contracts import (
    CollectionBusy,
    CollectionResult,
    VoiceSourceError,
)
from src.application.acquisition.service import VoiceService
from src.application.processing.sample_preparation import SampleBuild
from src.domain.acquisition.voice_models import VoiceCoverage, VoiceRecord
from src.domain.preprocessing.voice_quality import QualityReport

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
    "combine_custom_speakers",
    "create_voice_service",
    "evaluate_custom_speaker",
    "export_dialogue_segments",
    "predict_speakers",
    "prepare_voice_samples",
    "run_voice_quality",
    "train_cam_speaker",
    "train_custom_speaker",
]
