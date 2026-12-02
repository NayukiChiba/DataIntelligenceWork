"""导出运行时只读配置，如 `from configs import paths, web_config`。"""

from ._loader import load_config, load_paths
from ._schemas import (
    AlignmentConfig,
    ApiConfig,
    LiveSpeakerConfig,
    QualityConfig,
    SamplePreparationConfig,
    SpeakerTrainingConfig,
    VoiceConfig,
)

# 先从 paths.yaml 找到模块配置目录和 dotenv，供下面各模块复用。
paths = load_paths()
web_config = ApiConfig(
    **load_config("web.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_WEB_")
)
acquisition_config = VoiceConfig(
    **load_config(
        "acquisition.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_ACQUISITION_"
    )
)
alignment_config = AlignmentConfig(
    **load_config(
        "alignment.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_ALIGNMENT_"
    )
)
quality_config = QualityConfig(
    **load_config("quality.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_QUALITY_")
)
sample_preparation_config = SamplePreparationConfig(
    **load_config(
        "sample_preparation.yaml",
        paths=paths,
        env_prefix="DATA_INTELLIGENCE_SAMPLE_PREPARATION_",
    )
)
speaker_training_config = SpeakerTrainingConfig(
    **load_config(
        "speaker_training.yaml",
        paths=paths,
        env_prefix="DATA_INTELLIGENCE_SPEAKER_TRAINING_",
    )
)
custom_speaker_training_config = load_config(
    "custom_speaker_training.yaml",
    paths=paths,
    env_prefix="DATA_INTELLIGENCE_CUSTOM_SPEAKER_",
)
custom_ensemble_config = load_config(
    "custom_ensemble.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_CUSTOM_ENSEMBLE_"
)
live_speaker_config = LiveSpeakerConfig(
    **load_config(
        "live_speaker.yaml",
        paths=paths,
        env_prefix="DATA_INTELLIGENCE_LIVE_SPEAKER_",
    )
)
# 实验跟踪配置只导出 YAML 中声明的非敏感字段。
swanlab_config = load_config(
    "swanlab.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_SWANLAB_"
)

__all__ = [
    "acquisition_config",
    "alignment_config",
    "custom_ensemble_config",
    "custom_speaker_training_config",
    "paths",
    "quality_config",
    "sample_preparation_config",
    "speaker_training_config",
    "swanlab_config",
    "live_speaker_config",
    "web_config",
]
