"""从项目配置目录加载并导出各模块配置。"""

from ._loader import load_config, load_paths
from ._schemas import (
    AlignmentConfig,
    ApiConfig,
    QualityConfig,
    SamplePreparationConfig,
    SpeakerTrainingConfig,
    VoiceConfig,
)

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
swanlab_config = load_config(
    "swanlab.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_SWANLAB_"
)

__all__ = [
    "acquisition_config",
    "alignment_config",
    "paths",
    "quality_config",
    "sample_preparation_config",
    "speaker_training_config",
    "swanlab_config",
    "web_config",
]
