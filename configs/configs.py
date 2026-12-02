"""提供类型化配置及已有的聚合导入入口。"""

from dataclasses import dataclass

from . import (
    acquisition_config,
    alignment_config,
    paths,
    quality_config,
    sample_preparation_config,
    speaker_training_config,
    web_config,
)
from ._paths import PROJECT_ROOT, OutputPaths, PathsConfig, VoiceDataPaths
from ._schemas import (
    AlignmentConfig,
    ApiConfig,
    LiveSpeakerConfig,
    QualityConfig,
    SamplePreparationConfig,
    SpeakerTrainingConfig,
    VoiceConfig,
)


@dataclass(frozen=True)
class AppConfig:
    """为现有调用提供原有的配置聚合接口。

    Attributes:
        api: HTTP 服务的监听配置。
        voices: 角色词条、英文名和音频的采集配置。
        alignment: 对话对齐和音频切分配置。
        quality: 音频质量分析和试听抽样配置。
        sample_preparation: 说话人识别样本的处理配置。
        speaker_training: 说话人 CNN 的训练和调用配置。
    """

    api: ApiConfig
    voices: VoiceConfig
    alignment: AlignmentConfig
    quality: QualityConfig
    sample_preparation: SamplePreparationConfig
    speaker_training: SpeakerTrainingConfig


# 聚合入口直接引用已加载的模块配置，避免重新加载 YAML 或环境覆盖。
PATHS = paths
APP_CONFIG = AppConfig(
    api=web_config,
    voices=acquisition_config,
    alignment=alignment_config,
    quality=quality_config,
    sample_preparation=sample_preparation_config,
    speaker_training=speaker_training_config,
)

__all__ = [
    "APP_CONFIG",
    "PATHS",
    "PROJECT_ROOT",
    "AlignmentConfig",
    "ApiConfig",
    "OutputPaths",
    "PathsConfig",
    "QualityConfig",
    "SamplePreparationConfig",
    "SpeakerTrainingConfig",
    "LiveSpeakerConfig",
    "VoiceConfig",
    "VoiceDataPaths",
]
