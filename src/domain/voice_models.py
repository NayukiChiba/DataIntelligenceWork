"""供多个阶段共同读取的语音清单契约和音频元数据。"""

import re
from dataclasses import dataclass
from typing import Any

LANGUAGE = "zh-CN"
SCHEMA_VERSION = 2
SPEAKER_PREFIX = re.compile(
    r"(?m)^[ \t]*(?:[\u25cf\u2022][ \t]*)?([\u3400-\u9fff·]{1,16})[ \t]*[：:][ \t]*"
)


type VoiceRecord = dict[str, Any]
type VoiceCoverage = dict[str, Any]


@dataclass(frozen=True)
class AudioAsset:
    """已保存的音频文件和用于训练筛选的元数据。

    Attributes:
        path: 相对于数据集根目录的音频路径。
        sha256: 音频文件内容的 SHA-256 指纹。
        size_bytes: 音频文件的字节数。
        format: 实际容器格式，例如 mp3 或 ogg。
        duration_ms: 音频时长，单位为毫秒，无法获取时为 None。
        sample_rate_hz: 采样率，单位为赫兹，无法获取时为 None。
        channels: 声道数，无法获取时为 None。
        metadata_error: 解析技术元数据时的错误信息，解析成功时为 None。
    """

    path: str
    sha256: str
    size_bytes: int
    format: str
    duration_ms: int | None
    sample_rate_hz: int | None
    channels: int | None
    metadata_error: str | None = None
