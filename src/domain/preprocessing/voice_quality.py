"""描述语音质量检查的输入、发现与结果。"""

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from src.domain.acquisition.voice_models import AudioAsset
from src.domain.common import Fields

type ManifestKind = Literal["voices", "segments"]
type AudioRef = tuple[ManifestKind, str]


@dataclass(frozen=True)
class QualityIssue:
    """一项可追溯的质量检查发现。

    Attributes:
        rule: 稳定的检查规则标识。
        manifest: 记录所属的清单。
        source_voice_id: 原始语音 ID。
        turn_index: 切片对应的轮次。
        speaker: 已知的说话人英文名。
        path: 相对于数据目录的路径，或有问题的原始路径。
        line: 清单内的一基行号。
        details: 该规则的附加证据。
    """

    rule: str
    manifest: ManifestKind
    source_voice_id: str | None
    turn_index: int | None
    speaker: str | None
    path: str | None
    line: int | None
    details: Fields


@dataclass(frozen=True)
class VoiceManifest:
    """包含行号和内容指纹的音频标注清单。

    Attributes:
        sha256: 原始清单内容的 SHA-256。
        rows: 已解析的对象和对应行号。
        issues: 无法解析为对象的行。
        path: 相对于数据集根目录的清单路径。
    """

    sha256: str
    rows: list[tuple[int, Fields]]
    issues: list[QualityIssue]
    path: PurePosixPath


@dataclass(frozen=True)
class QualityRecord:
    """保留清单行号的语音记录及其质量分析标识。

    Attributes:
        manifest: 记录所在的清单。
        line: 清单内的一基行号。
        fields: 原始字段，保留数据集的命名契约。
        manifest_dir: 相对于数据集根目录的当前清单目录。
        source_dir: 相对于数据集根目录的原始语音清单目录。
    """

    manifest: ManifestKind
    line: int
    fields: Fields
    manifest_dir: PurePosixPath
    source_dir: PurePosixPath

    @property
    def voice_id(self) -> str | None:
        """读取原始语音 ID。"""
        key = "id" if self.manifest == "voices" else "sourceVoiceId"
        return get_text(self.fields, key)

    @property
    def turn_index(self) -> int | None:
        """读取有效的对话轮次。"""
        index = self.fields.get("turnIndex")
        return index if type(index) is int and index > 0 else None

    @property
    def speaker(self) -> str | None:
        """读取说话人英文名。"""
        return get_text(self.fields, "speakerEn")

    @property
    def audio_ref(self) -> AudioRef | None:
        """读取相对于当前清单的音频路径。"""
        path = get_text(self.fields, "audioPath")
        return (self.manifest, path) if path else None

    def issue(self, rule: str, **details: Any) -> QualityIssue:
        """构造可定位到本行的质量问题。"""
        path = get_text(self.fields, "audioPath")
        if path and rule != "invalid_audio_path":
            path = (self.manifest_dir / path).as_posix()
        elif not path and (source_path := get_text(self.fields, "sourceAudioPath")):
            path = (self.source_dir / source_path).as_posix()
        return QualityIssue(
            rule,
            self.manifest,
            self.voice_id,
            self.turn_index,
            self.speaker,
            path,
            self.line,
            details,
        )


def get_text(fields: Fields, key: str) -> str | None:
    """仅返回非空白的字符串字段。"""
    value = fields.get(key)
    return value if isinstance(value, str) and value.strip() else None


@dataclass(frozen=True)
class AudioCheck:
    """读取技术元数据并尝试完整解码后的文件状态。

    Attributes:
        path: 已解析的、相对于数据目录的音频路径。
        asset: 从本地文件读得的技术元数据和指纹。
        decoded_duration_ms: 从解码进度取得的音频时长。
        wav_duration_ms: 依据 PCM WAV 帧数计算的精确时长。
        wav_sample_width: PCM WAV 的每样本字节数。
        problem: 无法访问或解码的规则标识。
        detail: 文件问题的具体诊断。
    """

    path: str
    asset: AudioAsset | None = None
    decoded_duration_ms: float | None = None
    wav_duration_ms: float | None = None
    wav_sample_width: int | None = None
    problem: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class QualityReport:
    """一次质量分析的统计和明细。

    Attributes:
        summary: 可序列化的完整统计。
        issues: 带来源定位的问题和质量发现。
        review_queue: 分层抽取的人工试听任务。
    """

    summary: Fields
    issues: list[QualityIssue]
    review_queue: list[Fields]
