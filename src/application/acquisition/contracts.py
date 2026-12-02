"""定义原始语音采集依赖的接口、结果和异常。"""

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.application.acquisition.raw_voices import RawVoiceReader
from src.domain.acquisition.records import VoiceLine, VoicePage
from src.domain.acquisition.voice_models import AudioAsset, VoiceCoverage, VoiceRecord


class VoiceSourceError(Exception):
    """语音词条无法获取或解析。

    Attributes:
        blocked_status: 需要停止远程请求的 HTTP 状态码，其他错误为 None。
    """

    def __init__(self, message: str, blocked_status: int | None = None) -> None:
        """保存语音数据源的错误信息。

        Args:
            message: 用于覆盖报告和错误提示的原因。
            blocked_status: 已触发访问限制时收到的 HTTP 状态码。
        """
        super().__init__(message)
        self.blocked_status = blocked_status


class CollectionBusy(Exception):
    """同一数据目录已有采集任务。"""


@dataclass(frozen=True)
class AudioBatch:
    """一次音频准备任务的结果。

    Attributes:
        assets: 音频 URL 到已保存音频及其元数据的映射。
        errors: 音频 URL 到本次下载或文件读取错误的映射。
        blocked: 是否遇到需要停止远程下载的 HTTP 状态码。
    """

    assets: dict[str, AudioAsset]
    errors: dict[str, str]
    blocked: bool


@dataclass(frozen=True)
class CollectionResult:
    """一次语音采集完成后的状态和统计信息。

    Attributes:
        complete: 是否取得所有词条和所需音频。仅整理元数据时只检查词条。
        coverage: 本次采集生成的覆盖报告，包含所有缺项。
    """

    complete: bool
    coverage: VoiceCoverage


@dataclass(frozen=True)
class CharacterNames:
    """角色名查询结果。

    Attributes:
        names: 角色中文名到英文名的映射。
        warning: 读取失败或结果不完整时的提示，正常时为 None。
    """

    names: dict[str, str]
    warning: str | None = None


class CharacterNameSource(Protocol):
    """为采集用例提供中文到英文角色名映射的接口。"""

    def read_names(
        self, *, offline: bool, saved_dir: Path | None = None
    ) -> CharacterNames:
        """获取本次采集使用的角色名称。

        Args:
            offline: 是否使用本地采集快照。
            saved_dir: 指定的词条及名称快照目录。

        Returns:
            名称映射及获取结果中的可恢复问题。
        """
        ...


class VoiceSource(Protocol):
    """为采集用例提供角色索引与配音条目的接口。

    Attributes:
        index_url: 公开角色索引的来源地址，用于覆盖报告。
    """

    index_url: str

    def list_pages(self, offline: bool, saved_dir: Path | None) -> list[VoicePage]:
        """从索引列出可采集的配音词条。

        Args:
            offline: 是否禁止获取远程索引和词条。
            saved_dir: 要导入的词条目录，None 表示省略导入。

        Returns:
            关联到角色的配音词条列表。

        Raises:
            VoiceSourceError: 无法读取或解析角色索引。
        """
        ...

    def read_lines(
        self, url: str, offline: bool, saved_dir: Path | None
    ) -> list[VoiceLine]:
        """读取一个词条的语音条目。

        Args:
            url: 由索引返回的来源词条 URL。
            offline: 是否只允许读取本地词条。
            saved_dir: 要导入的词条目录，None 表示省略导入。

        Returns:
            词条中的中文配音记录列表。

        Raises:
            VoiceSourceError: 词条无法读取或解析。
        """
        ...


class VoiceDataset(RawVoiceReader, Protocol):
    """为采集提供原始语音读取和写入操作。"""

    def collection_lock(self) -> AbstractContextManager[None]:
        """提供数据集写入锁。

        Returns:
            进入时尝试获取排他锁，退出时释放锁的上下文管理器。

        Raises:
            CollectionBusy: 进入上下文时发现已有采集任务。
        """
        ...

    def seed_manifest(self, records: list[VoiceRecord]) -> None:
        """首次采集时保存初始标注清单。

        Args:
            records: 音频处理开始前生成的语音标注。
        """
        ...

    def write_manifest(self, records: list[VoiceRecord]) -> None:
        """发布本次采集的语音标注清单。

        Args:
            records: 已合并音频状态和训练信息的语音标注。
        """
        ...

    def write_coverage(self, report: VoiceCoverage) -> None:
        """持久化本次采集的覆盖结果。

        Args:
            report: 本次采集的完整覆盖报告。
        """
        ...

    def read_coverage(self) -> VoiceCoverage:
        """读取最近一次保存的覆盖信息。

        Returns:
            持久化的采集覆盖报告。

        Raises:
            FileNotFoundError: 数据集尚无覆盖报告。
        """
        ...

    def collect_audio(
        self,
        layout: Mapping[str, tuple[str, ...]],
        metadata_only: bool,
        notify: Callable[[str], None],
    ) -> AudioBatch:
        """准备并归档本批录音。

        Args:
            layout: 音频 URL 与其相对分类目录的映射。
            metadata_only: 是否只复用已有音频及读取元数据。
            notify: 接收采集进度消息的回调。

        Returns:
            取得的音频、失败详情及远程请求是否受限。
        """
        ...
