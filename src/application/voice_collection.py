"""语音采集和查询用例，以及用例需要的接口。"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.domain.voice_models import (
    LANGUAGE,
    SCHEMA_VERSION,
    AudioAsset,
    VoiceLine,
    VoicePage,
    VoiceRecord,
    make_records,
    observe_dialogue_speakers,
)
from src.domain.voice_training import apply_audio_metadata, build_audio_layout

type VoiceCoverage = dict[str, Any]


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


class VoiceDataset(Protocol):
    """采集与查询所需的数据集接口。"""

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

    def read_voices(self) -> Iterable[VoiceRecord]:
        """读取最近一次发布的语音标注。

        Returns:
            可以按清单顺序遍历的标注记录。

        Raises:
            FileNotFoundError: 数据集尚无已保存的标注清单。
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

    def resolve_audio(self, audio_path: str) -> Path:
        """检查标注引用的本地音频。

        Args:
            audio_path: 标注中保存的音频路径。

        Returns:
            已存在的本地音频绝对路径。

        Raises:
            FileNotFoundError: 路径越出数据集的音频目录，或对应文件缺失。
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


class VoiceService:
    """语音采集、标注查询和音频访问的应用服务。

    Attributes:
        source: 提供索引与配音条目的数据源。
        dataset: 提供标注、报告及本地音频访问的数据集。
        character_names: 提供角色英文名映射的数据源。
    """

    def __init__(
        self,
        source: VoiceSource,
        dataset: VoiceDataset,
        character_names: CharacterNameSource,
    ) -> None:
        """绑定采集和查询所使用的依赖。

        Args:
            source: 提供语音索引和配音条目的数据源。
            dataset: 用于存储和读取结果的数据集。
            character_names: 角色中文名到英文名的映射来源。
        """
        self.source = source
        self.dataset = dataset
        self.character_names = character_names

    def collect(
        self,
        *,
        offline_pages: bool,
        metadata_only: bool,
        saved_dir: Path | None,
        notify: Callable[[str], None],
    ) -> CollectionResult:
        """在取得数据集写入锁后采集语音并发布报告。

        Args:
            offline_pages: 是否只从本地读取词条和角色名称映射。
            metadata_only: 是否只整理标注及已有音频，从而跳过音频下载。
            saved_dir: 词条 JSON 导入目录，None 表示省略导入。
            notify: 接收采集进度与可恢复问题的回调。

        Returns:
            含完整性状态和覆盖报告的本次采集结果。

        Raises:
            CollectionBusy: 当前数据集已有写入任务。
            VoiceSourceError: 无法读取或解析角色索引。
        """
        with self.dataset.collection_lock():
            return self._collect(offline_pages, metadata_only, saved_dir, notify)

    def list_voices(
        self, *, character: str | None, speaker: str | None, offset: int, limit: int
    ) -> dict[str, Any]:
        """分页查询匹配角色与说话人的语音标注。

        Args:
            character: 角色中文或英文名，None 表示任意角色。
            speaker: 说话人中文或英文名，匹配多人录音中的参与者。
                None 表示任意说话人。
            offset: 第一条返回记录的偏移量，从 0 开始。
            limit: 最多返回的记录数。

        Returns:
            包含 items、total、offset 和 limit 的分页结果。

        Raises:
            FileNotFoundError: 标注清单尚未生成。
        """
        matches = [
            row
            for row in self.dataset.read_voices()
            if (
                character is None
                or character in (row["character"], row.get("characterEn"))
            )
            and (
                speaker is None
                or speaker in row["speakers"]
                or speaker in row.get("speakersEn", [])
            )
        ]
        return {
            "items": matches[offset : offset + limit],
            "total": len(matches),
            "offset": offset,
            "limit": limit,
        }

    def get_coverage(self) -> VoiceCoverage:
        """获取最近一次采集报告。

        Returns:
            数据集最近一次保存的覆盖报告。

        Raises:
            FileNotFoundError: 覆盖报告尚未生成。
        """
        return self.dataset.read_coverage()

    def get_audio_file(self, voice_id: str) -> Path:
        """按标注 ID 获取已下载的音频文件。

        Args:
            voice_id: 标注清单中记录的语音 ID。

        Returns:
            已下载音频的绝对路径。

        Raises:
            FileNotFoundError: 标注清单、指定记录或对应音频缺失。
        """
        for row in self.dataset.read_voices():
            if (
                row["id"] == voice_id
                and row["audioStatus"] == "downloaded"
                and row["audioPath"]
            ):
                return self.dataset.resolve_audio(row["audioPath"])
        raise FileNotFoundError("语音音频未找到")

    def _collect(
        self,
        offline_pages: bool,
        metadata_only: bool,
        saved_dir: Path | None,
        notify: Callable[[str], None],
    ) -> CollectionResult:
        """在调用方持有写入锁时执行实际采集流程。"""
        name_index = self.character_names.read_names(
            offline=offline_pages, saved_dir=saved_dir
        )
        if name_index.warning:
            notify(name_index.warning)
        names = name_index.names
        pages = self.source.list_pages(offline_pages, saved_dir)
        records: list[VoiceRecord] = []
        page_reports = []
        transcript_only = 0
        blocked_status = None
        for page in pages:
            page_info = {
                "character": page.character,
                "characterEn": names.get(page.traveler_variant or page.character),
                "url": page.url,
                "travelerVariant": page.traveler_variant,
            }
            try:
                if blocked_status is not None:
                    raise VoiceSourceError(
                        f"远程词条请求因 HTTP {blocked_status} 已暂停"
                    )
                lines = self.source.read_lines(page.url, offline_pages, saved_dir)
            except VoiceSourceError as error:
                if error.blocked_status is not None:
                    blocked_status = error.blocked_status
                    notify(
                        f"观测枢返回 HTTP {blocked_status}，已暂停其余在线词条请求。"
                    )
                page_reports.append(
                    {**page_info, "status": "unavailable", "detail": str(error)}
                )
                continue

            audio_count = sum(len(line.audio_urls) for line in lines)
            transcript_count = sum(not line.audio_urls for line in lines)
            transcript_only += transcript_count
            observed_speakers = observe_dialogue_speakers(page, lines)
            for line in lines:
                records.extend(make_records(page, line, names, observed_speakers))
            page_reports.append(
                {
                    **page_info,
                    "status": "ok" if audio_count else "no_audio",
                    "audioRows": audio_count,
                    "transcriptOnlyRows": transcript_count,
                }
            )

        self.dataset.seed_manifest(records)
        layout = build_audio_layout(records)
        audio = self.dataset.collect_audio(layout, metadata_only, notify)
        apply_audio_metadata(records, audio.assets, audio.errors)
        self.dataset.write_manifest(records)

        training_speakers = Counter(
            row["training"]["speaker"] for row in records if row["training"]["eligible"]
        )
        referenced_names = {name for row in records for name in row["speakers"]}
        referenced_names.update(
            page.traveler_variant or page.character for page in pages
        )
        coverage = {
            "source": self.source.index_url,
            "schemaVersion": SCHEMA_VERSION,
            "language": LANGUAGE,
            "charactersInIndex": len({page.character for page in pages}),
            "pagesByStatus": dict(Counter(page["status"] for page in page_reports)),
            "pages": page_reports,
            "annotationRows": len(records),
            "transcriptOnlyRows": transcript_only,
            "uniqueAudioUrls": len(layout),
            "downloadedFiles": len(audio.assets),
            "audioAccessBlocked": audio.blocked,
            "downloadErrors": audio.errors,
            "audioMetadataErrors": {
                url: asset.metadata_error
                for url, asset in audio.assets.items()
                if asset.metadata_error
            },
            "missingEnglishNames": sorted(referenced_names - names.keys()),
            "characterNameWarning": name_index.warning,
            "trainingEligibleRows": sum(training_speakers.values()),
            "trainingSpeakers": dict(sorted(training_speakers.items())),
        }
        self.dataset.write_coverage(coverage)
        pages_complete = all(page["status"] != "unavailable" for page in page_reports)
        audio_complete = metadata_only or len(audio.assets) == len(layout)
        return CollectionResult(pages_complete and audio_complete, coverage)
