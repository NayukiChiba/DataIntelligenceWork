"""执行语音采集、标注查询和音频访问用例。"""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.application.acquisition.contracts import (
    CharacterNameSource,
    CollectionResult,
    VoiceDataset,
    VoiceSource,
    VoiceSourceError,
)
from src.domain.acquisition.labeling import apply_audio_metadata, build_audio_layout
from src.domain.acquisition.records import make_records, observe_dialogue_speakers
from src.domain.acquisition.voice_models import (
    LANGUAGE,
    SCHEMA_VERSION,
    VoiceCoverage,
    VoiceRecord,
)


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

        # 首次采集先发布可查询的台词，音频下载完成后再补齐文件和状态。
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
