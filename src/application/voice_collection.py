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
    """语音来源不可用，并在请求被限制时携带来源状态码。"""

    def __init__(self, message: str, blocked_status: int | None = None) -> None:
        super().__init__(message)
        self.blocked_status = blocked_status


class CollectionBusy(Exception):
    """同一数据目录已有采集任务。"""


@dataclass(frozen=True)
class AudioBatch:
    """已取得的音频及本次下载失败信息。"""

    assets: dict[str, AudioAsset]
    errors: dict[str, str]
    blocked: bool


@dataclass(frozen=True)
class CollectionResult:
    """采集是否完整及覆盖信息。"""

    complete: bool
    coverage: VoiceCoverage


@dataclass(frozen=True)
class CharacterNames:
    """中英文角色名称与读取时的问题。"""

    names: dict[str, str]
    warning: str | None = None


class CharacterNameSource(Protocol):
    """提供可更新的角色英文名。"""

    def read_names(self, *, offline: bool) -> CharacterNames: ...


class VoiceSource(Protocol):
    """提供角色索引和语音条目的数据源。"""

    index_url: str

    def list_pages(self, offline: bool, saved_dir: Path | None) -> list[VoicePage]: ...

    def read_lines(
        self, url: str, offline: bool, saved_dir: Path | None
    ) -> list[VoiceLine]: ...


class VoiceDataset(Protocol):
    """采集与查询所需的数据集接口。"""

    def collection_lock(self) -> AbstractContextManager[None]: ...

    def seed_manifest(self, records: list[VoiceRecord]) -> None: ...

    def write_manifest(self, records: list[VoiceRecord]) -> None: ...

    def write_coverage(self, report: VoiceCoverage) -> None: ...

    def read_voices(self) -> Iterable[VoiceRecord]: ...

    def read_coverage(self) -> VoiceCoverage: ...

    def resolve_audio(self, audio_path: str) -> Path: ...

    def collect_audio(
        self,
        layout: Mapping[str, tuple[str, ...]],
        metadata_only: bool,
        notify: Callable[[str], None],
    ) -> AudioBatch: ...


class VoiceService:
    """协调数据源、标注规则和数据集的用例。"""

    def __init__(
        self,
        source: VoiceSource,
        dataset: VoiceDataset,
        character_names: CharacterNameSource,
    ) -> None:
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
        """运行采集并记录所有可用语音与缺项。"""
        with self.dataset.collection_lock():
            return self._collect(offline_pages, metadata_only, saved_dir, notify)

    def list_voices(
        self, *, character: str | None, speaker: str | None, offset: int, limit: int
    ) -> dict[str, Any]:
        """按角色和实际说话人分页查询，包含多人对话匹配。"""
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
        """获取最近一次采集报告。"""
        return self.dataset.read_coverage()

    def get_audio_file(self, voice_id: str) -> Path:
        """按标注 ID 获取已下载的音频。"""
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
        name_index = self.character_names.read_names(offline=offline_pages)
        if name_index.warning:
            notify(name_index.warning)
        names = name_index.names
        pages = self.source.list_pages(offline_pages, saved_dir)
        records: list[VoiceRecord] = []
        page_reports = []
        transcript_only = 0
        site_blocked = offline_pages
        for page in pages:
            page_info = {
                "character": page.character,
                "characterEn": names.get(page.traveler_variant or page.character),
                "url": page.url,
                "travelerVariant": page.traveler_variant,
            }
            try:
                lines = self.source.read_lines(page.url, site_blocked, saved_dir)
            except VoiceSourceError as error:
                if error.blocked_status is not None:
                    site_blocked = True
                    notify(
                        f"观测枢返回 HTTP {error.blocked_status}，后续页面读取本地缓存。"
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
