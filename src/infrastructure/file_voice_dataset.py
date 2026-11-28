"""管理采集文件、本地语音查询和音频下载。"""

import json
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from threading import Event
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from filelock import FileLock, Timeout

from configs.configs import VoiceConfig
from src.application.voice_collection import AudioBatch, CollectionBusy, VoiceCoverage
from src.domain.voice_models import AudioAsset, VoiceRecord
from src.infrastructure.atomic_file import write_file
from src.infrastructure.audio_format import (
    AUDIO_EXTENSIONS,
    identify_audio,
    read_audio_asset,
)


class FileVoiceDataset:
    """使用本地文件保存标注、覆盖报告和语音音频的数据集。

    Attributes:
        output_dir: 数据集根目录的绝对路径。
        settings: 音频请求、并发数和受限状态码等采集配置。
        manifest: 逐行保存语音标注的 JSONL 文件路径。
        report_path: 保存最近一次采集覆盖报告的 JSON 文件路径。
        cache_dir: 存放采集锁和来源缓存的目录。
    """

    def __init__(self, output_dir: Path, settings: VoiceConfig) -> None:
        """绑定数据集的输出位置和音频采集配置。

        Args:
            output_dir: 存放音频、标注和覆盖报告的目录。
            settings: 下载音频时使用的请求及并发配置。
        """
        self.output_dir = output_dir.resolve()
        self.settings = settings
        self.manifest = self.output_dir / "voices.jsonl"
        self.report_path = self.output_dir / "coverage.json"
        self.cache_dir = self.output_dir / ".cache"

    @contextmanager
    def collection_lock(self) -> Iterator[None]:
        """在持有数据集独占锁的情况下执行采集操作。

        Yields:
            None。调用方可在上下文内更新数据集文件。

        Raises:
            CollectionBusy: 同一数据目录已有采集任务。
        """
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(self.cache_dir / "collection.lock", timeout=0):
                yield
        except Timeout as error:
            raise CollectionBusy("此数据目录正在采集") from error

    def seed_manifest(self, records: list[VoiceRecord]) -> None:
        """清单尚未生成时保存初始标注，以便中断后查询。

        Args:
            records: 下载音频前生成的初始语音标注。
        """
        if not self.manifest.is_file():
            self.write_manifest(records)

    def write_manifest(self, records: list[VoiceRecord]) -> None:
        """以 UTF-8 原子写入一行一个样本的 JSONL 文件。

        Args:
            records: 按输出顺序组织的语音标注记录。
        """
        write_file(
            self.manifest,
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        )

    def write_coverage(self, report: VoiceCoverage) -> None:
        """将采集结果原子写入覆盖报告。

        Args:
            report: 本次采集的覆盖率、缺项和错误详情。
        """
        write_file(
            self.report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    def read_voices(self) -> Iterator[VoiceRecord]:
        """按文件中的顺序读取已采集的语音标注。

        Yields:
            解码后的单条语音标注记录。

        Raises:
            FileNotFoundError: 尚无可读取的标注清单。
            json.JSONDecodeError: 清单中的一行无法解析。
        """
        for line in self.manifest.read_text(encoding="utf-8").split("\n"):
            if line:
                yield json.loads(line)

    def read_coverage(self) -> VoiceCoverage:
        """读取最近一次保存的采集覆盖信息。

        Returns:
            从覆盖报告 JSON 中解析出的字典。

        Raises:
            FileNotFoundError: 覆盖报告尚未生成。
            json.JSONDecodeError: 覆盖报告无法解析为 JSON。
        """
        with self.report_path.open(encoding="utf-8") as file:
            return json.load(file)

    def resolve_audio(self, audio_path: str) -> Path:
        """解析标注引用的音频文件位置。

        Args:
            audio_path: 标注中相对于数据集根目录的音频路径。

        Returns:
            数据集音频目录内已存在文件的绝对路径。

        Raises:
            FileNotFoundError: 路径越出音频目录或对应文件不存在。
        """
        audio_dir = self.output_dir / "audio"
        path = (self.output_dir / audio_path).resolve()
        if not path.is_relative_to(audio_dir) or not path.is_file():
            raise FileNotFoundError("语音音频未找到")
        return path

    def collect_audio(
        self,
        layout: Mapping[str, tuple[str, ...]],
        metadata_only: bool,
        notify: Callable[[str], None],
    ) -> AudioBatch:
        """按角色目录复用或下载音频，并计算训练所需的技术信息。

        Args:
            layout: 音频 URL 到角色分类目录各路径段的映射。
            metadata_only: 是否跳过远程下载，只使用已有文件。
            notify: 接收已处理文件数等进度消息的回调。

        Returns:
            已准备的音频、单文件错误和远程请求受限状态。

        Raises:
            FileNotFoundError: 用于定位已有文件的标注清单缺失。
            ValueError: 生成的目标路径越出音频目录或现有标注不可解析。
        """
        previous_paths = {
            row["audioUrl"]: row["audioPath"]
            for row in self.read_voices()
            if row["audioUrl"] in layout and row["audioPath"]
        }
        files = []
        for url, folders in layout.items():
            previous = None
            if audio_path := previous_paths.get(url):
                try:
                    previous = self.resolve_audio(audio_path)
                except FileNotFoundError:
                    pass  # 文件可能已从旧标注路径移动，继续检查缓存路径。
            files.append((url, get_audio_path(self.output_dir, url, folders), previous))

        blocked = Event()
        assets = {}
        errors = {}
        prepare = partial(
            prepare_audio,
            output_dir=self.output_dir,
            metadata_only=metadata_only,
            blocked=blocked,
            settings=self.settings,
        )
        with ThreadPoolExecutor(max_workers=self.settings.download_workers) as executor:
            for index, (url, asset, error) in enumerate(
                executor.map(prepare, files), 1
            ):
                if asset is not None:
                    assets[url] = asset
                if error:
                    errors[url] = error
                if index % 100 == 0 or index == len(files):
                    notify(f"已处理 {index}/{len(files)} 个音频文件")
        return AudioBatch(assets, errors, blocked.is_set())


def get_audio_path(output_dir: Path, url: str, folders: tuple[str, ...]) -> Path:
    """按角色目录和音频网址哈希生成稳定的路径。"""
    key = sha256(url.encode()).hexdigest()
    extension = Path(urlsplit(url).path).suffix.lower()
    path = output_dir.joinpath("audio", *folders, key + extension)
    if not path.resolve().is_relative_to(output_dir / "audio"):
        raise ValueError("角色音频路径超出数据目录")
    return path


def prepare_audio(
    file: tuple[str, Path, Path | None],
    *,
    output_dir: Path,
    metadata_only: bool,
    blocked: Event,
    settings: VoiceConfig,
) -> tuple[str, AudioAsset | None, str | None]:
    """优先复用本地音频，再根据配置决定是否下载。"""
    url, path, previous = file
    try:
        if local_path := find_local_audio(path):
            return url, read_audio_asset(local_path, output_dir), None
        legacy_hint = output_dir / "audio" / path.stem[:2] / path.name
        if previous := previous or find_local_audio(legacy_hint):
            with previous.open("rb") as audio:
                extension = identify_audio(audio.read(16))
            if extension:
                local_path = path.with_suffix(extension)
                link_audio(previous, local_path)
                return url, read_audio_asset(local_path, output_dir), None
        if metadata_only or blocked.is_set():
            return url, None, None
        time.sleep(settings.audio_delay_seconds)
        request = Request(url, headers={"User-Agent": settings.user_agent})
        with urlopen(request, timeout=settings.audio_timeout_seconds) as response:
            media_type = response.headers.get_content_type()
            audio = response.read()
        extension = identify_audio(audio)
        if not extension:
            raise ValueError(f"响应不是音频：{media_type}")
        local_path = path.with_suffix(extension)
        write_file(local_path, audio)
        return url, read_audio_asset(local_path, output_dir), None
    except (OSError, HTTPException, ValueError) as error:
        if isinstance(error, HTTPError) and error.code in settings.blocked_statuses:
            blocked.set()
        return url, None, str(error)


def link_audio(source: Path, target: Path) -> None:
    """保留现有音频，保证新标注发布前旧路径仍然可用。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.hardlink_to(source)
    except OSError:
        write_file(target, source.read_bytes())


def find_local_audio(path: Path) -> Path | None:
    """识别缓存的音频容器，将扩展名与实际内容对齐。"""
    for candidate in path.parent.glob(path.stem + ".*"):
        if candidate.suffix not in AUDIO_EXTENSIONS:
            continue
        with candidate.open("rb") as audio:
            extension = identify_audio(audio.read(16))
        if extension:
            target = candidate.with_suffix(extension)
            if candidate != target:
                candidate.replace(target)
            return target
    return None
