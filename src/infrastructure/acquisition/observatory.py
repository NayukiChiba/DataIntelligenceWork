"""读取观测枢公开角色词条中的中文配音。"""

import json
import time
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

from configs.configs import VoiceConfig
from src.application.acquisition.contracts import VoiceSourceError
from src.domain.acquisition.records import (
    TRAVELER,
    TRAVELER_ACTION_SCENES,
    TRAVELER_VARIANTS,
    VoiceLine,
    VoicePage,
)
from src.infrastructure.common.atomic_file import write_file
from src.infrastructure.common.audio_format import AUDIO_EXTENSIONS

OBSERVATORY_ENTRY = "https://baike.mihoyo.com/ys/obc/content/{entry_id}/detail"


class ObservatoryVoiceSource:
    """读取观测枢公开配音词条并保存采集快照。

    Attributes:
        snapshots_dir: 按词条 ID 保存采集输入的目录。
        settings: 观测枢接口地址、角色索引和请求参数。
        index_url: 角色索引的公开页面地址，用于标注来源。
    """

    def __init__(self, snapshots_dir: Path, settings: VoiceConfig) -> None:
        """配置词条快照和公开接口。

        Args:
            snapshots_dir: 保存已验证词条 JSON 的快照目录。
            settings: 提供角色索引 ID 和请求参数的采集配置。
        """
        self.snapshots_dir = snapshots_dir
        self.settings = settings
        self.index_url = OBSERVATORY_ENTRY.format(
            entry_id=settings.observatory_index_id
        )

    def list_pages(self, offline: bool, saved_dir: Path | None) -> list[VoicePage]:
        """列出角色词条，并跟随旅行者「配音展示」链接。

        Args:
            offline: 是否只使用已保存的词条快照。
            saved_dir: 按词条 ID 命名的 JSON 导入目录，可为 None。

        Returns:
            按配音词条 ID 去重的角色页面列表。

        Raises:
            VoiceSourceError: 角色索引无法读取或解析。
        """
        index = self.load_page(self.settings.observatory_index_id, offline, saved_dir)
        try:
            entries = parse_character_index(index)
        except (KeyError, TypeError, ValueError) as error:
            raise VoiceSourceError(f"角色索引解析失败：{error}") from error
        pages: dict[int, VoicePage] = {}
        unresolved_traveler_entries = []
        remote_blocked = False
        for entry_id, character in entries.items():
            if not character.startswith(TRAVELER):
                pages[entry_id] = VoicePage(
                    character, OBSERVATORY_ENTRY.format(entry_id=entry_id)
                )
                continue
            try:
                if remote_blocked:
                    unresolved_traveler_entries.append(entry_id)
                    continue
                detail = self.load_page(entry_id, offline, saved_dir)
                links = parse_traveler_links(detail)
                if not links:
                    unresolved_traveler_entries.append(entry_id)
                for target_id, variant in links.items():
                    pages[target_id] = VoicePage(
                        TRAVELER, OBSERVATORY_ENTRY.format(entry_id=target_id), variant
                    )
            except VoiceSourceError as error:
                unresolved_traveler_entries.append(entry_id)
                if error.blocked_status is not None:
                    remote_blocked = True
        variants = {page.traveler_variant for page in pages.values()}
        if not set(TRAVELER_VARIANTS).issubset(variants):
            for entry_id in unresolved_traveler_entries:
                pages[entry_id] = VoicePage(
                    TRAVELER, OBSERVATORY_ENTRY.format(entry_id=entry_id)
                )
        return list(pages.values())

    def read_lines(
        self, url: str, offline: bool, saved_dir: Path | None
    ) -> list[VoiceLine]:
        """读取角色词条的中文语音。

        Args:
            url: 观测枢角色配音词条的公开 URL。
            offline: 是否使用已保存的词条快照。
            saved_dir: 按词条 ID 命名的 JSON 导入目录，可为 None。

        Returns:
            按观测枢展示顺序提取的中文配音条目。

        Raises:
            VoiceSourceError: 词条无法读取、解析或没有中文配音条目。
        """
        try:
            entry_id = int(Path(urlsplit(url).path).parent.name)
            payload = self.load_page(entry_id, offline, saved_dir)
            lines = parse_chinese_voices(payload)
            if not lines:
                raise ValueError("公开词条暂未收录中文配音展示")
            return lines
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise VoiceSourceError(str(error)) from error

    def load_page(
        self, entry_id: int, offline: bool, saved_dir: Path | None = None
    ) -> dict[str, Any]:
        """按请求选择导入文件、采集快照或公开接口。

        Args:
            entry_id: 观测枢词条 ID，也用于拼接本地 JSON 文件名。
            offline: 是否使用采集快照。
            saved_dir: 显式指定的词条 JSON 目录，优先于其他来源。

        Returns:
            词条页面数据，包含名称和模块列表。

        Raises:
            VoiceSourceError: 词条缺失、请求失败或返回数据无效。
        """
        snapshot_path = self.snapshots_dir / f"{entry_id}.json"
        input_path = None
        try:
            if saved_dir is not None or offline:
                input_path = (
                    saved_dir / snapshot_path.name
                    if saved_dir is not None
                    else snapshot_path
                )
                if not input_path.is_file():
                    raise FileNotFoundError(f"缺少词条快照：{input_path}")
                body = json.loads(input_path.read_bytes())
            else:
                time.sleep(self.settings.page_delay_seconds)
                query = urlencode(
                    {"app_sn": "ys_obc", "entry_page_id": entry_id, "lang": "zh-cn"}
                )
                url = f"{self.settings.observatory_page_api}?{query}"
                request = Request(url, headers={"User-Agent": self.settings.user_agent})
                with urlopen(
                    request, timeout=self.settings.page_timeout_seconds
                ) as response:
                    body = json.load(response)
            if "retcode" in body:
                if body["retcode"] != 0:
                    raise ValueError(body.get("message") or "词条接口返回错误")
                page = body["data"]["page"]
            else:
                page = body
            if int(page["id"]) != entry_id:
                raise ValueError(f"词条 ID 不一致：{entry_id}")
            if input_path != snapshot_path:
                write_file(snapshot_path, json.dumps(page, ensure_ascii=False) + "\n")
            return page
        except (OSError, HTTPException, KeyError, TypeError, ValueError) as error:
            blocked = (
                error.code
                if isinstance(error, HTTPError)
                and error.code in self.settings.blocked_statuses
                else None
            )
            raise VoiceSourceError(str(error), blocked) from error


def parse_character_index(page: dict[str, Any]) -> dict[int, str]:
    """从公开索引中提取已上线角色的词条 ID。"""
    index: dict[int, str] = {}
    for component in get_components(page, "filter_table"):
        for row in component["table"]["row"]:
            content = BeautifulSoup(row[0], "html.parser")
            for entry in content.select(
                '[data-entry-id][data-entry-name][data-entry-status="Online"]'
            ):
                index[int(entry["data-entry-id"])] = str(
                    entry["data-entry-name"]
                ).strip()
    if not index:
        raise ValueError("未在角色索引找到公开词条")
    return index


def parse_traveler_links(page: dict[str, Any]) -> dict[int, str]:
    """从旅行者的配音展示模块读取空与荧的独立配音词条。"""
    links = {}
    for component in get_components(page, "collapse_panel", module_name="配音展示"):
        content = BeautifulSoup(component.get("rich_text", ""), "html.parser")
        for entry in content.select(
            '[data-entry-id][data-entry-name][data-entry-status="Online"]'
        ):
            label = str(entry["data-entry-name"])
            for variant in TRAVELER_VARIANTS:
                if f"语音展示（{variant}）" in label:
                    links[int(entry["data-entry-id"])] = variant
    return links


def parse_chinese_voices(page: dict[str, Any]) -> list[VoiceLine]:
    """提取汉语语音标题、台词和音频链接。"""
    lines = []
    for component in get_components(page, "role_voice"):
        for language in component.get("list", []):
            if language.get("tab_name", "").strip() not in {"汉语", "简体中文", "中文"}:
                continue
            for row in language.get("table", []):
                topic = str(row.get("name") or "").strip()
                transcript = str(row.get("content") or "").strip()
                if "<" in transcript:
                    transcript = BeautifulSoup(transcript, "html.parser").get_text(
                        "\n", strip=True
                    )
                audio_url = str(row.get("audio_url") or "").strip()
                parsed = urlsplit(audio_url)
                urls = (
                    (audio_url,)
                    if parsed.scheme == "https"
                    and Path(parsed.path).suffix.lower() in AUDIO_EXTENSIONS
                    else ()
                )
                if topic and (transcript or urls):
                    scene = next(
                        (
                            label
                            for label in sorted(TRAVELER_ACTION_SCENES)
                            if topic.startswith(label)
                        ),
                        "角色语音",
                    )
                    lines.append(VoiceLine(topic, scene, transcript, urls))
    return lines


def get_components(
    page: dict[str, Any], component_id: str, *, module_name: str | None = None
) -> list[dict[str, Any]]:
    """读取词条中指定类型的模块数据。"""
    return [
        json.loads(component["data"])
        for module in page.get("modules", [])
        if module_name is None or module["name"] == module_name
        for component in module.get("components", [])
        if component["component_id"] == component_id and component.get("data")
    ]
