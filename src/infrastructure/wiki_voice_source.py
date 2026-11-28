"""读取 BWIKI 页面并识别中文语音条目。"""

import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup, Tag

from configs.configs import VoiceConfig
from src.application.voice_collection import VoiceSourceError
from src.domain.voice_models import TRAVELER, TRAVELER_VARIANTS, VoiceLine, VoicePage
from src.infrastructure.atomic_file import write_file
from src.infrastructure.audio_format import AUDIO_EXTENSIONS

PAGE_CONTENT = "#mw-content-text .mw-parser-output"
AUDIO_SELECTOR = ".bikit-audio[data-src], audio[src], audio source[src]"


class WikiVoiceSource:
    """从已保存 HTML、页面缓存或 BWIKI 公开页面读取数据。"""

    def __init__(self, cache_dir: Path, settings: VoiceConfig) -> None:
        self.cache_dir = cache_dir
        self.settings = settings
        self.index_url = urljoin(settings.wiki_origin, quote(settings.wiki_index_path))

    def list_pages(self, offline: bool, saved_dir: Path | None) -> list[VoicePage]:
        """读取角色语音索引。"""
        try:
            content = load_page(
                self.index_url, self.cache_dir, offline, saved_dir, self.settings
            )
            return parse_index(content, self.settings.wiki_origin)
        except (OSError, HTTPException, ValueError) as error:
            raise source_error(error, self.settings) from error

    def read_lines(
        self, url: str, offline: bool, saved_dir: Path | None
    ) -> list[VoiceLine]:
        """读取指定页面的中文语音。"""
        try:
            content = load_page(url, self.cache_dir, offline, saved_dir, self.settings)
            return parse_voice_lines(content, self.settings.wiki_origin)
        except (OSError, HTTPException, ValueError) as error:
            raise source_error(error, self.settings) from error


def source_error(error: Exception, settings: VoiceConfig) -> VoiceSourceError:
    """把上游页面错误转换为应用层可识别的错误。"""
    blocked = (
        error.code
        if isinstance(error, HTTPError) and error.code in settings.blocked_statuses
        else None
    )
    return VoiceSourceError(str(error), blocked)


def load_page(
    url: str,
    cache_dir: Path,
    offline: bool,
    saved_dir: Path | None,
    settings: VoiceConfig,
) -> Tag:
    """从本地缓存读取或通过普通公开请求获取 Wiki HTML。"""
    title = unquote(urlsplit(url).path).removeprefix("/ys/").replace("/", "_")
    path = cache_dir / (title + ".html")
    local_path = path
    if not path.is_file() and saved_dir is not None:
        local_path = saved_dir / path.name
        if not local_path.is_file():
            local_path = next(iter(sorted(saved_dir.glob(title + " - *.html"))), path)
    if local_path.is_file():
        html = local_path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"页面未缓存：{path.name}")
    else:
        time.sleep(settings.page_delay_seconds)
        with urlopen(
            Request(url, headers={"User-Agent": settings.user_agent}),
            timeout=settings.page_timeout_seconds,
        ) as response:
            html = response.read()
    content = BeautifulSoup(html, "html.parser").select_one(PAGE_CONTENT)
    if content is None:
        raise ValueError("未找到 Wiki 页面正文")
    if not path.is_file():
        write_file(path, html)
    return content


def parse_index(content: Tag, origin: str) -> list[VoicePage]:
    """读取角色卡片，为旅行者展开空与荧的四个语音子页。"""
    pages: dict[str, VoicePage] = {}
    for link in content.select(".home-box-tag-2 a[href]"):
        character = link.get_text(strip=True)
        href = str(link["href"])
        if not character or not str(link.get("title", "")).endswith("语音"):
            continue
        url = urljoin(origin, href)
        if character == TRAVELER:
            # 旅行者入口页链接到空、空1、荧和荧1，四页均纳入样本。
            for variant in TRAVELER_VARIANTS:
                for suffix in ("", "1"):
                    subpage = urljoin(origin, f"{href}/{quote(variant)}{suffix}")
                    pages[subpage] = VoicePage(character, subpage, variant)
        else:
            pages[url] = VoicePage(character, url)

    if not pages:
        raise ValueError("没有找到角色语音入口，页面结构可能已变更")
    return list(pages.values())


def parse_voice_lines(content: Tag, origin: str) -> list[VoiceLine]:
    """按中文列提取语音，避免重复收录移动端和桌面端的相同条目。"""
    scene_by_node: dict[int, str] = {}
    scene = "角色语音"
    for child in content.find_all(recursive=False):
        if child.name in {"h2", "h3", "h4"}:
            heading = child.select_one(".mw-headline")
            if heading is not None:
                scene = heading.get_text(" ", strip=True)
                if scene == "语音":
                    scene = "角色语音"
        else:
            scene_by_node[id(child)] = scene

    for tabs in content.select(".resp-tabs"):
        labels = tabs.select(":scope > ul > li")
        panels = tabs.select(":scope > .resp-tabs-container > .resp-tab-content")
        scene_by_node.update(
            (id(panel), label.get_text(" ", strip=True))
            for label, panel in zip(labels, panels)
        )

    lines: dict[tuple[str, str, tuple[str, ...], str], VoiceLine] = {}
    mobile_keys = set()
    for table in content.select("table.wikitable"):
        rows = table.select(":scope > tbody > tr, :scope > tr")
        for header, audio_row in zip(rows, rows[1:]):
            labels = [
                cell.get_text(strip=True)
                for cell in header.find_all("th", recursive=False)
            ]
            cells = audio_row.find_all("td", recursive=False)
            if "中" not in labels or len(cells) != len(labels):
                continue
            title_row = rows[0].find("th", recursive=False)
            if title_row is None or rows[0] is header:
                continue
            topic = title_row.get_text(" ", strip=True)
            scene = get_scene(table, scene_by_node)
            transcript = get_text(
                table.select_one(".voice_text_chs_m, .voice_text_chs")
            )
            urls = get_audio_urls(cells[labels.index("中")], origin)
            if topic and (transcript or urls):
                lines[(scene, topic, urls, transcript)] = VoiceLine(
                    topic, scene, transcript, urls
                )
                mobile_keys.add((scene, topic))

    for transcript_node in content.select(".voice_text_chs"):
        container = transcript_node.parent
        if container is None or container.parent is None:
            continue
        cells = container.parent.find_all("div", recursive=False)
        if len(cells) != 6 or cells[-1] is not container:
            continue
        topic = cells[0].get_text(" ", strip=True)
        scene = get_scene(transcript_node, scene_by_node)
        if not topic or (scene, topic) in mobile_keys:
            continue
        transcript = get_text(transcript_node)
        urls = get_audio_urls(cells[1], origin)
        if transcript or urls:
            lines[(scene, topic, urls, transcript)] = VoiceLine(
                topic, scene, transcript, urls
            )

    if not lines:
        raise ValueError("没有识别到中文语音条目，页面可能尚未收录或结构有变化")
    return list(lines.values())


def get_scene(node: Tag, scene_by_node: dict[int, str]) -> str:
    """优先使用页面选项卡，并兼容按章节展示的语音。"""
    if id(node) in scene_by_node:
        return scene_by_node[id(node)]
    return next(
        (
            scene_by_node[id(parent)]
            for parent in node.parents
            if id(parent) in scene_by_node
        ),
        "角色语音",
    )


def get_text(node: Tag | None) -> str:
    """保留 HTML 换行中承载的说话人轮次。"""
    if node is None:
        return ""
    for line_break in node.find_all("br"):
        line_break.replace_with("\n")
    for paragraph in node.find_all(["p", "li"]):
        paragraph.insert_after("\n")
    return "\n".join(
        line.strip() for line in node.get_text().splitlines() if line.strip()
    )


def get_audio_urls(cell: Tag, origin: str) -> tuple[str, ...]:
    """读取该语言格内由页面提供的音频链接。"""
    urls = []
    for player in cell.select(AUDIO_SELECTOR):
        raw_url = str(player.get("data-src") or player.get("src") or "").strip()
        url = urljoin(origin, raw_url)
        parts = urlsplit(url)
        if (
            parts.scheme == "https"
            and Path(parts.path).suffix.lower() in AUDIO_EXTENSIONS
        ):
            urls.append(url)
    return tuple(dict.fromkeys(urls))
