# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["beautifulsoup4>=4.12,<5"]
# ///
"""采集原神 BWIKI 的中文角色语音和说话人标注。

使用方法：uv run src/collectGenshinVoices.py --help
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup, Tag

SITE = "https://wiki.biligame.com"
INDEX_URL = urljoin(SITE, "/ys/" + quote("角色语音"))
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "datasets" / "genshinVoices"
PAGE_CONTENT = "#mw-content-text .mw-parser-output"
AUDIO_SELECTOR = ".bikit-audio[data-src], audio[src], audio source[src]"
AUDIO_EXTENSIONS = {".mp3", ".ogg", ".wav", ".opus", ".m4a", ".flac"}
BLOCKED_STATUSES = {401, 403, 412, 429, 567}
TRAVELER = "旅行者"
TRAVELER_VARIANTS = ("空", "荧")
TRAVELER_ACTION_SCENES = {
    "元素战技",
    "元素爆发",
    "打开宝箱",
    "生命值低",
    "同伴生命值低",
    "倒下",
    "受击",
    "加入队伍",
}
USER_AGENT = "DataIntelligenceWork-GenshinVoices/1.0 (course project)"


@dataclass(frozen=True)
class VoicePage:
    """语音页面以及页面对应的角色和旅行者版本。"""

    character: str
    url: str
    travelerVariant: str | None = None


@dataclass(frozen=True)
class VoiceLine:
    """页面上同一条中文语音条目的标题、台词和音频地址。"""

    topic: str
    scene: str
    transcript: str
    audioUrls: tuple[str, ...]


@dataclass(frozen=True)
class DialogueTurn:
    """一轮对话的说话人和台词，位置由列表顺序表示。"""

    speaker: str | None
    text: str


def parseIndex(content: Tag) -> list[VoicePage]:
    """读取角色卡片，为旅行者展开空与荧的四个语音子页。"""
    pages: dict[str, VoicePage] = {}
    for link in content.select(".home-box-tag-2 a[href]"):
        character = link.get_text(strip=True)
        href = str(link["href"])
        if not character or not str(link.get("title", "")).endswith("语音"):
            continue
        url = urljoin(SITE, href)
        if character == TRAVELER:
            # 旅行者入口页链接到空、空1、荧和荧1，四页均纳入样本。
            for variant in TRAVELER_VARIANTS:
                for suffix in ("", "1"):
                    subpage = urljoin(SITE, f"{href}/{quote(variant)}{suffix}")
                    pages[subpage] = VoicePage(character, subpage, variant)
        else:
            pages[url] = VoicePage(character, url)

    if not pages:
        raise ValueError("没有找到角色语音入口，页面结构可能已变更")
    return list(pages.values())


def parseVoiceLines(content: Tag) -> list[VoiceLine]:
    """按中文列提取语音，避免重复收录移动端和桌面端的相同条目。"""
    sceneByNode: dict[int, str] = {}
    scene = "角色语音"
    for child in content.find_all(recursive=False):
        if child.name in {"h2", "h3", "h4"}:
            heading = child.select_one(".mw-headline")
            if heading is not None:
                scene = heading.get_text(" ", strip=True)
                if scene == "语音":
                    scene = "角色语音"
        else:
            sceneByNode[id(child)] = scene

    for tabs in content.select(".resp-tabs"):
        labels = tabs.select(":scope > ul > li")
        panels = tabs.select(":scope > .resp-tabs-container > .resp-tab-content")
        sceneByNode.update(
            (id(panel), label.get_text(" ", strip=True))
            for label, panel in zip(labels, panels)
        )

    lines: dict[tuple[str, str, tuple[str, ...], str], VoiceLine] = {}
    mobileKeys = set()
    for table in content.select("table.wikitable"):
        rows = table.select(":scope > tbody > tr, :scope > tr")
        for header, audioRow in zip(rows, rows[1:]):
            labels = [
                cell.get_text(strip=True)
                for cell in header.find_all("th", recursive=False)
            ]
            cells = audioRow.find_all("td", recursive=False)
            if "中" not in labels or len(cells) != len(labels):
                continue
            titleRow = rows[0].find("th", recursive=False)
            if titleRow is None or rows[0] is header:
                continue
            topic = titleRow.get_text(" ", strip=True)
            scene = getScene(table, sceneByNode)
            transcript = getText(table.select_one(".voice_text_chs_m, .voice_text_chs"))
            urls = getAudioUrls(cells[labels.index("中")])
            if topic and (transcript or urls):
                lines[(scene, topic, urls, transcript)] = VoiceLine(
                    topic, scene, transcript, urls
                )
                mobileKeys.add((scene, topic))

    for transcriptNode in content.select(".voice_text_chs"):
        container = transcriptNode.parent
        if container is None or container.parent is None:
            continue
        cells = container.parent.find_all("div", recursive=False)
        if len(cells) != 6 or cells[-1] is not container:
            continue
        topic = cells[0].get_text(" ", strip=True)
        scene = getScene(transcriptNode, sceneByNode)
        if not topic or (scene, topic) in mobileKeys:
            continue
        transcript = getText(transcriptNode)
        urls = getAudioUrls(cells[1])
        if transcript or urls:
            lines[(scene, topic, urls, transcript)] = VoiceLine(
                topic, scene, transcript, urls
            )

    if not lines:
        raise ValueError("没有识别到中文语音条目，页面可能尚未收录或结构有变化")
    return list(lines.values())


def annotateSpeakers(
    page: VoicePage, line: VoiceLine
) -> tuple[str, list[DialogueTurn]]:
    """按台词前缀标注说话人，在文件内保留多人的逐轮对话。"""
    aliases = {page.character: page.character}
    if page.travelerVariant:
        aliases.update(
            {TRAVELER: page.travelerVariant, page.travelerVariant: page.travelerVariant}
        )
        aliases.update({"旅人": page.travelerVariant, "派蒙": "派蒙"})
    elif page.character == "菲谢尔":
        aliases["奥兹"] = "奥兹"

    prefixes = "|".join(re.escape(name) for name in aliases)
    matches = list(re.finditer(rf"(?m)^\s*({prefixes})\s*[：:]\s*", line.transcript))
    if matches:
        turns = []
        firstText = line.transcript[: matches[0].start()].strip()
        if firstText:
            turns.append(DialogueTurn(None, firstText))
        for index, match in enumerate(matches):
            end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(line.transcript)
            )
            text = line.transcript[match.end() : end].strip()
            if text:
                turns.append(DialogueTurn(aliases[match[1]], text))
        return "wiki_dialogue_prefix", turns

    if page.travelerVariant:
        if line.scene in TRAVELER_ACTION_SCENES:
            return "wiki_traveler_action", [
                DialogueTurn(page.travelerVariant, line.transcript)
            ]
        return "unlabeled", [DialogueTurn(None, line.transcript)]
    return "wiki_character_page", [DialogueTurn(page.character, line.transcript)]


def collectVoices(
    outputDir: Path,
    offlinePages: bool,
    metadataOnly: bool,
    savedDir: Path | None = None,
) -> bool:
    """采集所有可访问页面，保留缺项报告并按音频网址去重下载。"""
    cacheDir = outputDir / ".cache" / "pages"
    cacheDir.mkdir(parents=True, exist_ok=True)
    index = loadPage(INDEX_URL, cacheDir, offlinePages, savedDir)
    pages = parseIndex(index)
    records = []
    pageReports = []
    transcriptOnly = 0
    siteBlocked = offlinePages
    for page in pages:
        try:
            content = loadPage(page.url, cacheDir, siteBlocked, savedDir)
            lines = parseVoiceLines(content)
        except (OSError, HTTPException, ValueError) as error:
            if isinstance(error, HTTPError) and error.code in BLOCKED_STATUSES:
                siteBlocked = True
                print(
                    f"BWIKI 返回 HTTP {error.code}，后续页面读取本地缓存。",
                    file=sys.stderr,
                )
            pageReports.append(
                {**asdict(page), "status": "unavailable", "detail": str(error)}
            )
            continue

        audioCount = sum(len(line.audioUrls) for line in lines)
        transcriptCount = sum(not line.audioUrls for line in lines)
        transcriptOnly += transcriptCount
        for line in lines:
            records.extend(makeRecords(page, line))
        pageReports.append(
            {
                **asdict(page),
                "status": "ok" if audioCount else "no_audio",
                "audioRows": audioCount,
                "transcriptOnlyRows": transcriptCount,
            }
        )

    # 先写出标注，音频下载中断时也可以从已缓存的数据继续。
    manifest = outputDir / "voices.jsonl"
    if not manifest.is_file():
        writeRecords(manifest, records)

    urls = dict.fromkeys(record["audioUrl"] for record in records if record["audioUrl"])
    files = [(url, getAudioPath(outputDir, url)) for url in urls]
    audioBlocked = Event()
    localPaths = {}
    errors = {}
    if metadataOnly:
        localPaths = {url: findLocalAudio(path) for url, path in files}
    else:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = executor.map(
                lambda file: downloadAudio(file, audioBlocked), files
            )
            for index, (url, localPath, error) in enumerate(results, 1):
                localPaths[url] = localPath
                if error:
                    errors[url] = error
                if index % 100 == 0 or index == len(files):
                    print(f"已处理 {index}/{len(files)} 个音频文件", flush=True)

    for record in records:
        url = record["audioUrl"]
        localPath = localPaths.get(url)
        if localPath is not None:
            record["audioPath"] = localPath.relative_to(outputDir).as_posix()
            record["audioStatus"] = "downloaded"
        elif url in errors:
            record["audioStatus"] = "failed"
    writeRecords(manifest, records)

    report = {
        "source": INDEX_URL,
        "language": "zh-CN",
        "charactersInIndex": len({page.character for page in pages}),
        "pagesByStatus": dict(Counter(page["status"] for page in pageReports)),
        "pages": pageReports,
        "annotationRows": len(records),
        "transcriptOnlyRows": transcriptOnly,
        "uniqueAudioUrls": len(urls),
        "downloadedFiles": sum(path is not None for path in localPaths.values()),
        "audioAccessBlocked": audioBlocked.is_set(),
        "downloadErrors": errors,
    }
    writeFile(
        outputDir / "coverage.json",
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    print(
        f"共 {len(records)} 条标注，音频已保存 {report['downloadedFiles']}/{len(urls)} 个。"
    )
    print(f"覆盖报告：{outputDir / 'coverage.json'}")
    pagesComplete = all(page["status"] in {"ok", "no_audio"} for page in pageReports)
    audioComplete = metadataOnly or report["downloadedFiles"] == len(urls)
    return pagesComplete and audioComplete


def makeRecords(page: VoicePage, line: VoiceLine) -> Iterable[dict]:
    """生成可复现的标注行，音频未收录时也保留对应台词。"""
    labelSource, turns = annotateSpeakers(page, line)
    speakers = list(dict.fromkeys(turn.speaker for turn in turns if turn.speaker))
    singleSpeaker = len(speakers) == 1 and all(turn.speaker for turn in turns)
    for url in line.audioUrls or (None,):
        recordKey = repr((page.url, line.topic, line.scene, url, line.transcript))
        yield {
            "id": sha256(recordKey.encode()).hexdigest()[:24],
            "character": page.character,
            "language": "zh-CN",
            "travelerVariant": page.travelerVariant,
            "topic": line.topic,
            "scene": line.scene,
            "speaker": speakers[0] if singleSpeaker else None,
            "speakers": speakers,
            "labelSource": labelSource,
            "transcript": line.transcript,
            "dialogueTurns": [asdict(turn) for turn in turns]
            if labelSource == "wiki_dialogue_prefix"
            else [],
            "audioUrl": url,
            "audioPath": None,
            "audioStatus": "pending" if url else "not_provided",
            "sourceUrl": page.url,
        }


def loadPage(
    url: str, cacheDir: Path, offline: bool, savedDir: Path | None = None
) -> Tag:
    """从本地缓存读取或通过普通公开请求获取 Wiki HTML。"""
    title = unquote(urlsplit(url).path).removeprefix("/ys/").replace("/", "_")
    path = cacheDir / (title + ".html")
    localPath = path
    if not path.is_file() and savedDir is not None:
        localPath = savedDir / path.name
        if not localPath.is_file():
            localPath = next(iter(sorted(savedDir.glob(title + " - *.html"))), path)
    if localPath.is_file():
        html = localPath.read_bytes()
    elif offline:
        raise FileNotFoundError(f"页面未缓存：{path.name}")
    else:
        time.sleep(0.8)
        with urlopen(
            Request(url, headers={"User-Agent": USER_AGENT}), timeout=20
        ) as response:
            html = response.read()
    content = BeautifulSoup(html, "html.parser").select_one(PAGE_CONTENT)
    if content is None:
        raise ValueError("未找到 Wiki 页面正文")
    if not path.is_file():
        writeFile(path, html)
    return content


def getScene(node: Tag, sceneByNode: dict[int, str]) -> str:
    """优先使用页面选项卡，并兼容按章节展示的语音。"""
    if id(node) in sceneByNode:
        return sceneByNode[id(node)]
    return next(
        (
            sceneByNode[id(parent)]
            for parent in node.parents
            if id(parent) in sceneByNode
        ),
        "角色语音",
    )


def getText(node: Tag | None) -> str:
    """保留 HTML 换行中承载的说话人轮次。"""
    if node is None:
        return ""
    for lineBreak in node.find_all("br"):
        lineBreak.replace_with("\n")
    for paragraph in node.find_all(["p", "li"]):
        paragraph.insert_after("\n")
    return "\n".join(
        line.strip() for line in node.get_text().splitlines() if line.strip()
    )


def getAudioUrls(cell: Tag) -> tuple[str, ...]:
    """读取该语言格内由页面提供的音频链接。"""
    urls = []
    for player in cell.select(AUDIO_SELECTOR):
        rawUrl = str(player.get("data-src") or player.get("src") or "").strip()
        url = urljoin(SITE, rawUrl)
        parts = urlsplit(url)
        if (
            parts.scheme == "https"
            and Path(parts.path).suffix.lower() in AUDIO_EXTENSIONS
        ):
            urls.append(url)
    return tuple(dict.fromkeys(urls))


def getAudioPath(outputDir: Path, url: str) -> Path:
    """用音频网址的哈希生成与语音标题无关的本地路径。"""
    key = sha256(url.encode()).hexdigest()
    extension = Path(urlsplit(url).path).suffix.lower()
    return outputDir / "audio" / key[:2] / (key + extension)


def downloadAudio(
    file: tuple[str, Path], blocked: Event
) -> tuple[str, Path | None, str | None]:
    """下载单个音频，校验返回内容后原子写入文件。"""
    url, path = file
    try:
        if localPath := findLocalAudio(path):
            return url, localPath, None
        if blocked.is_set():
            return url, None, None
        time.sleep(0.5)
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=25) as response:
            mediaType = response.headers.get_content_type()
            audio = response.read()
        extension = identifyAudio(audio)
        if not extension:
            raise ValueError(f"响应不是音频：{mediaType}")
        localPath = path.with_suffix(extension)
        writeFile(localPath, audio)
    except (OSError, HTTPException, ValueError) as error:
        if isinstance(error, HTTPError) and error.code in BLOCKED_STATUSES:
            blocked.set()
        return url, None, str(error)
    return url, localPath, None


def findLocalAudio(path: Path) -> Path | None:
    """识别缓存的音频容器，将扩展名与实际内容对齐。"""
    for candidate in path.parent.glob(path.stem + ".*"):
        if candidate.suffix not in AUDIO_EXTENSIONS:
            continue
        with candidate.open("rb") as audio:
            extension = identifyAudio(audio.read(16))
        if extension:
            target = candidate.with_suffix(extension)
            if candidate != target:
                candidate.replace(target)
            return target
    return None


def identifyAudio(data: bytes) -> str | None:
    """识别 BWIKI 音频文件头，避免将 Ogg 保存为 MP3。"""
    if len(data) < 16:
        return None
    if data.startswith(b"OggS"):
        return ".ogg"
    if data.startswith(b"ID3") or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return ".mp3"
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return ".wav"
    if data.startswith(b"fLaC"):
        return ".flac"
    if data[4:8] == b"ftyp":
        return ".m4a"
    return None


def writeRecords(path: Path, records: list[dict]) -> None:
    """写入一行一个样本的 UTF-8 JSONL。"""
    writeFile(
        path,
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
    )


def writeFile(path: Path, data: str | bytes) -> None:
    """用同目录临时文件替换目标，避免留下未写完的缓存或音频。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    """读取参数并运行采集，有缺项时返回非零状态。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT, help="输出目录"
    )
    parser.add_argument(
        "--offline-pages", action="store_true", help="只使用已缓存的 Wiki 页面"
    )
    parser.add_argument(
        "--metadata-only", action="store_true", help="只生成标注和覆盖报告"
    )
    parser.add_argument("--saved-pages", type=Path, help="导入浏览器保存的 Wiki HTML")
    args = parser.parse_args()
    if args.saved_pages is not None and not args.saved_pages.is_dir():
        parser.error("--saved-pages 必须是现有目录")
    try:
        complete = collectVoices(
            args.output_dir, args.offline_pages, args.metadata_only, args.saved_pages
        )
    except (OSError, HTTPException, ValueError) as error:
        print(f"采集失败：{error}", file=sys.stderr)
        return 1
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
