"""语音领域模型、说话人标注及样本标识。"""

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any

LANGUAGE = "zh-CN"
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


type VoiceRecord = dict[str, Any]


@dataclass(frozen=True)
class VoicePage:
    """语音页面以及页面对应的角色和旅行者版本。"""

    character: str
    url: str
    traveler_variant: str | None = None


@dataclass(frozen=True)
class VoiceLine:
    """页面上同一条中文语音条目的标题、台词和音频地址。"""

    topic: str
    scene: str
    transcript: str
    audio_urls: tuple[str, ...]


@dataclass(frozen=True)
class DialogueTurn:
    """一轮对话的说话人和台词，位置由列表顺序表示。"""

    speaker: str | None
    text: str


@dataclass(frozen=True)
class AudioAsset:
    """本地音频及从文件读取的技术信息。"""

    path: str
    sha256: str
    size_bytes: int
    format: str
    duration_ms: int | None
    sample_rate_hz: int | None
    channels: int | None
    metadata_error: str | None = None


def annotate_speakers(
    page: VoicePage, line: VoiceLine
) -> tuple[str, list[DialogueTurn]]:
    """按台词前缀标注说话人，在文件内保留多人的逐轮对话。"""
    aliases = {page.character: page.character}
    if page.traveler_variant:
        aliases.update(
            {
                TRAVELER: page.traveler_variant,
                page.traveler_variant: page.traveler_variant,
            }
        )
        aliases.update({"旅人": page.traveler_variant, "派蒙": "派蒙"})
    elif page.character == "菲谢尔":
        aliases["奥兹"] = "奥兹"

    prefixes = "|".join(re.escape(name) for name in aliases)
    matches = list(re.finditer(rf"(?m)^\s*({prefixes})\s*[：:]\s*", line.transcript))
    if matches:
        turns = []
        first_text = line.transcript[: matches[0].start()].strip()
        if first_text:
            turns.append(DialogueTurn(None, first_text))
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

    if page.traveler_variant:
        if line.scene in TRAVELER_ACTION_SCENES:
            return "wiki_traveler_action", [
                DialogueTurn(page.traveler_variant, line.transcript)
            ]
        return "unlabeled", [DialogueTurn(None, line.transcript)]
    return "wiki_character_page", [DialogueTurn(page.character, line.transcript)]


def make_records(page: VoicePage, line: VoiceLine) -> Iterable[VoiceRecord]:
    """生成可复现的标注行，音频未收录时也保留对应台词。"""
    label_source, turns = annotate_speakers(page, line)
    speakers = list(dict.fromkeys(turn.speaker for turn in turns if turn.speaker))
    single_speaker = len(speakers) == 1 and all(turn.speaker for turn in turns)
    for url in line.audio_urls or (None,):
        record_key = repr((page.url, line.topic, line.scene, url, line.transcript))
        yield {
            "id": sha256(record_key.encode()).hexdigest()[:24],
            "character": page.character,
            "language": LANGUAGE,
            "travelerVariant": page.traveler_variant,
            "topic": line.topic,
            "scene": line.scene,
            "speaker": speakers[0] if single_speaker else None,
            "speakers": speakers,
            "labelSource": label_source,
            "transcript": line.transcript,
            "dialogueTurns": [asdict(turn) for turn in turns]
            if label_source == "wiki_dialogue_prefix"
            else [],
            "audioUrl": url,
            "audioPath": None,
            "audioStatus": "pending" if url else "not_provided",
            "sourceUrl": page.url,
        }
