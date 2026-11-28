"""语音领域模型、说话人标注及样本标识。"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any

LANGUAGE = "zh-CN"
SCHEMA_VERSION = 2
TRAVELER = "旅行者"
TRAVELER_VARIANTS = ("空", "荧")
SPEAKER_PREFIX = re.compile(
    r"(?m)^[ \t]*(?:[\u25cf\u2022][ \t]*)?([\u3400-\u9fff·]{1,16})[ \t]*[：:][ \t]*"
)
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
    """一份可采集的角色配音词条。

    Attributes:
        character: 词条所属角色的中文名。
        url: 公开词条页面的来源地址。
        traveler_variant: 旅行者的空或荧版本，普通角色为 None。
    """

    character: str
    url: str
    traveler_variant: str | None = None


@dataclass(frozen=True)
class VoiceLine:
    """从配音词条提取的一条中文语音。

    Attributes:
        topic: 页面上的配音标题。
        scene: 配音场景，例如元素战技或角色语音。
        transcript: 页面上的中文台词，保留说话人前缀与原文顺序。
        audio_urls: 同一条配音的音频地址，尚未公开音频时为空元组。
    """

    topic: str
    scene: str
    transcript: str
    audio_urls: tuple[str, ...]


@dataclass(frozen=True)
class DialogueTurn:
    """按台词顺序排列的一轮对话。

    Attributes:
        speaker: 说话人的中文名，待核对时为 None。
        text: 这一轮的台词文本，已去除用于标注的说话人前缀。
    """

    speaker: str | None
    text: str


@dataclass(frozen=True)
class AudioAsset:
    """已保存的音频文件和用于训练筛选的元数据。

    Attributes:
        path: 相对于数据集根目录的音频路径。
        sha256: 音频文件内容的 SHA-256 指纹。
        size_bytes: 音频文件的字节数。
        format: 实际容器格式，例如 mp3 或 ogg。
        duration_ms: 音频时长，单位为毫秒，无法获取时为 None。
        sample_rate_hz: 采样率，单位为赫兹，无法获取时为 None。
        channels: 声道数，无法获取时为 None。
        metadata_error: 解析技术元数据时的错误信息，解析成功时为 None。
    """

    path: str
    sha256: str
    size_bytes: int
    format: str
    duration_ms: int | None
    sample_rate_hz: int | None
    channels: int | None
    metadata_error: str | None = None


def observe_dialogue_speakers(page: VoicePage, lines: list[VoiceLine]) -> set[str]:
    """从重复与角色同场的台词前缀发现未收录姓名的说话人。"""
    occurrences: Counter[str] = Counter()
    for line in lines:
        labels = {match[1] for match in SPEAKER_PREFIX.finditer(line.transcript)}
        if page.character in labels:
            occurrences.update(labels - {page.character})
    return {label for label, count in occurrences.items() if count >= 2}


def annotate_speakers(
    page: VoicePage,
    line: VoiceLine,
    character_names: Mapping[str, str],
    observed_speakers: set[str],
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

    matches = [
        match
        for match in SPEAKER_PREFIX.finditer(line.transcript)
        if match[1] in aliases
        or match[1] in character_names
        or match[1] in observed_speakers
    ]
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
                turns.append(DialogueTurn(aliases.get(match[1], match[1]), text))
        return "wiki_dialogue_prefix", turns

    if page.traveler_variant:
        if line.scene in TRAVELER_ACTION_SCENES:
            return "wiki_traveler_action", [
                DialogueTurn(page.traveler_variant, line.transcript)
            ]
        return "unlabeled", [DialogueTurn(None, line.transcript)]
    return "wiki_character_page", [DialogueTurn(page.character, line.transcript)]


def make_records(
    page: VoicePage,
    line: VoiceLine,
    character_names: Mapping[str, str],
    observed_speakers: set[str],
) -> Iterable[VoiceRecord]:
    """生成可复现的标注行，音频未收录时也保留对应台词。"""
    label_source, turns = annotate_speakers(
        page, line, character_names, observed_speakers
    )
    speakers = list(dict.fromkeys(turn.speaker for turn in turns if turn.speaker))
    single_speaker = len(speakers) == 1 and all(turn.speaker for turn in turns)
    speaker = speakers[0] if single_speaker else None
    speakers_en = [character_names.get(name) for name in speakers]
    recording_mode = (
        "single" if single_speaker else "mixed" if len(speakers) > 1 else "unknown"
    )
    dialogue_group_id = None
    if recording_mode == "mixed":
        # 空与荧的同一话题可能复用派蒙台词，分组时保留关联。
        dialogue_key = repr((page.character, line.scene, line.topic))
        dialogue_group_id = sha256(dialogue_key.encode()).hexdigest()[:24]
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
            "dialogueTurns": [
                {
                    **asdict(turn),
                    "speakerEn": character_names.get(turn.speaker)
                    if turn.speaker
                    else None,
                    "turnIndex": index,
                    "startMs": None,
                    "endMs": None,
                }
                for index, turn in enumerate(turns, 1)
            ]
            if label_source == "wiki_dialogue_prefix"
            else [],
            "audioUrl": url,
            "audioPath": None,
            "audioStatus": "pending" if url else "not_provided",
            "sourceUrl": page.url,
            "schemaVersion": SCHEMA_VERSION,
            "characterEn": character_names.get(page.traveler_variant or page.character),
            "travelerVariantEn": character_names.get(page.traveler_variant)
            if page.traveler_variant
            else None,
            "speakerEn": character_names.get(speaker) if speaker else None,
            "speakersEn": speakers_en,
            "recordingMode": recording_mode,
            "dialogueGroupId": dialogue_group_id,
            "audioInfo": None,
            "training": {
                "eligible": False,
                "speaker": None,
                "groupId": None,
                "exclusionReason": "audio_unavailable",
            },
        }
