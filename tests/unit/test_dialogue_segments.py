"""验证切片用例如何分配角色、保存边界和记录缺项。"""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from configs import alignment_config
from src.application.preprocessing.dialogue_segments import (
    DialogueRecognizer,
    split_traveler_dialogues,
)
from src.domain.acquisition.records import VoiceLine, VoicePage, make_records
from src.domain.preprocessing.dialogue_alignment import AnalyzedDialogue, TimedCharacter
from src.infrastructure.acquisition.raw_voices import FileRawVoiceReader


def test_split_traveler_dialogues_exports_each_speaker_separately(
    tmp_path: Path,
) -> None:
    """固定识别时间线时，每个角色仅获得自己的音频区间。"""
    page = VoicePage("旅行者", "https://example.invalid/traveler", "空")
    names = {"空": "Aether", "派蒙": "Paimon"}
    transcript = "派蒙：味道不错。\n旅行者：我们走吧。"
    line = VoiceLine(
        "相遇", "角色语音", transcript, ("https://example.invalid/clip.wav",)
    )
    (source,) = make_records(page, line, names, set())
    (missing,) = make_records(
        page, VoiceLine("缺音频", "角色语音", transcript, ()), names, set()
    )
    dataset = FileRawVoiceReader(tmp_path)
    audio_file = tmp_path / "audio" / "dialogue.wav"
    audio_file.parent.mkdir()
    audio_file.touch()
    source["audioPath"] = "audio/dialogue.wav"
    dataset.manifest.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in (source, missing)
        ),
        encoding="utf-8",
    )
    first_pcm = b"\x11\x00" * 12_800
    second_pcm = b"\x22\x00" * 12_800
    timeline = [
        TimedCharacter(char, index * 200, (index + 1) * 200)
        for index, char in enumerate("味道不错我们走吧")
    ]
    recognizer = Mock(spec=DialogueRecognizer)
    recognizer.analyze_batch.return_value = [
        AnalyzedDialogue(first_pcm + second_pcm, timeline)
    ]
    writer = Mock(side_effect=["audio/Paimon/one.wav", "audio/Aether/two.wav"])
    settings = replace(
        alignment_config,
        batch_size=2,
        clip_match_threshold=0.7,
        turn_match_threshold=0.8,
        padding_ms=50,
        min_segment_ms=250,
    )

    records, coverage = split_traveler_dialogues(
        dataset, recognizer, writer, settings, notify=lambda _: None
    )

    recognizer.analyze_batch.assert_called_once_with([audio_file.resolve()])
    assert [call.args for call in writer.call_args_list] == [
        ("Paimon", source["id"], 1, first_pcm),
        ("Aether", source["id"], 2, second_pcm),
    ]
    aligned = [row for row in records if row["status"] == "aligned"]
    assert [(row["speakerEn"], row["startMs"], row["endMs"]) for row in aligned] == [
        ("Paimon", 0, 800),
        ("Aether", 800, 1600),
    ]
    assert coverage["segmentsBySpeaker"] == {"Aether": 1, "Paimon": 1}
    assert coverage["reviewReasons"] == {"audio_not_provided": 2}
