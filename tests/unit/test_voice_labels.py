"""验证逐轮说话人识别、目录归档和训练资格。"""

from src.domain.acquisition.labeling import apply_audio_metadata, build_audio_layout
from src.domain.acquisition.records import (
    VoiceLine,
    VoicePage,
    make_records,
    observe_dialogue_speakers,
)
from src.domain.acquisition.voice_models import AudioAsset

CHARACTER_NAMES = {"空": "Aether", "派蒙": "Paimon", "伊法": "Ifa", "咔库库": "Cacucu"}
SOURCE_URL = "https://example.invalid/character"
AUDIO_URL = "https://example.invalid/clip.wav"


def test_traveler_dialogue_keeps_turn_order_and_speaker_labels() -> None:
    """旅行者别称归到对应版本，派蒙保留独立标签。"""
    page = VoicePage("旅行者", SOURCE_URL, "空")
    line = VoiceLine(
        "相遇", "角色语音", "●派蒙：吃饭了吗？\n●旅人：吃过了。", (AUDIO_URL,)
    )

    (record,) = make_records(page, line, CHARACTER_NAMES, set())

    assert record["recordingMode"] == "mixed"
    assert record["speakerEn"] is None
    assert record["speakersEn"] == ["Paimon", "Aether"]
    assert [turn["text"] for turn in record["dialogueTurns"]] == [
        "吃饭了吗？",
        "吃过了。",
    ]
    assert [turn["turnIndex"] for turn in record["dialogueTurns"]] == [1, 2]
    assert all(turn["startMs"] is None for turn in record["dialogueTurns"])
    assert build_audio_layout([record]) == {AUDIO_URL: ("_dialogues", "Aether__Paimon")}


def test_repeated_dialogue_prefix_discovers_unknown_speaker() -> None:
    """反复与词条角色同场的说话人可从台词前缀发现。"""
    page = VoicePage("伊法", SOURCE_URL)
    lines = [
        VoiceLine("遇见", "角色语音", "伊法：你好。\n伙伴：你好。", ()),
        VoiceLine("出发", "角色语音", "伙伴：出发吧。\n伊法：好。", ()),
        VoiceLine("提醒", "角色语音", "旁注：这句是说明。\n伊法：走吧。", ()),
    ]

    speakers = observe_dialogue_speakers(page, lines)
    (record,) = make_records(page, lines[1], CHARACTER_NAMES, speakers)

    assert speakers == {"伙伴"}
    assert record["speakers"] == ["伙伴", "伊法"]
    assert record["speakersEn"] == [None, "Ifa"]
    assert record["audioStatus"] == "not_provided"


def test_single_speaker_audio_is_eligible_for_training() -> None:
    """带完整元数据的单人录音按英文名归档。"""
    page = VoicePage("伊法", SOURCE_URL)
    line = VoiceLine("招呼", "角色语音", "咔库库：早上好。", (AUDIO_URL,))
    (record,) = make_records(page, line, CHARACTER_NAMES, set())
    asset = AudioAsset(
        "audio/Cacucu/clip.wav", "fingerprint", 200, "wav", 900, 16_000, 1
    )

    apply_audio_metadata([record], {AUDIO_URL: asset}, {})

    assert build_audio_layout([record]) == {AUDIO_URL: ("Cacucu",)}
    assert record["training"] == {
        "eligible": True,
        "speaker": "Cacucu",
        "groupId": "fingerprint",
        "exclusionReason": None,
    }


def test_same_recording_with_conflicting_labels_is_excluded() -> None:
    """同一音频指纹关联两个不同说话人时，两条记录都排除。"""
    other_url = "https://example.invalid/other.wav"
    page = VoicePage("伊法", SOURCE_URL)
    (first,) = make_records(
        page,
        VoiceLine("初见", "角色语音", "伊法：早上好。", (AUDIO_URL,)),
        CHARACTER_NAMES,
        set(),
    )
    (second,) = make_records(
        page,
        VoiceLine("午安", "角色语音", "咔库库：午安。", (other_url,)),
        CHARACTER_NAMES,
        set(),
    )
    assets = {
        AUDIO_URL: AudioAsset(
            "audio/Ifa/clip.wav", "shared", 200, "wav", 900, 16_000, 1
        ),
        other_url: AudioAsset(
            "audio/Cacucu/other.wav", "shared", 200, "wav", 900, 16_000, 1
        ),
    }

    apply_audio_metadata([first, second], assets, {})

    for record in (first, second):
        assert record["training"]["eligible"] is False
        assert record["training"]["exclusionReason"] == "conflicting_speaker_labels"
