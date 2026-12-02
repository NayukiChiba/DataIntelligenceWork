"""原始音频归档和候选资格标注规则。"""

from collections import defaultdict
from collections.abc import Mapping

from src.domain.acquisition.voice_models import AudioAsset, VoiceRecord

UNSORTED_FOLDER = ("_unlabeled",)
DIALOGUE_FOLDER = "_dialogues"


def build_audio_layout(records: list[VoiceRecord]) -> dict[str, tuple[str, ...]]:
    """单人录音按英文名存放，多人录音按参与者组合存放。"""
    folders: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for row in records:
        if not (url := row["audioUrl"]):
            continue
        if row["speakerEn"]:
            folder = (row["speakerEn"],)
        elif row["recordingMode"] == "mixed" and all(row["speakersEn"]):
            folder = (DIALOGUE_FOLDER, "__".join(sorted(row["speakersEn"])))
        else:
            folder = UNSORTED_FOLDER
        folders[url].add(folder)
    return {
        url: next(iter(choices)) if len(choices) == 1 else UNSORTED_FOLDER
        for url, choices in folders.items()
    }


def apply_audio_metadata(
    records: list[VoiceRecord],
    assets: Mapping[str, AudioAsset],
    errors: Mapping[str, str],
) -> None:
    """附加音频与训练字段，识别相同音频的标签冲突。"""
    labels_by_hash: dict[str, set[tuple[str, tuple[str, ...]]]] = defaultdict(set)
    for row in records:
        if asset := assets.get(row["audioUrl"]):
            names = tuple(sorted(name or "" for name in row["speakersEn"]))
            labels_by_hash[asset.sha256].add((row["recordingMode"], names))

    for row in records:
        url = row["audioUrl"]
        asset = assets.get(url)
        if asset is not None:
            row["audioPath"] = asset.path
            row["audioStatus"] = "downloaded"
            row["audioInfo"] = {
                "sha256": asset.sha256,
                "sizeBytes": asset.size_bytes,
                "format": asset.format,
                "durationMs": asset.duration_ms,
                "sampleRateHz": asset.sample_rate_hz,
                "channels": asset.channels,
                "metadataError": asset.metadata_error,
            }
        elif url in errors:
            row["audioStatus"] = "failed"

        conflict = asset is not None and len(labels_by_hash[asset.sha256]) > 1
        reason = training_exclusion(row, asset, conflict)
        row["training"] = {
            "eligible": reason is None,
            "speaker": row["speakerEn"] if reason is None else None,
            "groupId": asset.sha256 if asset else None,
            "exclusionReason": reason,
        }


def training_exclusion(
    row: VoiceRecord, asset: AudioAsset | None, conflict: bool
) -> str | None:
    """说明哪些录音不能直接用作单人训练样本。"""
    if asset is None:
        return "audio_unavailable"
    if conflict:
        return "conflicting_speaker_labels"
    if row["recordingMode"] == "mixed":
        return "mixed_speakers"
    if row["recordingMode"] != "single":
        return "unknown_speaker"
    if not row["speakerEn"]:
        return "missing_english_name"
    if asset.metadata_error or not all(
        (asset.duration_ms, asset.sample_rate_hz, asset.channels)
    ):
        return "invalid_audio_metadata"
    return None
