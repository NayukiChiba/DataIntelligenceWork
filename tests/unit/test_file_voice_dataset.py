"""验证本地数据集的写入锁和音频路径边界。"""

from pathlib import Path

import pytest

from configs import acquisition_config
from src.application.acquisition.contracts import CollectionBusy
from src.infrastructure.acquisition.dataset import FileVoiceDataset


def test_collection_lock_blocks_second_writer_and_releases(tmp_path: Path) -> None:
    """同一数据集只能由一个采集任务写入，释放后可重新采集。"""
    first = FileVoiceDataset(tmp_path, acquisition_config)
    second = FileVoiceDataset(tmp_path, acquisition_config)

    with first.collection_lock():
        with pytest.raises(CollectionBusy):
            with second.collection_lock():
                pytest.fail("第二个任务不应取得同一个数据集的锁")

    with second.collection_lock():
        assert first.sources_dir == second.sources_dir


def test_resolve_audio_rejects_path_outside_audio_directory(tmp_path: Path) -> None:
    """即使文件存在，标注也只能引用数据集音频目录内的文件。"""
    dataset = FileVoiceDataset(tmp_path, acquisition_config)
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"outside")
    inside = tmp_path / "audio" / "clip.wav"
    inside.parent.mkdir()
    inside.write_bytes(b"inside")

    assert dataset.resolve_audio("audio/clip.wav") == inside.resolve()
    with pytest.raises(FileNotFoundError):
        dataset.resolve_audio("audio/../outside.wav")
