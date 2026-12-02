"""读取已发布的原始语音清单与本地音频文件。"""

import json
from collections.abc import Iterator
from pathlib import Path

from src.domain.acquisition.voice_models import VoiceRecord

RAW_VOICES_LOCK_NAME = ".collection.lock"


class FileRawVoiceReader:
    """以文件方式访问原始语音的只读适配器。

    Attributes:
        output_dir: 原始语音所在的绝对路径。
        manifest: 已发布的 voices.jsonl 文件路径。
    """

    def __init__(self, raw_dir: Path) -> None:
        """从指定目录读取已准备的原始数据。

        Args:
            raw_dir: 存放标注清单及音频的原始数据目录。
        """
        self.output_dir = raw_dir.resolve()
        self.manifest = self.output_dir / "voices.jsonl"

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
