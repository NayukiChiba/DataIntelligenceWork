"""定义切分与采集共用的原始语音只读接口。"""

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from src.domain.acquisition.voice_models import VoiceRecord


class RawVoiceReader(Protocol):
    """读取已经发布的语音标注并定位音频。"""

    def read_voices(self) -> Iterable[VoiceRecord]:
        """读取最近一次发布的语音标注。

        Returns:
            可以按清单顺序遍历的标注记录。

        Raises:
            FileNotFoundError: 数据集尚无已保存的标注清单。
        """
        ...

    def resolve_audio(self, audio_path: str) -> Path:
        """检查标注引用的本地音频。

        Args:
            audio_path: 标注中保存的音频路径。

        Returns:
            已存在的本地音频绝对路径。

        Raises:
            FileNotFoundError: 路径越出数据集的音频目录，或对应文件缺失。
        """
        ...
