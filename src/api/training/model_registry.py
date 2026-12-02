"""选择已验收的自研权重或默认 CAM++ 基线。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from configs import live_speaker_config, paths, speaker_training_config
from configs.configs import OutputPaths

if TYPE_CHECKING:
    from src.infrastructure.training.cam.inference import LiveEmbeddingScorer
    from src.infrastructure.training.custom.inference import CustomSpeakerScorer
    from src.infrastructure.training.shared.scoring import SpeakerScorer


class SpeakerModels:
    """按发布状态惰性加载实时和录音预测共用的权重。"""

    def __init__(self, outputs: OutputPaths) -> None:
        """初始化待选模型的产物目录。

        Args:
            outputs: 已发布权重所在的产物目录。
        """
        self._outputs = outputs
        self._cam: LiveEmbeddingScorer | None = None
        self._cam_signature: tuple[int, int] | None = None
        self._custom: CustomSpeakerScorer | None = None

    def select(self, checkpoint: Path | None = None) -> SpeakerScorer:
        """读取指定自研权重，或选择当前已验收的实时模型。"""
        if speaker_training_config.sample_rate_hz != 16_000:
            raise ValueError("CAM++ 和自研模型都需要 16 kHz 音频")
        if checkpoint is not None:
            return self._load_custom(checkpoint)
        return self._promoted_custom() or self.select_cam()

    def _load_custom(self, checkpoint: Path) -> CustomSpeakerScorer:
        from src.infrastructure.training.custom.inference import CustomSpeakerScorer

        return CustomSpeakerScorer(checkpoint, speaker_training_config.device)

    def _promoted_custom(self) -> CustomSpeakerScorer | None:
        directory = self._outputs.weights_dir / "speaker_custom"
        try:
            release = json.loads((directory / "live.json").read_bytes())
        except FileNotFoundError:
            self._custom = None
            return None
        run_id = release.get("run_id") if isinstance(release, dict) else None
        if not isinstance(run_id, str) or not re.fullmatch(
            r"[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}", run_id
        ):
            raise ValueError("自研实时模型发布标记无效")
        if self._custom is None or self._custom.run_id != run_id:
            loaded = self._load_custom(directory / run_id / "best.pt")
            if loaded.run_id != run_id:
                raise ValueError("自研实时模型标识与发布标记不一致")
            self._custom = loaded
        return self._custom

    def select_cam(self) -> LiveEmbeddingScorer:
        """加载评估使用的 CAM++ 基线，或复用已加载的同一权重。

        Returns:
            已校验的 CAM++ 声纹编码器及分类头。
        Raises:
            FileNotFoundError: 基线权重尚未生成。
        """
        from src.infrastructure.training.cam.inference import (
            LIVE_EMBEDDING_HEAD,
            LiveEmbeddingScorer,
            SpeakerEmbeddingEncoder,
        )

        head = self._outputs.weights_dir / LIVE_EMBEDDING_HEAD
        try:
            stat = head.stat()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                "CAM++ 分类头尚未发布，请先运行 train-cam-speaker"
            ) from error
        signature = (stat.st_mtime_ns, stat.st_size)
        if self._cam is None or self._cam_signature != signature:
            settings = live_speaker_config
            encoder = SpeakerEmbeddingEncoder(
                paths.voice_data.models_dir / settings.embedding_model,
                settings.embedding_sha256,
                settings.embedding_threads,
            )
            self._cam = LiveEmbeddingScorer(encoder, head)
            self._cam_signature = signature
        return self._cam
