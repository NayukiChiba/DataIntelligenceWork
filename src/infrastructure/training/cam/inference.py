"""从本地 CAM++ 模型提取声纹，并用已拟合的角色分类头推理。"""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import sherpa_onnx
from numpy.typing import NDArray

from src.infrastructure.training.shared.scoring import best_label

EMBEDDING_HEAD_VERSION = 1
EMBEDDING_SAMPLE_RATE_HZ = 16_000
LIVE_EMBEDDING_HEAD = Path("speaker_live") / "camplus.npz"
type FloatArray = NDArray[np.floating]


class SpeakerEmbeddingEncoder:
    """在 CPU 上提取 L2 归一化的说话人嵌入。

    Attributes:
        sha256: 已校验的 ONNX 模型指纹。
        dimensions: ONNX 提取器的嵌入维度。
    """

    def __init__(
        self, model_path: Path, expected_sha256: str, num_threads: int
    ) -> None:
        """验证预训练模型，并初始化声纹提取器。

        Args:
            model_path: CAM++ ONNX 模型文件。
            expected_sha256: 模型应与配置声明的 SHA-256 一致。
            num_threads: ONNX 推理的 CPU 线程数。
        """
        with model_path.open("rb") as model_file:
            self.sha256 = file_digest(model_file, "sha256").hexdigest()
        if self.sha256 != expected_sha256:
            raise ValueError("CAM++ 权重的 SHA-256 与配置不一致")
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path), num_threads=num_threads, provider="cpu"
        )
        if not config.validate():
            raise ValueError("CAM++ 配置无效")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.dimensions = self._extractor.dim

    def encode(self, waveform: NDArray[np.float32]) -> NDArray[np.float32]:
        """提取单条 16 kHz 音频的归一化说话人向量。"""
        stream = self._extractor.create_stream()
        stream.accept_waveform(EMBEDDING_SAMPLE_RATE_HZ, waveform)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("音频长度不足，无法提取说话人嵌入")
        embedding = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("无法提取有效的说话人嵌入")
        return embedding / norm


class LiveEmbeddingScorer:
    """加载训练样本构造的线性角色分类头。

    Attributes:
        run_id: 分类头对应的运行标识。
        labels: 分类索引对应的角色名。
        threshold: 由验证数据选择的接受阈值。
    """

    def __init__(self, encoder: SpeakerEmbeddingEncoder, head_path: Path) -> None:
        """加载与预训练模型配套的分类权重。

        Args:
            encoder: 已校验的 CAM++ 嵌入提取器。
            head_path: 训练得到的分类头文件。
        """
        with np.load(head_path, allow_pickle=False) as head:
            required = {
                "version",
                "encoder_sha256",
                "run_id",
                "weights",
                "offset",
                "labels",
                "threshold",
            }
            if not required.issubset(head.files):
                raise ValueError("实时分类头缺少必要字段")
            if (
                head["version"].item() != EMBEDDING_HEAD_VERSION
                or head["encoder_sha256"].item() != encoder.sha256
            ):
                raise ValueError("实时分类头与 CAM++ 权重不匹配")
            self.run_id = str(head["run_id"].item())
            self._weights = head["weights"].astype(np.float32)
            self._offset = head["offset"].astype(np.float32)
            self.labels = head["labels"].tolist()
            self.threshold = float(head["threshold"].item())
        if (
            not isinstance(self.labels, list)
            or len(self.labels) < 2
            or not all(isinstance(label, str) and label for label in self.labels)
            or len(set(self.labels)) != len(self.labels)
            or self._weights.shape != (encoder.dimensions, len(self.labels))
            or self._offset.shape != (len(self.labels),)
            or not np.isfinite(self._weights).all()
            or not np.isfinite(self._offset).all()
            or not 0 <= self.threshold <= 1
        ):
            raise ValueError("实时分类头的权重、角色或阈值无效")
        self._encoder = encoder

    def logits(self, pcm: bytes) -> NDArray[np.float32]:
        """为一段音频计算各角色的校准 logits。

        Args:
            pcm: 16 kHz、16 位小端的单声道 PCM。
        Returns:
            与角色索引顺序一致的分类分数。
        """
        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        embedding = self._encoder.encode(waveform)
        return embedding @ self._weights + self._offset

    def score(self, pcm: bytes) -> tuple[str | None, float]:
        """将低于验证阈值的角色预测留待确认。"""
        label, confidence = best_label(self.logits(pcm), self.labels)
        return label if confidence >= self.threshold_for(label) else None, confidence

    def threshold_for(self, label: str, /) -> float:
        """返回 CAM++ 分类头的统一阈值。

        Args:
            label: 模型预测的角色标签。
        Returns:
            所有角色使用的接受阈值。
        """
        return self.threshold
