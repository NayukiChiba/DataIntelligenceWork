"""拟合实时角色分类头，并用固定划分评估干净和模拟混音。"""

import io
import wave
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.domain.common import Fields
from src.domain.processing.speaker_samples import SPLITS
from src.domain.training.speaker_evaluation import speaker_metrics
from src.infrastructure.common.atomic_file import write_file
from src.infrastructure.training.live_embedding import (
    EMBEDDING_HEAD_VERSION,
    EMBEDDING_SAMPLE_RATE_HZ,
    SpeakerEmbeddingEncoder,
)
from src.infrastructure.training.speaker_artifacts import write_json

WINDOW_SAMPLES = EMBEDDING_SAMPLE_RATE_HZ * 3
MIX_SNR_DB = 3
VALIDATION_PRECISION = 0.95
MIN_ACCEPTED_VALIDATION = 30


def extract_embeddings(
    processed_dir: Path,
    rows: list[Fields],
    encoder: SpeakerEmbeddingEncoder,
    notify: Callable[[str], None],
) -> tuple[list[str], dict[str, NDArray]]:
    """从已发布的训练、验证和测试清单提取固定长度的声纹。"""
    labels = sorted({row["speaker"] for row in rows if row["split"] == "train"})
    positions = {name: i for i, name in enumerate(labels)}
    result = {}
    background = _make_background()
    for split in SPLITS:
        samples = [row for row in rows if row["split"] == split]
        if not samples or any(row["speaker"] not in positions for row in samples):
            raise ValueError(f"{split} 需要有样本，且角色必须在训练集出现")
        clean = []
        mixed = []
        for index, sample in enumerate(samples):
            audio = _read_window(processed_dir, sample["audio_path"])
            clean.append(encoder.encode(audio))
            if split != "train":
                mixed.append(encoder.encode(_mix_background(audio, background, index)))
            if (index + 1) % 500 == 0 or index + 1 == len(samples):
                notify(f"{split} 声纹提取 {index + 1}/{len(samples)}")
        result[f"{split}_labels"] = np.array([positions[s["speaker"]] for s in samples])
        result[f"{split}_clean"] = np.stack(clean)
        if mixed:
            result[f"{split}_noisy"] = np.stack(mixed)
    return labels, result


def publish_live_head(
    labels: list[str],
    embeddings: dict[str, NDArray],
    encoder_sha256: str,
    manifest_sha256: str,
    head_path: Path,
    report_path: Path,
) -> Fields:
    """从训练集拟合分类头，并按验证结果选型、校准和发布。

    Args:
        labels: 稳定排序的训练角色名。
        embeddings: 各划分的输入嵌入及真值索引。
        encoder_sha256: 已校验的 CAM++ 模型指纹。
        manifest_sha256: 正式样本清单指纹。
        head_path: 实时推理加载的分类头输出路径。
        report_path: 保存验证选择及固定测试指标的路径。
    Returns:
        分类头评估指标和权重运行标识。
    """
    candidates = _fit_candidates(
        embeddings["train_clean"], embeddings["train_labels"], len(labels)
    )
    validation = embeddings["validation_labels"]
    validation_scores = {}
    for name, (weights, offset) in candidates.items():
        validation_scores[name] = {}
        for condition in ("clean", "noisy"):
            metrics = _metrics(
                validation,
                embeddings[f"validation_{condition}"] @ weights + offset,
                labels,
            )
            validation_scores[name][condition] = {
                key: metrics[key] for key in ("accuracy", "macro_f1")
            }
    best = max(
        candidates,
        key=lambda name: sum(
            row["macro_f1"] for row in validation_scores[name].values()
        ),
    )
    weights, offset = candidates[best]
    validation_logits = np.concatenate(
        [
            embeddings[f"validation_{condition}"] @ weights + offset
            for condition in ("clean", "noisy")
        ]
    )
    validation_twice = np.tile(validation, 2)
    scale = min(
        (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0),
        key=lambda value: (
            -np.log(
                _probabilities(validation_logits * value)[
                    np.arange(len(validation_twice)), validation_twice
                ].clip(min=1e-20)
            ).mean()
        ),
    )
    weights = (weights * scale).astype(np.float32)
    offset = (offset * scale).astype(np.float32)
    validation_logits = np.concatenate(
        [
            embeddings[f"validation_{condition}"] @ weights + offset
            for condition in ("clean", "noisy")
        ]
    )
    threshold = _select_threshold(validation_logits, validation_twice)

    # 测试集只在分类头、分数缩放和拒识阈值全部确定后使用。
    test = {
        condition: _metrics(
            embeddings["test_labels"],
            embeddings[f"test_{condition}"] @ weights + offset,
            labels,
            threshold,
        )
        for condition in ("clean", "noisy")
    }
    digest = sha256(weights.tobytes() + offset.tobytes()).hexdigest()
    run_id = f"campp-{manifest_sha256[:8]}-{digest[:8]}"
    report = {
        "run_id": run_id,
        "manifest_sha256": manifest_sha256,
        "encoder_sha256": encoder_sha256,
        "window_seconds": 3,
        "simulated_background_snr_db": MIX_SNR_DB,
        "selected": best,
        "logit_scale": scale,
        "threshold": threshold,
        "validation": validation_scores,
        "validation_accepted": _acceptance(
            validation_twice, validation_logits, threshold
        ),
        "test": test,
    }
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        version=EMBEDDING_HEAD_VERSION,
        run_id=run_id,
        labels=labels,
        weights=weights,
        offset=offset,
        threshold=threshold,
        encoder_sha256=encoder_sha256,
        manifest_sha256=manifest_sha256,
    )
    write_json(report_path, report)
    write_file(head_path, buffer.getvalue())
    return report


def _fit_candidates(
    features: NDArray, classes: NDArray, n_classes: int
) -> dict[str, tuple[NDArray, NDArray]]:
    """用训练嵌入构造余弦原型与带正则的 LDA 分类头。"""
    membership = np.eye(n_classes)[classes]
    centers = membership.T @ features / membership.sum(axis=0)[:, None]
    normalized = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    candidates = {"cosine": (normalized.T, np.zeros(n_classes))}
    residual = features - centers[classes]
    covariance = residual.T @ residual / len(features)
    diagonal = np.eye(len(covariance)) * np.trace(covariance) / len(covariance)
    for ridge in (0.1, 0.5, 1.0, 2.0, 5.0):
        weights = np.linalg.solve(covariance + ridge * diagonal, centers.T)
        bias = -0.5 * (centers * weights.T).sum(axis=1)
        candidates[f"lda_{ridge}"] = (weights, bias)
    return candidates


def _read_window(processed_dir: Path, relative_path: str) -> NDArray[np.float32]:
    """读取首个三秒窗口，短样本使用实际长度。"""
    path = (processed_dir / relative_path).resolve()
    if not path.is_relative_to(processed_dir / "audio"):
        raise ValueError("说话人音频路径越过正式样本目录")
    with wave.open(str(path), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, EMBEDDING_SAMPLE_RATE_HZ):
            raise ValueError(f"实时样本的 WAV 格式无效：{path.name}")
        return (
            np.frombuffer(audio.readframes(WINDOW_SAMPLES), dtype="<i2").astype(
                np.float32
            )
            / 32768
        )


def _make_background() -> NDArray[np.float32]:
    """用固定种子合成有音高、节奏和噪声的背景声。"""
    rng = np.random.default_rng(20261202)
    time = np.arange(WINDOW_SAMPLES, dtype=np.float32) / EMBEDDING_SAMPLE_RATE_HZ
    tones = sum(
        np.sin(2 * np.pi * frequency * time)
        for frequency in (131, 196, 262, 330, 392, 523)
    )
    background = tones * (0.55 + 0.45 * np.sin(2 * np.pi * 1.5 * time))
    background = background + rng.standard_normal(WINDOW_SAMPLES) * 0.12
    return (background / np.sqrt(np.mean(background * background))).astype(np.float32)


def _mix_background(
    audio: NDArray, background: NDArray, index: int
) -> NDArray[np.float32]:
    """在固定信噪比下混入背景，并同步缩放以避免削波。"""
    noise = np.roll(background, index * 199)[: len(audio)]
    mixed = audio + noise * np.sqrt(np.mean(audio * audio)) * (10 ** (-MIX_SNR_DB / 20))
    return (mixed * min(1.0, 0.98 / np.max(np.abs(mixed)))).astype(np.float32)


def _probabilities(logits: NDArray) -> NDArray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def _select_threshold(logits: NDArray, expected: NDArray) -> float:
    """在至少 95% 验证精确率下，保留尽可能多的预测。"""
    probabilities = _probabilities(logits)
    scores = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == expected
    for candidate in np.unique(np.append(scores[scores >= 0.5], 0.5)):
        accepted = scores >= candidate
        if (
            accepted.sum() >= MIN_ACCEPTED_VALIDATION
            and correct[accepted].mean() >= VALIDATION_PRECISION
        ):
            return float(candidate)
    raise ValueError("实时分类头未达到验证集拒识指标，未发布权重")


def _acceptance(expected: NDArray, logits: NDArray, threshold: float) -> Fields:
    probabilities = _probabilities(logits)
    accepted = probabilities.max(axis=1) >= threshold
    correct = probabilities.argmax(axis=1) == expected
    return {
        "accepted": int(accepted.sum()),
        "accepted_correct": int((accepted & correct).sum()),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(correct[accepted].mean())
        if accepted.any()
        else None,
    }


def _metrics(
    expected: NDArray,
    logits: NDArray,
    labels: list[str],
    threshold: float | None = None,
) -> Fields:
    predicted = logits.argmax(axis=1)
    confusion = np.bincount(
        expected * len(labels) + predicted, minlength=len(labels) ** 2
    ).reshape(len(labels), len(labels))
    true_prob = _probabilities(logits)[np.arange(len(expected)), expected]
    result = speaker_metrics(
        confusion.tolist(), labels, float(-np.log(true_prob.clip(min=1e-20)).mean())
    )
    result["confusion"] = confusion.tolist()
    if threshold is not None:
        result.update(_acceptance(expected, logits, threshold))
    return result
