"""拟合实时角色分类头，并用固定划分评估干净和模拟混音。"""

import io
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.domain.common import Fields
from src.domain.processing.speaker_samples import SPLITS
from src.domain.training.speaker_evaluation import speaker_metrics
from src.infrastructure.common.atomic_file import write_file
from src.infrastructure.training.cam.inference import (
    EMBEDDING_HEAD_VERSION,
    SpeakerEmbeddingEncoder,
)
from src.infrastructure.training.shared.artifacts import write_json
from src.infrastructure.training.shared.benchmark_audio import (
    MIX_SNR_DB,
    make_benchmark_background,
    mix_benchmark_background,
    read_benchmark_window,
)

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
    background = make_benchmark_background()
    for split in SPLITS:
        samples = [row for row in rows if row["split"] == split]
        if not samples or any(row["speaker"] not in positions for row in samples):
            raise ValueError(f"{split} 需要有样本，且角色必须在训练集出现")
        clean = []
        mixed = []
        for index, sample in enumerate(samples):
            audio = read_benchmark_window(processed_dir, sample["audio_path"])
            clean.append(encoder.encode(audio))
            if split != "train":
                mixed.append(
                    encoder.encode(mix_benchmark_background(audio, background, index))
                )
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
