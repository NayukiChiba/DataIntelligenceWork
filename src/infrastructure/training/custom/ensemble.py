"""使用固定验证集组合两个自研时频模型的原始得分。"""

from hashlib import sha256
from pathlib import Path

import torch

from configs.configs import SpeakerTrainingConfig
from src.domain.common import Fields
from src.infrastructure.training.custom.inference import (
    ENSEMBLE_ARCHITECTURE,
    CustomSpeakerScorer,
    scale_by_frequency_consistency,
)
from src.infrastructure.training.custom.spectral_model import SPECTRAL_ARCHITECTURE
from src.infrastructure.training.custom.trainer import (
    _measure,
    calibrate,
    score_evaluation_windows,
)
from src.infrastructure.training.shared.artifacts import MODEL_VERSION, load_checkpoint
from src.infrastructure.training.shared.dataset import SpeakerExample
from src.infrastructure.training.shared.device import select_device


def _blend_conditions(
    members: list[dict[str, torch.Tensor]], weight: float
) -> dict[str, torch.Tensor]:
    """合并相同条件下的两份评分。"""
    reference, independent = members
    return {
        key: weight * value + (1 - weight) * independent[key]
        for key, value in reference.items()
    }


def fit_ensemble(
    source_paths: tuple[Path, Path],
    validation: list[SpeakerExample],
    labels: list[str],
    fingerprint: str,
    run_id: str,
    reference_weights: tuple[float, ...],
    precision: float,
    requested_device: str,
    *,
    frequency_consistency_weight: float,
    frequency_probe_strength: float,
) -> tuple[Fields, Fields]:
    """在验证集选出融合权重，并独立校准置信度。

    Args:
        source_paths: 两次已完成自研训练的最佳权重，首项为参考模型。
        validation: 两份权重共用的正式验证集。
        labels: 与正式清单一致的角色索引表。
        fingerprint: 正式样本清单的 SHA-256。
        run_id: 融合候选的运行标识。
        reference_weights: 参考模型在融合中的候选占比。
        precision: 已接受验证样本的目标准确率。
        requested_device: 验证运行使用的设备。
        frequency_consistency_weight: 扰动不支持原预测时的最大缩放幅度。
        frequency_probe_strength: 生成两种轻微频响变化的幅度。
    Returns:
        可独立加载的融合检查点，以及可序列化的完整验证记录。
    Raises:
        ValueError: 来源权重或正式数据清单不匹配。
    """
    sources = [load_checkpoint(path) for path in source_paths]
    if any(
        source["architecture"] != SPECTRAL_ARCHITECTURE
        or source["labels"] != labels
        or source["manifest_sha256"] != fingerprint
        or source["run_id"] != path.parent.name
        for source, path in zip(sources, source_paths, strict=True)
    ):
        raise ValueError("融合需要同一正式清单上的两份自研时频权重")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    settings = SpeakerTrainingConfig(**sources[0]["settings"])
    scorers = [CustomSpeakerScorer(path, requested_device) for path in source_paths]
    member_scores, targets = score_evaluation_windows(scorers, validation, settings)

    choices = []
    for weight in (0.0, *reference_weights, 1.0):
        scores = _blend_conditions(member_scores, weight)
        choices.append(
            {
                "reference_weight": weight,
                "clean_correct": int((scores["clean"].argmax(1) == targets).sum()),
                "mixed_correct": int((scores["mixed"].argmax(1) == targets).sum()),
            }
        )
    best = max(
        choices[1:-1],
        key=lambda choice: (choice["clean_correct"], choice["mixed_correct"]),
    )
    weight = best["reference_weight"]
    selected = _blend_conditions(member_scores, weight)
    if frequency_consistency_weight:
        views = []
        for coefficient in (-frequency_probe_strength, frequency_probe_strength):
            view_scores, _ = score_evaluation_windows(
                scorers, validation, settings, frequency_coefficient=coefficient
            )
            views.append(_blend_conditions(view_scores, weight))
        selected = {
            name: scale_by_frequency_consistency(
                scores, [view[name] for view in views], frequency_consistency_weight
            )
            for name, scores in selected.items()
        }
    temperature, threshold, calibrated = calibrate(
        torch.cat(tuple(selected.values())), targets.repeat(2), precision
    )
    components = [
        {
            "run_id": source["run_id"],
            "epoch": source["epoch"],
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "n_mels": source["settings"]["n_mels"],
            "weight": ratio,
        }
        for source, path, ratio in zip(
            sources, source_paths, (weight, 1 - weight), strict=True
        )
    ]
    metadata = {
        "schema_version": MODEL_VERSION,
        "architecture": ENSEMBLE_ARCHITECTURE,
        "run_id": run_id,
        "manifest_sha256": fingerprint,
        "settings": sources[0]["settings"],
        "device": str(select_device(requested_device)),
        "components": components,
        "frequency_consistency_weight": frequency_consistency_weight,
        "frequency_probe_strength": frequency_probe_strength,
        "temperature": temperature,
        "threshold": threshold,
    }
    result = {
        **metadata,
        "epochs": 0,
        "calibrated": calibrated,
        "validation_precision": precision,
        "validation_options": choices,
        "validation": {
            key: _measure(logits / temperature, targets, labels, threshold)
            for key, logits in selected.items()
        },
    }
    checkpoint = {
        **metadata,
        "kind": "best",
        "labels": labels,
        "model": {
            "weights": [weight, 1 - weight],
            "frequency_consistency_weight": frequency_consistency_weight,
            "frequency_probe_strength": frequency_probe_strength,
            "members": [
                {name: source[name] for name in ("architecture", "settings", "model")}
                for source in sources
            ],
        },
    }
    return checkpoint, result
