"""组装自研模型融合、验证校准和图表记录。"""

import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from configs import (
    custom_ensemble_config,
    paths,
    speaker_training_config,
    swanlab_config,
)
from configs.configs import OutputPaths, VoiceDataPaths
from src.domain.common import Fields


def combine_custom_speakers(
    reference_run: str,
    independent_run: str,
    notify: Callable[[str], None] | None = None,
    *,
    dataset_dir: Path | None = None,
    outputs_dir: Path | None = None,
) -> Fields:
    """在验证集选择融合比例和拒识阈值，保存独立候选。

    Args:
        reference_run: 第一份已完成自研权重的运行标识。
        independent_run: 第二份时频权重的运行标识。
        notify: 可选的进度通知函数。
        dataset_dir: 可选的语音数据集位置。
        outputs_dir: 可选的权重、曲线和报告根目录。
    Returns:
        融合运行标识、来源、比例和验证集指标。
    Raises:
        ValueError: 来源相同、运行标识或融合配置无效。
    """
    from src.infrastructure.acquisition.voice_cast import read_shared_voice_cast
    from src.infrastructure.processing.analysis_files import read_processed_samples
    from src.infrastructure.training.custom.ensemble import fit_ensemble
    from src.infrastructure.training.custom.results import write_ensemble_figure
    from src.infrastructure.training.custom.story_evaluation import validate_run_id
    from src.infrastructure.training.shared.artifacts import save_checkpoint, write_json
    from src.infrastructure.training.shared.dataset import load_examples
    from src.infrastructure.training.shared.swanlab_tracking import track_training

    for identifier in (reference_run, independent_run):
        validate_run_id(identifier)
    if reference_run == independent_run:
        raise ValueError("融合需要两个不同的自研运行")
    ratios = custom_ensemble_config["reference_weights"]
    precision = custom_ensemble_config["validation_precision"]
    consistency = custom_ensemble_config["frequency_consistency_weight"]
    strength = custom_ensemble_config["frequency_probe_strength"]
    same_actor_precision = custom_ensemble_config["same_actor_precision"]
    if (
        not isinstance(ratios, tuple)
        or not ratios
        or any(
            type(weight) not in (int, float) or not 0 < weight < 1 for weight in ratios
        )
        or len(set(ratios)) != len(ratios)
        or type(precision) not in (int, float)
        or not 0.5 <= precision < 1
        or type(consistency) not in (int, float)
        or not 0 <= consistency < 1
        or type(strength) not in (int, float)
        or not 0 < strength < 1
        or type(same_actor_precision) not in (int, float)
        or not (same_actor_precision == 0 or 0.5 <= same_actor_precision <= 1)
    ):
        raise ValueError("融合比例或验证目标准确率配置无效")

    dataset = VoiceDataPaths((dataset_dir or paths.voice_dataset_dir).resolve())
    outputs = OutputPaths((outputs_dir or paths.outputs_dir).resolve())
    if outputs.root_dir.is_relative_to(dataset.root_dir):
        raise ValueError("训练产物目录必须位于数据集之外")
    rows, fingerprint, _ = read_processed_samples(dataset.processed_dir)
    splits, labels = load_examples(dataset.processed_dir, rows)
    cast = (
        read_shared_voice_cast(dataset.raw_dir / "sources", labels)
        if same_actor_precision
        else None
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    weights = outputs.weights_dir / "speaker_custom"
    reports = outputs.reports_dir / "speaker_custom" / run_id
    progress = notify if notify is not None else lambda _message: None
    progress(f"{run_id} | 正在比较两份自研权重的验证得分")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    checkpoint, result = fit_ensemble(
        (weights / reference_run / "best.pt", weights / independent_run / "best.pt"),
        splits["validation"],
        labels,
        fingerprint,
        run_id,
        tuple(sorted(ratios)),
        precision,
        speaker_training_config.device,
        frequency_consistency_weight=consistency,
        frequency_probe_strength=strength,
        voice_cast=cast,
        same_actor_precision=same_actor_precision,
    )
    save_checkpoint(weights / run_id / "best.pt", checkpoint)
    write_json(reports / "validation_metrics.json", result)
    samples = len(splits["validation"])
    options = result["validation_options"]
    write_ensemble_figure(
        outputs.figures_dir / "speaker_custom" / run_id / "validation_options.png",
        options,
        samples,
    )
    steps = [
        {
            "step": index,
            "metrics": {
                "reference_weight": option["reference_weight"],
                "validation_clean/accuracy": option["clean_correct"] / samples,
                "validation_mixed/accuracy": option["mixed_correct"] / samples,
            },
        }
        for index, option in enumerate(options, 1)
    ]
    write_json(reports / "swanlab_steps.json", steps)
    with track_training(
        run_id,
        reports / "swanlab",
        {
            key: result[key]
            for key in (
                "architecture",
                "components",
                "manifest_sha256",
                "validation_precision",
                "temperature",
                "threshold",
                "frequency_consistency_weight",
                "frequency_probe_strength",
                "same_actor_acceptance",
            )
            if key in result
        },
        settings=swanlab_config,
        env_file=paths.env_file,
        notify=progress,
    ) as log:
        if log:
            for row in steps:
                log(row["metrics"], row["step"])
    return result
