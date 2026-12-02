"""组装自研说话人训练、实验记录和本地图表发布。"""

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

from configs import (
    custom_speaker_training_config,
    paths,
    speaker_training_config,
    swanlab_config,
)
from configs.configs import OutputPaths, VoiceDataPaths
from src.domain.common import Fields


def train_custom_speaker(
    notify: Callable[[str], None] | None = None,
    *,
    dataset_dir: Path | None = None,
    outputs_dir: Path | None = None,
    validation_only: bool = False,
    initialize_from: str | None = None,
) -> Fields:
    """按固定数据划分训练自研模型并发布评估产物。

    Args:
        notify: 接收训练进度的通知函数。
        dataset_dir: 可选的语音数据集根目录。
        outputs_dir: 可选的权重和评估产物目录。
        validation_only: 选型期间只评估验证集。
        initialize_from: 可选的同源自研训练运行标识。
    Returns:
        运行标识、校准参数和验证评估。完整训练还返回测试评估。
    """
    from src.application.processing.data_analysis import analyze_samples
    from src.infrastructure.acquisition.voice_cast import read_shared_voice_cast
    from src.infrastructure.processing.analysis_files import read_processed_samples
    from src.infrastructure.training.custom.story_evaluation import validate_run_id
    from src.infrastructure.training.custom.trainer import train_custom
    from src.infrastructure.training.shared.dataset import load_examples
    from src.infrastructure.training.shared.swanlab_tracking import track_training

    config = dict(custom_speaker_training_config)
    augmentation = {
        name: config.pop(name)
        for name in (
            "mix_probability",
            "background_context_probability",
            "snr_min_db",
            "snr_max_db",
            "time_mask_frames",
            "frequency_mask_bands",
            "architecture",
            "cosine_margin",
            "contrastive_weight",
            "contrastive_temperature",
            "same_actor_loss_weight",
            "warmup_epochs",
            "ema_decay",
            "validation_precision",
            "checkpoint_metric",
            "short_window_probability",
            "short_window_min_ms",
            "short_window_max_ms",
            "short_sample_repeats",
            "short_sample_max_ms",
        )
    }
    settings = replace(speaker_training_config, **config)
    if settings.sample_rate_hz != 16_000 or settings.window_seconds != 3:
        raise ValueError("固定对照协议需要 16 kHz、三秒窗口")
    if (
        not 0 <= augmentation["mix_probability"] <= 1
        or not 0 <= augmentation["background_context_probability"] <= 1
        or augmentation["snr_min_db"] > augmentation["snr_max_db"]
    ):
        raise ValueError("背景声混入概率或信噪比配置无效")
    if any(
        type(augmentation[key]) is not int or augmentation[key] < 0
        for key in ("time_mask_frames", "frequency_mask_bands")
    ):
        raise ValueError("遮挡宽度须为非负整数")
    if not (
        0 <= augmentation["cosine_margin"] < 1
        and 0 <= augmentation["ema_decay"] < 1
        and type(augmentation["warmup_epochs"]) is int
        and augmentation["warmup_epochs"] >= 0
    ):
        raise ValueError("自研模型的分类边距、预热或滑动平均配置无效")
    minimum_ms = augmentation["short_window_min_ms"]
    maximum_ms = augmentation["short_window_max_ms"]
    if not (
        0 <= augmentation["short_window_probability"] <= 1
        and type(minimum_ms) is int
        and type(maximum_ms) is int
        and 0 < minimum_ms <= maximum_ms <= settings.window_seconds * 1000
        and minimum_ms * settings.sample_rate_hz >= settings.n_fft * 1000
    ):
        raise ValueError("训练短窗口的概率或时长配置无效")
    if not 0.5 <= augmentation["validation_precision"] < 1:
        raise ValueError("验证集接受准确率须介于 0.5 和 1 之间")
    short_repeats = augmentation["short_sample_repeats"]
    short_sample_maximum = augmentation["short_sample_max_ms"]
    if not (
        type(short_repeats) is int
        and short_repeats >= 1
        and type(short_sample_maximum) is int
        and short_sample_maximum > 0
    ):
        raise ValueError("原始短台词的重复次数或时长配置无效")
    if augmentation["checkpoint_metric"] not in (
        "balanced_macro_f1",
        "clean_accuracy",
        "same_actor_accuracy",
    ):
        raise ValueError("最佳权重的验证指标配置无效")
    if not 0 <= augmentation["same_actor_loss_weight"] <= 1:
        raise ValueError("同演员角色损失权重须在 0 和 1 之间")
    if not (
        0 <= augmentation["contrastive_weight"] <= 1
        and 0 < augmentation["contrastive_temperature"] <= 1
        and (not augmentation["contrastive_weight"] or settings.batch_size >= 2)
    ):
        raise ValueError("对比学习的权重、温度或批量大小无效")
    dataset = VoiceDataPaths((dataset_dir or paths.voice_dataset_dir).resolve())
    outputs = OutputPaths((outputs_dir or paths.outputs_dir).resolve())
    if outputs.root_dir.is_relative_to(dataset.root_dir):
        raise ValueError("训练产物目录必须位于数据集之外")
    weights = outputs.weights_dir / "speaker_custom"
    initial_checkpoint = None
    if initialize_from is not None:
        validate_run_id(initialize_from)
        initial_checkpoint = weights / initialize_from / "best.pt"
    progress = notify if notify is not None else lambda _message: None
    processed = dataset.processed_dir
    rows, fingerprint, excluded = read_processed_samples(processed)
    analyze_samples(rows, fingerprint, excluded)
    splits, labels = load_examples(processed, rows)
    cast = (
        read_shared_voice_cast(dataset.raw_dir / "sources", labels)
        if augmentation["same_actor_loss_weight"]
        or augmentation["checkpoint_metric"] == "same_actor_accuracy"
        else None
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    reports = outputs.reports_dir / "speaker_custom" / run_id
    return train_custom(
        splits,
        labels,
        settings,
        augmentation,
        fingerprint,
        run_id,
        weights / run_id,
        reports,
        partial(
            track_training,
            settings=swanlab_config,
            env_file=paths.env_file,
            notify=progress,
        ),
        progress,
        figures_dir=outputs.figures_dir / "speaker_custom" / run_id,
        validation_only=validation_only,
        initial_checkpoint=initial_checkpoint,
        voice_cast=cast,
    )


def evaluate_custom_speaker(run_id: str, notify: Callable[[str], None]) -> Fields:
    """核对固定基准并在通过全部门槛后发布实时模型。

    Args:
        run_id: 已训练和校准的运行标识。
        notify: 接收评估进度的通知函数。
    Returns:
        固定测试、剧情指标和发布决定。
    """
    import json

    from configs import live_speaker_config
    from src.api.training.model_registry import SpeakerModels
    from src.infrastructure.processing.analysis_files import read_processed_samples
    from src.infrastructure.training.custom.inference import CustomSpeakerScorer
    from src.infrastructure.training.custom.story_evaluation import (
        evaluate_story,
        promotion_checks,
        publish_if_passed,
        validate_run_id,
    )
    from src.infrastructure.training.custom.trainer import (
        CURVE_METRICS,
        evaluate_checkpoint_test,
    )
    from src.infrastructure.training.shared.artifacts import write_json
    from src.infrastructure.training.shared.dataset import load_examples
    from src.infrastructure.training.shared.swanlab_tracking import track_training

    validate_run_id(run_id)
    reports = paths.outputs.reports_dir
    directory = reports / "speaker_custom" / run_id
    weights = paths.outputs.weights_dir / "speaker_custom"
    test_metrics = directory / "test_metrics.json"
    comparison_dir = reports / "speaker_realtime_eval"
    calibration = json.loads((comparison_dir / "camplus_calibrated.json").read_bytes())
    if not test_metrics.is_file():
        validation = json.loads((directory / "validation_metrics.json").read_bytes())
        processed = paths.voice_data.processed_dir
        rows, fingerprint, _ = read_processed_samples(processed)
        if (
            validation["run_id"] != run_id
            or validation["manifest_sha256"] != fingerprint
            or calibration["manifest_sha256"] != fingerprint
        ):
            raise ValueError("验证候选、正式清单与 CAM++ 基线不一致")
        splits, labels = load_examples(processed, rows)
        notify("验证候选已固定，开始干净和混音测试")
        scores = evaluate_checkpoint_test(
            weights / run_id / "best.pt",
            splits["test"],
            labels,
            fingerprint,
            speaker_training_config.device,
        )
        metrics = {**validation, "test": scores}
        write_json(test_metrics, metrics)
    else:
        metrics = json.loads(test_metrics.read_bytes())
    if (
        metrics["run_id"] != run_id
        or metrics["manifest_sha256"] != calibration["manifest_sha256"]
        or any(
            calibration["test"][name]["samples"] != 962 for name in ("clean", "noisy")
        )
    ):
        raise ValueError("自研测试清单与基线指纹、样本数或运行标识不一致")

    scorer = CustomSpeakerScorer(
        weights / run_id / "best.pt", speaker_training_config.device
    )
    if scorer.run_id != run_id:
        raise ValueError("检查点与测试报告的运行标识不一致")
    baseline_scorer = SpeakerModels(paths.outputs).select_cam()
    if baseline_scorer.run_id != calibration["run_id"]:
        raise ValueError("CAM++ 权重与固定基线报告的运行标识不一致")
    notify("正在复测第 2、4、48 集的 46 个固定剧情窗口")
    story, windows, story_baselines = evaluate_story(
        reports / "speaker_story_eval" / "external_story_windows.json",
        scorer,
        live_speaker_config.rms_floor,
        baseline_scorer,
    )
    checks = promotion_checks(metrics, story)
    result = {
        "run_id": run_id,
        "checks": checks,
        "promoted": all(checks.values()),
        "baseline_test": calibration["test"],
        "custom_test": metrics["test"],
        "baseline_story": story_baselines["campp_recorded"],
        "baseline_story_replayed": story_baselines["campp"],
        "custom_story": story,
        "story_windows": windows,
    }
    write_json(directory / "benchmark.json", result)
    publish_if_passed(weights, run_id, checks)

    log_path = directory / "swanlab_steps.json"
    logged = json.loads(log_path.read_bytes())
    if "story/correct" not in logged[-1]["metrics"]:
        scalars = {
            f"{name}/{key}": scores[key]
            for name, scores in (
                ("story", story),
                ("campp_story", story_baselines["campp"]),
            )
            for key in ("correct", "wrong", "rejected")
        }
        if not any("test_clean/accuracy" in row["metrics"] for row in logged):
            scalars.update(
                {
                    f"test_{condition}/{key}": score[key]
                    for condition, score in metrics["test"].items()
                    for key in CURVE_METRICS
                }
            )
        step = logged[-1]["step"] + 1
        metadata = {
            key: metrics[key]
            for key in (
                "architecture",
                "manifest_sha256",
                "settings",
                "augmentation",
                "initialized_from",
                "components",
                "validation_precision",
                "temperature",
                "threshold",
                "frequency_consistency_weight",
                "frequency_probe_strength",
                "same_actor_acceptance",
            )
            if key in metrics
        }
        with track_training(
            run_id,
            directory / "swanlab",
            metadata,
            settings=swanlab_config,
            env_file=paths.env_file,
            notify=notify,
        ) as log:
            if log:
                log(scalars, step)
        write_json(log_path, [*logged, {"step": step, "metrics": scalars}])
    return result
