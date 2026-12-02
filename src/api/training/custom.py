"""组装自研说话人训练、实验记录和本地图表发布。"""

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

from configs import paths, speaker_training_config, swanlab_config
from configs._loader import load_config
from configs.configs import OutputPaths, VoiceDataPaths
from src.domain.common import Fields


def train_custom_speaker(
    notify: Callable[[str], None] | None = None,
    *,
    dataset_dir: Path | None = None,
    outputs_dir: Path | None = None,
) -> Fields:
    """按固定数据划分训练自研模型并发布评估产物。

    Args:
        notify: 接收训练进度的通知函数。
        dataset_dir: 可选的语音数据集根目录。
        outputs_dir: 可选的权重和评估产物目录。
    Returns:
        运行标识、校准参数和测试评估。
    """
    import json

    from src.application.processing.data_analysis import analyze_samples
    from src.infrastructure.processing.analysis_files import read_processed_samples
    from src.infrastructure.training.custom.results import write_custom_figures
    from src.infrastructure.training.custom.trainer import train_custom
    from src.infrastructure.training.shared.dataset import load_examples
    from src.infrastructure.training.shared.swanlab_tracking import track_training

    config = dict(
        load_config(
            "custom_speaker_training.yaml",
            paths=paths,
            env_prefix="DATA_INTELLIGENCE_CUSTOM_SPEAKER_",
        )
    )
    augmentation = {
        name: config.pop(name)
        for name in (
            "mix_probability",
            "snr_min_db",
            "snr_max_db",
            "time_mask_frames",
            "frequency_mask_bands",
        )
    }
    settings = replace(speaker_training_config, **config)
    if settings.sample_rate_hz != 16_000 or settings.window_seconds != 3:
        raise ValueError("固定对照协议需要 16 kHz、三秒窗口")
    if (
        not 0 <= augmentation["mix_probability"] <= 1
        or augmentation["snr_min_db"] > augmentation["snr_max_db"]
    ):
        raise ValueError("背景声混入概率或信噪比配置无效")
    if any(
        type(augmentation[key]) is not int or augmentation[key] < 0
        for key in ("time_mask_frames", "frequency_mask_bands")
    ):
        raise ValueError("遮挡宽度须为非负整数")
    dataset = VoiceDataPaths((dataset_dir or paths.voice_dataset_dir).resolve())
    outputs = OutputPaths((outputs_dir or paths.outputs_dir).resolve())
    if outputs.root_dir.is_relative_to(dataset.root_dir):
        raise ValueError("训练产物目录必须位于数据集之外")
    progress = notify if notify is not None else lambda _message: None
    processed = dataset.processed_dir
    rows, fingerprint, excluded = read_processed_samples(processed)
    analyze_samples(rows, fingerprint, excluded)
    splits, labels = load_examples(processed, rows)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    reports = outputs.reports_dir / "speaker_custom" / run_id
    result = train_custom(
        splits,
        labels,
        settings,
        augmentation,
        fingerprint,
        run_id,
        outputs.weights_dir / "speaker_custom" / run_id,
        reports,
        partial(
            track_training,
            settings=swanlab_config,
            env_file=paths.env_file,
            notify=progress,
        ),
        progress,
    )
    write_custom_figures(
        outputs.figures_dir / "speaker_custom" / run_id,
        json.loads((reports / "history.json").read_bytes()),
        result["best_epoch"],
    )
    return result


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
    from src.infrastructure.training.custom.inference import CustomSpeakerScorer
    from src.infrastructure.training.custom.story_evaluation import (
        evaluate_story,
        promotion_checks,
        publish_if_passed,
        validate_run_id,
    )
    from src.infrastructure.training.shared.artifacts import write_json

    validate_run_id(run_id)
    reports = paths.outputs.reports_dir
    directory = reports / "speaker_custom" / run_id
    weights = paths.outputs.weights_dir / "speaker_custom"
    metrics = json.loads((directory / "test_metrics.json").read_bytes())
    comparison_dir = reports / "speaker_realtime_eval"
    calibration = json.loads((comparison_dir / "camplus_calibrated.json").read_bytes())
    if metrics["manifest_sha256"] != calibration["manifest_sha256"] or any(
        calibration["test"][name]["samples"] != 962 for name in ("clean", "noisy")
    ):
        raise ValueError("自研测试清单与基线指纹或样本数不一致")
    scorer = CustomSpeakerScorer(
        weights / run_id / "best.pt", speaker_training_config.device
    )
    if scorer.run_id != run_id or metrics["run_id"] != run_id:
        raise ValueError("检查点与测试报告的运行标识不一致")
    notify("正在复测第 2、4、48 集的 46 个固定剧情窗口")
    story, windows, story_baselines = evaluate_story(
        reports / "speaker_story_eval" / "external_story_windows.json",
        scorer,
        live_speaker_config.rms_floor,
    )
    checks = promotion_checks(metrics, story)
    result = {
        "run_id": run_id,
        "checks": checks,
        "promoted": all(checks.values()),
        "baseline_test": calibration["test"],
        "custom_test": metrics["test"],
        "baseline_story": story_baselines["campp"],
        "custom_story": story,
        "story_windows": windows,
    }
    write_json(directory / "benchmark.json", result)
    publish_if_passed(weights, run_id, checks)
    return result
