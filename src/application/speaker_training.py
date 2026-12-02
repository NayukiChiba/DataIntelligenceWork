"""用固定训练划分训练说话人网络，并按验证指标选择最佳权重。"""

import os
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import batched
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from filelock import FileLock
from torch.nn import functional as nnf

from configs.configs import OutputPaths, SpeakerTrainingConfig, VoiceDataPaths
from src.application.data_analysis import analyze_samples
from src.application.training_tracking import TrainingTracker
from src.domain.speaker_evaluation import SpeakerTrainingResult, speaker_metrics
from src.domain.speaker_samples import SPLITS
from src.domain.voice_quality import Fields
from src.infrastructure.analysis_files import read_processed_samples
from src.infrastructure.speaker_artifacts import (
    MODEL_VERSION,
    SpeakerRun,
    load_checkpoint,
    mark_completed,
    new_run,
    save_checkpoint,
    save_history,
)
from src.infrastructure.speaker_cnn import SpeakerCnn
from src.infrastructure.speaker_features import (
    LogMelFrontend,
    iter_windows,
    read_window,
)

type AudioWindow = tuple[torch.Tensor, int]


@dataclass(frozen=True)
class SpeakerExample:
    """正式清单中一个可加载的说话人样本。

    Attributes:
        sample_id: 可回查清单的唯一标识。
        audio_path: 解析后的标准化 WAV 路径。
        label: 按英文角色名排序的分类索引。
    """

    sample_id: str
    audio_path: Path
    label: int


def select_device(requested: str) -> torch.device:
    """优先使用 CUDA，并支持调用方选择 CPU。"""
    if requested == "cpu":
        return torch.device("cpu")
    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("配置要求使用 CUDA，但 PyTorch 没有检测到可用 GPU")
    return torch.device("cuda" if available else "cpu")


def train_from_manifest(
    dataset: VoiceDataPaths,
    outputs: OutputPaths,
    settings: SpeakerTrainingConfig,
    resume: Path | None,
    notify: Callable[[str], None],
    tracker: TrainingTracker | None = None,
) -> SpeakerTrainingResult:
    """训练并评估固定划分，在完成验收后发布默认权重。"""
    manifest, fingerprint, excluded = read_processed_samples(dataset.processed_dir)
    analyze_samples(manifest, fingerprint, excluded)
    dataset_splits, labels = load_examples(dataset.processed_dir, manifest)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = select_device(settings.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(settings.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    features = LogMelFrontend(settings).to(device)
    model = SpeakerCnn(settings.n_mels, len(labels)).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.epochs, eta_min=settings.learning_rate / 30
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    training_counts = torch.bincount(
        torch.tensor([item.label for item in dataset_splits["train"]]),
        minlength=len(labels),
    )
    class_weights = training_counts.float().rsqrt().to(device)
    class_weights /= class_weights.mean()
    metadata = {
        "schema_version": MODEL_VERSION,
        "settings": asdict(settings),
        "labels": labels,
        "manifest_sha256": fingerprint,
        "device": device.type,
    }
    state = load_checkpoint(resume) if resume is not None else None
    if state is not None:
        if state.get("kind") != "last" or any(
            state.get(key) != value for key, value in metadata.items()
        ):
            raise ValueError("续训检查点与当前配置、数据、标签或设备不一致")
        run = SpeakerRun(outputs, state["run_id"])
        if resume.resolve() != run.weights / "last.pt":
            raise ValueError("续训请选择该运行目录内的 last.pt")
    else:
        run = new_run(outputs)
    metadata["run_id"] = run.run_id

    run.weights.mkdir(parents=True, exist_ok=True)
    split_sizes = {split: len(examples) for split, examples in dataset_splits.items()}
    tracking_context = (
        tracker(
            run.run_id,
            run.reports / "swanlab",
            {
                "training": metadata["settings"],
                "manifest_sha256": fingerprint,
                "speakers": len(labels),
                "split_samples": split_sizes,
                "device": device.type,
            },
        )
        if tracker
        else nullcontext()
    )
    with (
        FileLock(run.weights / ".training.lock", timeout=0),
        tracking_context as log_metrics,
    ):
        if state is not None:
            # 持锁后重新读取，避免等待期间使用过期的训练状态。
            state = load_checkpoint(resume)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            torch.set_rng_state(state["rng_state"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng_state"], device)
        history = list(state["history"]) if state else []
        best = state["best"] if state else None
        stale = state["stale_epochs"] if state else 0
        start_epoch = state["epoch"] + 1 if state else 1
        device_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        )
        notify(
            f"运行 {run.run_id}，设备 {device_name}，开始轮次 {start_epoch}，"
            f"训练 {len(dataset_splits['train']):,} 条，验证 {len(dataset_splits['validation']):,} 条"
        )
        for epoch in range(start_epoch, settings.epochs + 1):
            if stale >= settings.patience:
                break
            started = perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            training = train_epoch(
                dataset_splits["train"],
                model,
                features,
                optimizer,
                scaler,
                class_weights,
                labels,
                settings,
                device,
                epoch,
            )
            validation, _, _ = evaluate(
                dataset_splits["validation"], model, features, labels, settings, device
            )
            history.append(
                {
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "seconds": round(perf_counter() - started, 3),
                    "train": {
                        key: training[key] for key in ("loss", "accuracy", "macro_f1")
                    },
                    "validation": {
                        key: validation[key] for key in ("loss", "accuracy", "macro_f1")
                    },
                }
            )
            if best is None or validation["macro_f1"] > best["validation_macro_f1"]:
                best = {
                    **metadata,
                    "kind": "best",
                    "epoch": epoch,
                    "validation_macro_f1": validation["macro_f1"],
                    "model": {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    },
                }
                stale = 0
            else:
                stale += 1
            scheduler.step()
            save_checkpoint(
                run.weights / "last.pt",
                {
                    **metadata,
                    "kind": "last",
                    "epoch": epoch,
                    "history": history,
                    "best": best,
                    "stale_epochs": stale,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None,
                },
            )
            if best["epoch"] == epoch:
                save_checkpoint(run.weights / "best.pt", best)
            save_history(run, history)
            if log_metrics is not None:
                log_metrics(
                    {
                        **{
                            f"{split}/{metric}": history[-1][split][metric]
                            for split in ("train", "validation")
                            for metric in ("loss", "accuracy", "macro_f1")
                        },
                        "learning_rate": learning_rate,
                        "epoch_seconds": history[-1]["seconds"],
                    },
                    epoch,
                )
            notify(
                f"Epoch {epoch:02}/{settings.epochs} | "
                f"train loss {training['loss']:.4f}, acc {training['accuracy']:.2%}, F1 {training['macro_f1']:.4f} | "
                f"val loss {validation['loss']:.4f}, acc {validation['accuracy']:.2%}, "
                f"F1 {validation['macro_f1']:.4f} | {history[-1]['seconds']:.1f}s"
            )
        if best is None:
            raise RuntimeError("没有可评估的最佳权重")
        save_checkpoint(run.weights / "best.pt", best)
        save_history(run, history)
        model.load_state_dict(best["model"])
        notify(f"最佳验证轮次 {best['epoch']}，开始固定测试集评估")
        test, confusion, predictions = evaluate(
            dataset_splits["test"], model, features, labels, settings, device
        )
        from src.infrastructure.speaker_results import write_training_results

        report = write_training_results(
            run,
            best,
            history,
            test,
            confusion,
            predictions,
            device_name,
            split_sizes,
        )
        if log_metrics is not None:
            log_metrics(
                {
                    f"test/{metric}": test[metric]
                    for metric in ("loss", "accuracy", "macro_f1", "accepted_fraction")
                },
                len(history) + 1,
            )
        mark_completed(run)
    return SpeakerTrainingResult(
        run.run_id,
        best["epoch"],
        best["validation_macro_f1"],
        test,
        run.weights / "best.pt",
        report,
        run.figures,
    )


def load_examples(
    processed_dir: Path, rows: list[Fields]
) -> tuple[dict[str, list[SpeakerExample]], list[str]]:
    """将三个集合转换为共享标签表的本地 WAV 引用。"""
    labels = sorted({row["speaker"] for row in rows})
    if {row["speaker"] for row in rows if row["split"] == "train"} != set(labels):
        raise ValueError("验证或测试集合含有训练集未覆盖的角色")
    indices = {label: index for index, label in enumerate(labels)}
    splits = {split: [] for split in SPLITS}
    audio_root = processed_dir / "audio"
    for row in rows:
        path = (processed_dir / row["audio_path"]).resolve()
        if not path.is_relative_to(audio_root) or not path.is_file():
            raise ValueError(f"样本音频无法访问：{row['sample_id']}")
        splits[row["split"]].append(
            SpeakerExample(row["sample_id"], path, indices[row["speaker"]])
        )
    if any(not examples for examples in splits.values()):
        raise ValueError("完整训练需要非空的训练、验证和测试集合")
    return splits, labels


def batch_logits(
    model: SpeakerCnn,
    frontend: LogMelFrontend,
    windows: list[AudioWindow],
    device: torch.device,
) -> torch.Tensor:
    """成批提取 Log-Mel，并按有效帧进行计算。"""
    waveforms, lengths = zip(*windows, strict=True)
    audio = torch.stack(waveforms).to(device)
    features, frames = frontend(audio, torch.tensor(lengths, device=device))
    if device.type == "cuda":
        features = features.contiguous(memory_format=torch.channels_last)
    with torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        return model(features, frames).float()


def train_epoch(
    examples: list[SpeakerExample],
    model: SpeakerCnn,
    frontend: LogMelFrontend,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    weights: torch.Tensor,
    labels: list[str],
    settings: SpeakerTrainingConfig,
    device: torch.device,
    epoch: int,
) -> Fields:
    """遍历全部训练样本并累计未加权的可比较分类指标。"""
    model.train()
    random = Random(settings.seed + epoch)
    order = random.sample(examples, len(examples))
    size = settings.sample_rate_hz * settings.window_seconds
    classes = len(labels)
    confusion = torch.zeros(classes * classes, dtype=torch.int64)
    loss_sum = 0.0
    for batch in batched(order, settings.batch_size):
        windows = [
            read_window(example.audio_path, settings.sample_rate_hz, size, random)
            for example in batch
        ]
        targets = torch.tensor([example.label for example in batch], device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = batch_logits(model, frontend, windows, device)
        objective = nnf.cross_entropy(logits, targets, weight=weights)
        scaler.scale(objective).backward()
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            loss_sum += nnf.cross_entropy(logits, targets, reduction="sum").item()
            confusion += confusion_counts(
                targets.cpu(), logits.argmax(1).cpu(), classes
            )
    if not isfinite(loss_sum):
        raise RuntimeError("训练损失出现非有限值")
    return speaker_metrics(
        confusion.reshape(classes, classes).tolist(), labels, loss_sum / len(examples)
    )


@torch.inference_mode()
def evaluate(
    examples: list[SpeakerExample],
    model: SpeakerCnn,
    frontend: LogMelFrontend,
    labels: list[str],
    settings: SpeakerTrainingConfig,
    device: torch.device,
) -> tuple[Fields, list[list[int]], list[Fields]]:
    """先对每条音频聚合窗口 logits，再计算录音级指标。"""
    model.eval()
    classes = len(labels)
    size = settings.sample_rate_hz * settings.window_seconds
    totals = torch.zeros((len(examples), classes))
    counts = torch.zeros(len(examples))

    def all_windows() -> Iterator[tuple[int, AudioWindow]]:
        for index, sample in enumerate(examples):
            for window in iter_windows(
                sample.audio_path, settings.sample_rate_hz, size
            ):
                yield index, window

    for batch in batched(all_windows(), settings.batch_size):
        indices, windows = zip(*batch, strict=True)
        logits = batch_logits(model, frontend, list(windows), device).cpu()
        row_indices = torch.tensor(indices)
        totals.index_add_(0, row_indices, logits)
        counts.index_add_(0, row_indices, torch.ones(len(indices)))
    logits = totals / counts[:, None]
    if not torch.isfinite(logits).all():
        raise RuntimeError("评估 logits 出现非有限值")
    targets = torch.tensor([example.label for example in examples])
    scores, predicted = logits.softmax(1).max(1)
    confusion = (
        confusion_counts(targets, predicted, classes).reshape(classes, classes).tolist()
    )
    metrics = speaker_metrics(
        confusion, labels, nnf.cross_entropy(logits, targets).item()
    )
    metrics["accepted_fraction"] = (
        scores.ge(settings.confidence_threshold).float().mean().item()
    )
    predictions = [
        {
            "sample_id": example.sample_id,
            "expected": labels[example.label],
            "predicted": labels[prediction],
            "confidence": score,
        }
        for example, prediction, score in zip(
            examples, predicted.tolist(), scores.tolist(), strict=True
        )
    ]
    return metrics, confusion, predictions


def confusion_counts(
    targets: torch.Tensor, predicted: torch.Tensor, classes: int
) -> torch.Tensor:
    """计算扁平混淆矩阵，真值在行、预测在列。"""
    return torch.bincount(targets * classes + predicted, minlength=classes * classes)
