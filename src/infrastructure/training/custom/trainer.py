"""训练与评估随机初始化的自研角色识别模型。"""

import os
import wave
from collections.abc import Callable
from dataclasses import asdict
from itertools import batched
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from configs.configs import SpeakerTrainingConfig
from src.application.training.tracking import TrainingTracker
from src.domain.common import Fields
from src.domain.training.speaker_evaluation import speaker_metrics
from src.infrastructure.training.custom.model import (
    CUSTOM_ARCHITECTURE,
    CustomSpeaker,
)
from src.infrastructure.training.shared.artifacts import (
    MODEL_VERSION,
    save_checkpoint,
    write_json,
)
from src.infrastructure.training.shared.audio import (
    LogMelFrontend,
    pad_window,
    read_window,
    validate_wave,
)
from src.infrastructure.training.shared.benchmark_audio import (
    make_benchmark_background,
    mix_benchmark_background,
)
from src.infrastructure.training.shared.dataset import SpeakerExample
from src.infrastructure.training.shared.device import AudioWindow, select_device

CURVE_METRICS = ("loss", "accuracy", "macro_f1", "coverage")


def make_background_bank(size: int, rate: int, seed: int) -> np.ndarray:
    """生成仅供训练使用的合成音色库。"""
    rng = np.random.default_rng(seed)
    time = np.arange(size, dtype=np.float32) / rate
    bank = []
    for _ in range(32):
        tones = sum(
            np.sin(2 * np.pi * frequency * time + phase)
            for frequency, phase in zip(
                rng.uniform(80, 760, 6), rng.uniform(0, 2 * np.pi, 6), strict=True
            )
        )
        sound = tones * (0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(0.3, 5) * time))
        sound += rng.standard_normal(size) * rng.uniform(0.1, 1.0)
        bank.append(sound / np.sqrt(np.mean(sound * sound)))
    return np.asarray(bank, dtype=np.float32)


def mix_training_window(
    window: AudioWindow, bank: np.ndarray, random: Random, augmentation: Fields
) -> AudioWindow:
    """按固定随机源混入指定信噪比的背景，只处理有效采样点。"""
    if random.random() >= augmentation["mix_probability"]:
        return window
    audio, length = window
    signal = audio[:length].numpy()
    background = bank[random.randrange(len(bank))]
    offset = random.randrange(len(background) - length + 1)
    noise = background[offset : offset + length]
    snr = random.uniform(augmentation["snr_min_db"], augmentation["snr_max_db"])
    level = np.sqrt(np.mean(signal * signal) / np.mean(noise * noise)) * 10 ** (
        -snr / 20
    )
    mixed = signal + noise * level
    audio[:length] = torch.from_numpy(
        mixed * min(1.0, 0.98 / max(float(np.abs(mixed).max()), 1e-9))
    )
    return audio, length


def mask_training_features(
    features: torch.Tensor,
    frames: torch.Tensor,
    time_width: int,
    frequency_width: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """应用可复现的时间与频带遮挡，保留每段至少一个时间帧。"""
    device = features.device
    count, _, bands, length = features.shape
    time = torch.arange(length, device=device)[None, :]
    width = torch.randint(time_width + 1, (count,), generator=generator, device=device)
    width = torch.minimum(width, frames - 1)
    start = (
        torch.rand(count, generator=generator, device=device) * (frames - width + 1)
    ).long()
    time_mask = (time >= start[:, None]) & (time < (start + width)[:, None])
    frequency = torch.arange(bands, device=device)[None, :]
    width = torch.randint(
        frequency_width + 1, (count,), generator=generator, device=device
    )
    width = width.clamp(max=bands - 1)
    start = (
        torch.rand(count, generator=generator, device=device) * (bands - width + 1)
    ).long()
    band_mask = (frequency >= start[:, None]) & (frequency < (start + width)[:, None])
    return features.masked_fill(
        time_mask[:, None, None, :] | band_mask[:, None, :, None], 0
    )


def _features(
    frontend: LogMelFrontend, windows: list[AudioWindow], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    audio, lengths = zip(*windows, strict=True)
    return frontend(torch.stack(audio).to(device), torch.tensor(lengths, device=device))


@torch.inference_mode()
def _evaluation_features(
    examples: list[SpeakerExample],
    frontend: LogMelFrontend,
    settings: SpeakerTrainingConfig,
    device: torch.device,
) -> tuple[dict[str, list[tuple[torch.Tensor, torch.Tensor]]], torch.Tensor]:
    """为固定划分生成首三秒频谱，混音沿用基线配方。"""
    size = settings.sample_rate_hz * settings.window_seconds
    background = make_benchmark_background()
    result: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
        "clean": [],
        "mixed": [],
    }
    for batch in batched(enumerate(examples), settings.batch_size):
        clean = []
        mixed = []
        for index, example in batch:
            with wave.open(str(example.audio_path), "rb") as wav:
                validate_wave(wav, example.audio_path, settings.sample_rate_hz)
                window, length = pad_window(wav.readframes(size), size)
            clean.append((window, length))
            audio = (
                mix_benchmark_background(window[:length].numpy(), background, index)
                if torch.any(window)
                else window[:length].numpy()
            )
            pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")
            mixed.append(pad_window(pcm.tobytes(), size))
        for condition, windows in (("clean", clean), ("mixed", mixed)):
            features, frames = _features(frontend, windows, device)
            result[condition].append((features.cpu(), frames.cpu()))
    return result, torch.tensor([example.label for example in examples])


def _logits(
    model: CustomSpeaker,
    features: torch.Tensor,
    frames: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    with torch.autocast(
        device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        return model(features, frames).float()


@torch.inference_mode()
def _evaluate(
    model: CustomSpeaker,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    return torch.cat(
        [_logits(model, x.to(device), n.to(device), device).cpu() for x, n in batches]
    )


def _measure(
    logits: torch.Tensor, targets: torch.Tensor, labels: list[str], threshold: float
) -> Fields:
    if not torch.isfinite(logits).all():
        raise RuntimeError("分类分数出现非有限值")
    scores, predictions = logits.softmax(1).max(1)
    confusion = confusion_counts(targets, predictions, len(labels)).reshape(
        len(labels), -1
    )
    accepted = scores >= threshold
    correct = predictions == targets
    metrics = speaker_metrics(
        confusion.tolist(), labels, F.cross_entropy(logits, targets).item()
    )
    metrics.update(
        correct=int(correct.sum()),
        accepted=int(accepted.sum()),
        accepted_correct=int((accepted & correct).sum()),
        coverage=accepted.float().mean().item(),
        accepted_accuracy=correct[accepted].float().mean().item()
        if accepted.any()
        else None,
        confusion=confusion.tolist(),
    )
    return metrics


def calibrate(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float, bool]:
    """按验证 NLL 选温度，再在至少 95% 已接受准确率下最大化覆盖率。"""
    temperature = min(
        (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
        key=lambda candidate: F.cross_entropy(logits / candidate, targets).item(),
    )
    scores, predicted = (logits / temperature).softmax(1).max(1)
    order = scores.argsort(descending=True)
    sorted_scores = scores[order]
    cumulative = (predicted[order] == targets[order]).cumsum(0)
    count = torch.arange(1, len(scores) + 1)
    # 在同分样本的最后一项计算阈值，监控展示口径与运行时的 >= 一致。
    boundaries = torch.cat(
        (sorted_scores[:-1] != sorted_scores[1:], torch.tensor([True]))
    )
    valid = (
        boundaries
        & (sorted_scores >= 0.5)
        & (count >= 30)
        & (cumulative >= 0.95 * count)
    )
    if valid.any():
        return temperature, float(sorted_scores[valid][-1]), True
    return temperature, 1.0, False


def train_custom(
    splits: dict[str, list[SpeakerExample]],
    labels: list[str],
    settings: SpeakerTrainingConfig,
    augmentation: Fields,
    fingerprint: str,
    run_id: str,
    weights_dir: Path,
    report_dir: Path,
    tracker: TrainingTracker,
    notify: Callable[[str], None],
) -> Fields:
    """完成独立自研模型训练并写入逐轮记录与固定测试结果。"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = select_device(settings.device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(settings.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model = CustomSpeaker(settings.n_mels, len(labels)).to(device)
    frontend = LogMelFrontend(settings).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.epochs, eta_min=settings.learning_rate / 30
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    counts = torch.bincount(
        torch.tensor([example.label for example in splits["train"]]),
        minlength=len(labels),
    )
    weights = counts.float().rsqrt().to(device)
    weights /= weights.mean()
    size = settings.sample_rate_hz * settings.window_seconds
    bank = make_background_bank(size, settings.sample_rate_hz, settings.seed)
    history = []
    best_score = -1.0
    best_epoch = 0
    metadata = {
        "architecture": CUSTOM_ARCHITECTURE,
        "schema_version": MODEL_VERSION,
        "settings": asdict(settings),
        "augmentation": augmentation,
        "manifest_sha256": fingerprint,
        "run_id": run_id,
        "device": str(device),
    }
    notify(
        f"{run_id} | {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} | 准备验证集"
    )
    validation, val_targets = _evaluation_features(
        splits["validation"], frontend, settings, device
    )
    with tracker(run_id, report_dir / "swanlab", metadata) as log:
        for epoch in range(1, settings.epochs + 1):
            started = perf_counter()
            random = Random(settings.seed + epoch)
            generator = torch.Generator(device=device).manual_seed(
                settings.seed + 100_000 + epoch
            )
            model.train()
            train_logits = []
            train_targets = []
            for batch in batched(
                random.sample(splits["train"], len(splits["train"])),
                settings.batch_size,
            ):
                windows = [
                    mix_training_window(
                        read_window(
                            ex.audio_path, settings.sample_rate_hz, size, random
                        ),
                        bank,
                        random,
                        augmentation,
                    )
                    for ex in batch
                ]
                features, frames = _features(frontend, windows, device)
                features = mask_training_features(
                    features,
                    frames,
                    augmentation["time_mask_frames"],
                    augmentation["frequency_mask_bands"],
                    generator,
                )
                targets = torch.tensor([ex.label for ex in batch], device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = _logits(model, features, frames, device)
                loss = F.cross_entropy(logits, targets, weight=weights)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_logits.append(logits.detach().cpu())
                train_targets.append(targets.cpu())
            stats = {
                "train": _measure(
                    torch.cat(train_logits), torch.cat(train_targets), labels, 0.5
                )
            }
            for condition, batches in validation.items():
                stats[f"validation_{condition}"] = _measure(
                    _evaluate(model, batches, device), val_targets, labels, 0.5
                )
            score = (
                stats["validation_clean"]["macro_f1"]
                + stats["validation_mixed"]["macro_f1"]
            ) / 2
            metrics = {
                f"{split}/{key}": data[key]
                for split, data in stats.items()
                for key in CURVE_METRICS
            }
            metrics.update(
                learning_rate=optimizer.param_groups[0]["lr"],
                epoch_seconds=round(perf_counter() - started, 3),
            )
            history.append({"step": epoch, "metrics": metrics})
            write_json(report_dir / "history.json", history)
            if score > best_score:
                best_epoch, best_score = epoch, score
                save_checkpoint(
                    weights_dir / "best.pt",
                    {
                        **metadata,
                        "kind": "best",
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "labels": labels,
                    },
                )
            if log:
                log(metrics, epoch)
            scheduler.step()
            notify(
                f"Epoch {epoch:02}/{settings.epochs} | val clean {stats['validation_clean']['accuracy']:.2%} | "
                f"val mixed {stats['validation_mixed']['accuracy']:.2%} | mean F1 {score:.4f} | {metrics['epoch_seconds']:.1f}s",
            )
            if epoch - best_epoch >= settings.patience:
                break

        best = torch.load(
            weights_dir / "best.pt", weights_only=True, map_location="cpu"
        )
        model.load_state_dict(best["model"])
        validation_logits = torch.cat(
            [_evaluate(model, batches, device) for batches in validation.values()]
        )
        temperature, threshold, calibrated = calibrate(
            validation_logits, val_targets.repeat(2)
        )
        del validation
        test, targets = _evaluation_features(splits["test"], frontend, settings, device)
        scores = {
            condition: _measure(
                _evaluate(model, batches, device) / temperature,
                targets,
                labels,
                threshold,
            )
            for condition, batches in test.items()
        }
        result = {
            **metadata,
            "epochs": len(history),
            "best_epoch": best_epoch,
            "temperature": temperature,
            "threshold": threshold,
            "calibrated": calibrated,
            "test": scores,
        }
        save_checkpoint(
            weights_dir / "best.pt",
            {**best, "temperature": temperature, "threshold": threshold},
        )
        write_json(report_dir / "test_metrics.json", result)
        metrics = {
            f"test_{condition}/{key}": score[key]
            for condition, score in scores.items()
            for key in CURVE_METRICS
        }
        write_json(
            report_dir / "swanlab_steps.json",
            [*history, {"step": len(history) + 1, "metrics": metrics}],
        )
        if log:
            log(metrics, len(history) + 1)
    return result


def confusion_counts(
    targets: torch.Tensor, predicted: torch.Tensor, classes: int
) -> torch.Tensor:
    """计算扁平混淆矩阵，真值在行、预测在列。"""
    return torch.bincount(targets * classes + predicted, minlength=classes * classes)
