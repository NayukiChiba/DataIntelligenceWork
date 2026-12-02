"""训练与评估随机初始化的自研角色识别模型。"""

import os
import wave
from collections.abc import Callable, Iterator
from dataclasses import asdict
from hashlib import sha256
from itertools import batched
from math import cos, pi
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from configs.configs import SpeakerTrainingConfig
from src.application.training.tracking import TrainingTracker
from src.domain.common import Fields
from src.domain.training.speaker_evaluation import speaker_metrics
from src.infrastructure.acquisition.voice_cast import SharedVoiceCast
from src.infrastructure.training.custom.actor_style import (
    actor_role_mask,
    same_actor_role_loss,
)
from src.infrastructure.training.custom.augmentation import shorten_training_window
from src.infrastructure.training.custom.contrastive import (
    paired_batches,
    supervised_contrastive_loss,
)
from src.infrastructure.training.custom.inference import (
    ENSEMBLE_ARCHITECTURE,
    CustomSpeakerScorer,
)
from src.infrastructure.training.custom.model import build_custom_model
from src.infrastructure.training.custom.results import write_custom_figures
from src.infrastructure.training.custom.spectral_model import (
    COSINE_SCALE,
    SPECTRAL_ARCHITECTURE,
    SpectralSpeaker,
)
from src.infrastructure.training.shared.artifacts import (
    MODEL_VERSION,
    load_checkpoint,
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
FIGURE_UPDATE_INTERVAL = 5


def make_background_bank(size: int, rate: int, seed: int) -> np.ndarray:
    """生成仅供训练使用的合成音色库。"""
    rng = np.random.default_rng(seed)
    time = np.arange(size, dtype=np.float32) / rate
    bank = []
    bins = np.fft.rfftfreq(size, 1 / rate)
    for _ in range(64):
        count = int(rng.integers(3, 12))
        tones = sum(
            np.sin(2 * np.pi * frequency * time + phase)
            for frequency, phase in zip(
                rng.uniform(75, 1800, count),
                rng.uniform(0, 2 * np.pi, count),
                strict=True,
            )
        )
        sound = tones * (0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(0.3, 5) * time))
        noise = np.fft.irfft(
            np.fft.rfft(rng.standard_normal(size))
            / (1 + bins / 100) ** rng.uniform(0, 0.8),
            n=size,
        )
        noise /= np.sqrt(np.mean(noise * noise))
        sound *= rng.uniform(0.0, 1.0)
        sound += noise * rng.uniform(0.06, 1.4)
        bank.append(sound / np.sqrt(np.mean(sound * sound)))
    return np.asarray(bank, dtype=np.float32)


def mix_training_window(
    window: AudioWindow, bank: np.ndarray, random: Random, augmentation: Fields
) -> AudioWindow:
    """为训练窗口加入背景声，模拟短台词在播放窗口中的位置。

    Args:
        window: 原始波形和有效采样点数。命中增强时原地替换波形。
        bank: 已归一化且与固定输入长度一致的背景音色。
        random: 当前轮次的可复现随机源。
        augmentation: 混音概率、信噪比范围和完整背景窗口概率。
    Returns:
        混合后的波形和有效采样点数。
    """
    if random.random() >= augmentation["mix_probability"]:
        return window
    audio, length = window
    signal = audio[:length].numpy()
    background = bank[random.randrange(len(bank))]
    offset = random.randrange(len(background) - length + 1)
    context_probability = augmentation.get("background_context_probability", 0.0)
    with_context = (
        length < len(audio)
        and context_probability
        and random.random() < context_probability
    )
    noise = background if with_context else background[offset : offset + length]
    start = offset if with_context else 0
    overlap = noise[start : start + length]
    snr = random.uniform(augmentation["snr_min_db"], augmentation["snr_max_db"])
    level = np.sqrt(np.mean(signal * signal) / np.mean(overlap * overlap)) * 10 ** (
        -snr / 20
    )
    mixed = noise * level
    mixed[start : start + length] += signal
    audio[: len(mixed)] = torch.from_numpy(
        mixed * min(1.0, 0.98 / max(float(np.abs(mixed).max()), 1e-9))
    )
    return audio, len(mixed)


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


def _evaluation_windows(
    examples: list[SpeakerExample], settings: SpeakerTrainingConfig
) -> Iterator[tuple[list[AudioWindow], list[AudioWindow]]]:
    """逐批读取同一份首三秒干净波形和固定量化混音。"""
    size = settings.sample_rate_hz * settings.window_seconds
    background = make_benchmark_background()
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
        yield clean, mixed


@torch.inference_mode()
def _evaluation_features(
    examples: list[SpeakerExample],
    frontend: LogMelFrontend,
    settings: SpeakerTrainingConfig,
    device: torch.device,
) -> tuple[dict[str, list[tuple[torch.Tensor, torch.Tensor]]], torch.Tensor]:
    """为训练中的逐轮验证生成固定的首三秒频谱。"""
    result: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
        "clean": [],
        "mixed": [],
    }
    for clean, mixed in _evaluation_windows(examples, settings):
        for condition, windows in (("clean", clean), ("mixed", mixed)):
            features, frames = _features(frontend, windows, device)
            result[condition].append((features.cpu(), frames.cpu()))
    return result, torch.tensor([example.label for example in examples])


def score_evaluation_windows(
    scorers: list[CustomSpeakerScorer],
    examples: list[SpeakerExample],
    settings: SpeakerTrainingConfig,
    *,
    frequency_coefficient: float = 0.0,
) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor]:
    """将同一批固定窗口交给每个候选模型评分。

    Args:
        scorers: 验证或测试使用的自研模型。
        examples: 单一固定划分的样本列表。
        settings: 统一的音频格式和批次大小。
        frequency_coefficient: 本次评估使用的频响扰动系数，默认使用原波形。
    Returns:
        每个模型的干净与混音原始得分，以及统一角色索引。
    """
    batches = [{"clean": [], "mixed": []} for _ in scorers]
    for clean, mixed in _evaluation_windows(examples, settings):
        for scorer, scores in zip(scorers, batches, strict=True):
            scores["clean"].append(
                scorer.batch_logits(clean, frequency_coefficient=frequency_coefficient)
            )
            scores["mixed"].append(
                scorer.batch_logits(mixed, frequency_coefficient=frequency_coefficient)
            )
    scores = [
        {name: torch.cat(values) for name, values in data.items()} for data in batches
    ]
    return scores, torch.tensor([example.label for example in examples])


def _logits(
    model: nn.Module,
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
    model: nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    return torch.cat(
        [_logits(model, x.to(device), n.to(device), device).cpu() for x, n in batches]
    )


def _measure(
    logits: torch.Tensor,
    targets: torch.Tensor,
    labels: list[str],
    threshold: float | torch.Tensor,
) -> Fields:
    if not torch.isfinite(logits).all():
        raise RuntimeError("分类分数出现非有限值")
    scores, predictions = logits.softmax(1).max(1)
    confusion = confusion_counts(targets, predictions, len(labels)).reshape(
        len(labels), -1
    )
    minimum = (
        threshold[predictions] if isinstance(threshold, torch.Tensor) else threshold
    )
    accepted = scores >= minimum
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


def calibrate(
    logits: torch.Tensor, targets: torch.Tensor, target_precision: float = 0.95
) -> tuple[float, float, bool]:
    """按验证 NLL 选温度，在目标接受准确率下最大化覆盖率。

    Args:
        logits: 干净和混音验证样本的分类得分。
        targets: 每个验证样本的角色索引。
        target_precision: 验证集中已接受样本的最低准确率。
    Returns:
        温度、接受阈值和是否达到目标准确率。
    """
    temperature = min(
        (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
        key=lambda candidate: F.cross_entropy(logits / candidate, targets).item(),
    )
    scores, predicted = (logits / temperature).softmax(1).max(1)
    threshold, eligible = select_acceptance_threshold(
        scores, predicted == targets, target_precision
    )
    return temperature, threshold, eligible


def select_acceptance_threshold(
    scores: torch.Tensor,
    correct: torch.Tensor,
    target_precision: float,
    *,
    minimum_threshold: float = 0.5,
) -> tuple[float, bool]:
    """在指定队列中选择满足验证准确率的最低接受阈值。

    Args:
        scores: 此队列的已校准最高分类概率。
        correct: 各样本的最高分角色是否正确。
        target_precision: 已接受样本的目标准确率。
        minimum_threshold: 所选阈值应满足的下限。
    Returns:
        阈值和是否同时达到精确率及至少三十条接受记录。
    """
    if len(scores) < 30:
        return 1.0, False
    order = scores.argsort(descending=True)
    sorted_scores = scores[order]
    cumulative = correct[order].cumsum(0)
    count = torch.arange(1, len(scores) + 1, device=scores.device)
    # 在同分样本的最后一项计算阈值，监控展示口径与运行时的 >= 一致。
    boundaries = torch.cat(
        (
            sorted_scores[:-1] != sorted_scores[1:],
            torch.ones_like(sorted_scores[:1], dtype=torch.bool),
        )
    )
    valid = (
        boundaries
        & (sorted_scores >= minimum_threshold)
        & (count >= 30)
        & (cumulative >= target_precision * count)
    )
    if valid.any():
        return float(sorted_scores[valid][-1]), True
    return 1.0, False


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
    *,
    figures_dir: Path,
    validation_only: bool = False,
    initial_checkpoint: Path | None = None,
    voice_cast: SharedVoiceCast | None = None,
) -> Fields:
    """训练自研模型，更新本地图表并保存已校准的最佳轮次。

    Args:
        splits: 固定的训练、验证和测试样本。
        labels: 与样本类别索引一致的角色表。
        settings: 音频格式与优化参数。
        augmentation: 架构、训练策略及随机增强配置。
        fingerprint: 正式样本清单的 SHA-256。
        run_id: 本次训练的运行标识。
        weights_dir: 本次训练的检查点目录。
        report_dir: 本次训练的结构化指标目录。
        tracker: SwanLab 记录器工厂。
        notify: 接收进度文本的回调。
        figures_dir: 本次训练的曲线目录。
        validation_only: 仅用训练集和验证集选出候选权重。
        initial_checkpoint: 可选的同源自研最佳权重，优化器重新初始化。
        voice_cast: 同演员角色分组及原始词条信息。
    Returns:
        最佳轮次、置信度校准与已执行的评估结果。
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = select_device(settings.device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(settings.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    architecture = augmentation["architecture"]
    margin = augmentation["cosine_margin"]
    contrastive_weight = augmentation["contrastive_weight"]
    same_actor_weight = augmentation["same_actor_loss_weight"]
    actor_mask = actor_role_mask(labels, voice_cast).to(device) if voice_cast else None
    if (margin or contrastive_weight) and architecture != SPECTRAL_ARCHITECTURE:
        raise ValueError("余弦边距和对比学习需要带归一化声纹的时频模型")
    model = build_custom_model(architecture, settings.n_mels, len(labels)).to(device)
    if architecture == SPECTRAL_ARCHITECTURE and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    contrastive_model = (
        model if contrastive_weight and isinstance(model, SpectralSpeaker) else None
    )
    initialization = None
    if initial_checkpoint is not None:
        initial = load_checkpoint(initial_checkpoint)
        feature_keys = (
            "sample_rate_hz",
            "window_seconds",
            "n_mels",
            "n_fft",
            "win_length",
            "hop_length",
        )
        if (
            initial["kind"] != "best"
            or initial.get("run_id") != initial_checkpoint.parent.name
            or initial.get("manifest_sha256") != fingerprint
            or initial.get("architecture") != architecture
            or initial["labels"] != labels
            or "temperature" not in initial
            or any(
                initial["settings"][key] != getattr(settings, key)
                for key in feature_keys
            )
        ):
            raise ValueError(
                "初始化权重必须来自同一清单、架构及特征配置的已完成自研训练"
            )
        model.load_state_dict(initial["model"])
        initialization = {
            "run_id": initial["run_id"],
            "epoch": initial["epoch"],
            "sha256": sha256(initial_checkpoint.read_bytes()).hexdigest(),
        }
    frontend = LogMelFrontend(settings).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    warmup = min(augmentation["warmup_epochs"], settings.epochs - 1)

    def learning_rate_factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / (settings.epochs - warmup)
        return 1 / 30 + (29 / 60) * (1 + cos(pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = (
        AveragedModel(
            model,
            multi_avg_fn=get_ema_multi_avg_fn(augmentation["ema_decay"]),
            use_buffers=True,
        )
        if augmentation["ema_decay"]
        else None
    )
    original_training = splits["train"]
    short_repeats = augmentation["short_sample_repeats"] - 1
    short_samples = [
        example
        for example in original_training
        if example.duration_ms <= augmentation["short_sample_max_ms"]
    ]
    training = original_training + short_samples * short_repeats
    counts = torch.bincount(
        torch.tensor([example.label for example in training]),
        minlength=len(labels),
    )
    weights = counts.float().rsqrt().to(device)
    weights /= weights.mean()
    size = settings.sample_rate_hz * settings.window_seconds
    short_min = augmentation["short_window_min_ms"] * settings.sample_rate_hz // 1000
    short_max = augmentation["short_window_max_ms"] * settings.sample_rate_hz // 1000
    bank = make_background_bank(size, settings.sample_rate_hz, settings.seed)
    history = []
    best_score = (-1.0, -1.0)
    best_epoch = 0
    metadata = {
        "architecture": architecture,
        "schema_version": MODEL_VERSION,
        "settings": asdict(settings),
        "augmentation": augmentation,
        "manifest_sha256": fingerprint,
        "run_id": run_id,
        "device": str(device),
        "train_samples": len(original_training),
        "train_windows_per_epoch": len(training),
    }
    if initialization is not None:
        metadata["initialized_from"] = initialization
    if voice_cast is not None:
        metadata["shared_voice_cast"] = voice_cast
    notify(
        f"{run_id} | {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} | 准备验证集"
    )
    validation, val_targets = _evaluation_features(
        splits["validation"], frontend, settings, device
    )
    val_shared = None
    if actor_mask is not None:
        val_shared = (actor_mask.sum(1).cpu() > 1)[val_targets]
        if not val_shared.any():
            raise ValueError("验证集缺少可比较的同演员角色")
        metadata["validation_same_actor_samples"] = int(val_shared.sum())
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
            contrastive_losses = []
            actor_losses = []
            batches = (
                paired_batches(training, settings.batch_size, random)
                if contrastive_model is not None
                else batched(
                    random.sample(training, len(training)), settings.batch_size
                )
            )
            for batch in batches:
                windows = [
                    mix_training_window(
                        shorten_training_window(
                            read_window(
                                ex.audio_path, settings.sample_rate_hz, size, random
                            ),
                            random,
                            augmentation["short_window_probability"],
                            short_min,
                            short_max,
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
                embeddings = None
                with torch.autocast(
                    device.type, dtype=torch.float16, enabled=device.type == "cuda"
                ):
                    if contrastive_model is not None:
                        embeddings = contrastive_model.encode(features, frames)
                        logits = contrastive_model.classify(embeddings).float()
                    else:
                        logits = model(features, frames).float()
                objective = (
                    logits
                    - F.one_hot(targets, num_classes=len(labels))
                    * (margin * COSINE_SCALE)
                    if margin
                    else logits
                )
                loss = F.cross_entropy(objective, targets, weight=weights)
                if actor_mask is not None and same_actor_weight:
                    actor_loss = same_actor_role_loss(objective, targets, actor_mask)
                    loss = loss + same_actor_weight * actor_loss
                    actor_losses.append(actor_loss.detach())
                if embeddings is not None:
                    contrastive_loss = supervised_contrastive_loss(
                        embeddings, targets, augmentation["contrastive_temperature"]
                    )
                    loss = loss + contrastive_weight * contrastive_loss
                    contrastive_losses.append(contrastive_loss.detach())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if ema is not None and epoch > warmup:
                    ema.update_parameters(model)
                train_logits.append(logits.detach().cpu())
                train_targets.append(targets.cpu())
            stats = {
                "train": _measure(
                    torch.cat(train_logits), torch.cat(train_targets), labels, 0.5
                )
            }
            evaluated = ema.module if ema is not None and epoch > warmup else model
            for condition, batches in validation.items():
                logits = _evaluate(evaluated, batches, device)
                condition_stats = _measure(logits, val_targets, labels, 0.5)
                if val_shared is not None:
                    hits = logits.argmax(1) == val_targets
                    condition_stats["same_actor_accuracy"] = (
                        hits[val_shared].float().mean().item()
                    )
                stats[f"validation_{condition}"] = condition_stats
            mean_f1 = (
                stats["validation_clean"]["macro_f1"]
                + stats["validation_mixed"]["macro_f1"]
            ) / 2
            clean_accuracy = stats["validation_clean"]["accuracy"]
            mixed_accuracy = stats["validation_mixed"]["accuracy"]
            selection = augmentation["checkpoint_metric"]
            if selection == "clean_accuracy":
                score = clean_accuracy, mixed_accuracy
            elif selection == "same_actor_accuracy":
                score = (
                    (
                        stats["validation_clean"]["same_actor_accuracy"]
                        + stats["validation_mixed"]["same_actor_accuracy"]
                    )
                    / 2,
                    clean_accuracy,
                )
            else:
                score = mean_f1, clean_accuracy
            metrics = {
                f"{split}/{key}": data[key]
                for split, data in stats.items()
                for key in CURVE_METRICS
            }
            metrics.update(
                learning_rate=optimizer.param_groups[0]["lr"],
                epoch_seconds=round(perf_counter() - started, 3),
            )
            if contrastive_losses:
                metrics["train/contrastive_loss"] = (
                    torch.stack(contrastive_losses).mean().item()
                )
            if actor_losses:
                metrics["train/same_actor_loss"] = (
                    torch.stack(actor_losses).mean().item()
                )
            if val_shared is not None:
                for name in ("validation_clean", "validation_mixed"):
                    metrics[f"{name}/same_actor_accuracy"] = stats[name][
                        "same_actor_accuracy"
                    ]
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
                        "model": evaluated.state_dict(),
                        "labels": labels,
                    },
                )
            if log:
                log(metrics, epoch)
            if epoch == 1 or epoch % FIGURE_UPDATE_INTERVAL == 0:
                write_custom_figures(figures_dir, history, best_epoch)
            scheduler.step()
            notify(
                f"Epoch {epoch:02}/{settings.epochs} | val clean {clean_accuracy:.2%} | "
                f"val mixed {mixed_accuracy:.2%} | mean F1 {mean_f1:.4f} | {metrics['epoch_seconds']:.1f}s",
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
            validation_logits,
            val_targets.repeat(2),
            augmentation["validation_precision"],
        )
        del validation
        result = {
            **metadata,
            "epochs": len(history),
            "best_epoch": best_epoch,
            "temperature": temperature,
            "threshold": threshold,
            "calibrated": calibrated,
            "validation": {
                key: _measure(data / temperature, val_targets, labels, threshold)
                for key, data in zip(
                    ("clean", "mixed"),
                    validation_logits.split(len(val_targets)),
                    strict=True,
                )
            },
        }
        if val_shared is not None:
            for condition, scores in zip(
                result["validation"],
                validation_logits.split(len(val_targets)),
                strict=True,
            ):
                hits = scores.argmax(1) == val_targets
                result["validation"][condition]["same_actor_accuracy"] = (
                    hits[val_shared].float().mean().item()
                )
        save_checkpoint(
            weights_dir / "best.pt",
            {**best, "temperature": temperature, "threshold": threshold},
        )
        write_json(report_dir / "validation_metrics.json", result)
        if len(history) != 1 and len(history) % FIGURE_UPDATE_INTERVAL:
            write_custom_figures(figures_dir, history, best_epoch)
        if validation_only:
            write_json(report_dir / "swanlab_steps.json", history)
            return result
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
        result["test"] = scores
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


def evaluate_checkpoint_test(
    checkpoint_path: Path,
    examples: list[SpeakerExample],
    labels: list[str],
    fingerprint: str,
    requested_device: str,
) -> Fields:
    """对已选定的验证候选执行一次固定测试。"""
    checkpoint = load_checkpoint(checkpoint_path)
    if (
        checkpoint["kind"] != "best"
        or checkpoint["manifest_sha256"] != fingerprint
        or checkpoint["labels"] != labels
    ):
        raise ValueError("待评估检查点与固定数据清单不一致")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    settings = SpeakerTrainingConfig(**checkpoint["settings"])
    if checkpoint["architecture"] == ENSEMBLE_ARCHITECTURE:
        scorer = CustomSpeakerScorer(checkpoint_path, requested_device)
        [scores], targets = score_evaluation_windows([scorer], examples, settings)
        thresholds = torch.tensor([scorer.threshold_for(label) for label in labels])
        return {
            name: _measure(
                logits / checkpoint["temperature"],
                targets,
                labels,
                thresholds,
            )
            for name, logits in scores.items()
        }
    device = select_device(requested_device)
    model = build_custom_model(
        checkpoint["architecture"], settings.n_mels, len(labels)
    ).to(device)
    if checkpoint["architecture"] == SPECTRAL_ARCHITECTURE and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    frontend = LogMelFrontend(settings).to(device)
    batches, targets = _evaluation_features(examples, frontend, settings, device)
    return {
        condition: _measure(
            _evaluate(model, condition_batches, device) / checkpoint["temperature"],
            targets,
            labels,
            checkpoint["threshold"],
        )
        for condition, condition_batches in batches.items()
    }
