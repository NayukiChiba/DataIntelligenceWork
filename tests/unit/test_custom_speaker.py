"""验证自研模型的时序掩码、可复现增强和发布门槛。"""

from pathlib import Path
from random import Random

import pytest
import torch

from src.infrastructure.training.custom.augmentation import shorten_training_window
from src.infrastructure.training.custom.contrastive import (
    paired_batches,
    supervised_contrastive_loss,
)
from src.infrastructure.training.custom.model import CustomSpeaker
from src.infrastructure.training.custom.spectral_model import SpectralSpeaker
from src.infrastructure.training.custom.story_evaluation import (
    promotion_checks,
    publish_if_passed,
)
from src.infrastructure.training.custom.trainer import (
    make_background_bank,
    mix_training_window,
)
from src.infrastructure.training.shared.dataset import SpeakerExample


@pytest.mark.parametrize("model_type", [CustomSpeaker, SpectralSpeaker])
def test_custom_model_excludes_padding(model_type: type[torch.nn.Module]) -> None:
    model = model_type(64, 4).eval()
    frames = torch.tensor([13])
    clean = torch.randn(1, 1, 64, 13)
    padded = torch.cat((clean, torch.randn(1, 1, 64, 16) * 10), dim=-1)
    with torch.inference_mode():
        torch.testing.assert_close(
            model(clean, frames), model(padded, frames), rtol=1e-5, atol=1e-6
        )


def test_background_uses_seed_and_leaves_padding() -> None:
    background = make_background_bank(128, 16_000, 42)
    original = torch.cat((torch.ones(96) * 0.1, torch.zeros(32)))
    rules = {"mix_probability": 1.0, "snr_min_db": 3, "snr_max_db": 20}
    first, _ = mix_training_window((original.clone(), 96), background, Random(8), rules)
    second, _ = mix_training_window(
        (original.clone(), 96), background, Random(8), rules
    )
    torch.testing.assert_close(first, second)
    assert not torch.equal(first[:96], original[:96])
    assert torch.equal(first[96:], original[96:])


def test_background_can_extend_beyond_the_short_speech() -> None:
    background = make_background_bank(128, 16_000, 42)
    speech = torch.cat((torch.ones(48) * 0.2, torch.zeros(80)))
    rules = {
        "mix_probability": 1.0,
        "background_context_probability": 1.0,
        "snr_min_db": 12,
        "snr_max_db": 12,
    }
    mixed, length = mix_training_window((speech, 48), background, Random(8), rules)
    assert length == len(mixed) == 128
    assert torch.count_nonzero(mixed) == length
    assert torch.isfinite(mixed).all()


def test_shorten_training_window_keeps_padding_and_seed() -> None:
    original = torch.cat((torch.linspace(0.5, 1, 96), torch.zeros(32)))
    first, length = shorten_training_window(
        (original.clone(), 96), Random(8), 1.0, 28, 64
    )
    second, repeated = shorten_training_window(
        (original.clone(), 96), Random(8), 1.0, 28, 64
    )
    assert 28 <= length == repeated <= 64
    torch.testing.assert_close(first, second)
    assert torch.count_nonzero(first[length:]) == 0
    assert torch.all(first[:length] > 0)
    untouched, size = shorten_training_window((original, 96), Random(8), 0.0, 28, 64)
    assert untouched is original and size == 96


def test_contrastive_pairs_keep_all_samples_and_prefer_matching_roles() -> None:
    examples = [
        SpeakerExample(str(index), Path(str(index)), index // 2, 2200)
        for index in range(6)
    ]
    batches = list(paired_batches(examples, 4, Random(12)))
    assert {example for batch in batches for example in batch} == set(examples)
    assert sum(map(len, batches)) == len(examples)
    assert batches == list(paired_batches(examples, 4, Random(12)))
    assert all(
        batch[index].label == batch[index + 1].label
        for batch in batches
        for index in range(0, len(batch), 2)
    )

    embeddings = torch.tensor(
        [[1.0, 0], [1.0, 0], [-1.0, 0], [-1.0, 0]], requires_grad=True
    )
    aligned = supervised_contrastive_loss(embeddings, torch.tensor([0, 0, 1, 1]), 0.1)
    mixed = supervised_contrastive_loss(embeddings, torch.tensor([0, 1, 0, 1]), 0.1)
    assert 0 <= aligned < mixed
    empty = supervised_contrastive_loss(embeddings, torch.arange(4), 0.1)
    assert empty == 0
    (mixed + empty).backward()
    assert torch.isfinite(embeddings.grad).all()


def test_promotion_requires_all_gates(tmp_path: Path) -> None:
    metrics = {
        "test": {
            "clean": {"samples": 962, "correct": 885},
            "mixed": {"samples": 962, "correct": 814},
        }
    }
    run_id = "20261202T122827Z_758f1434"
    checks = promotion_checks(metrics, {"known": 43, "correct": 29, "wrong": 2})
    assert not publish_if_passed(tmp_path, run_id, checks)
    assert not (tmp_path / "live.json").exists()
    checks = promotion_checks(metrics, {"known": 43, "correct": 29, "wrong": 1})
    assert publish_if_passed(tmp_path, run_id, checks)
    assert run_id in (tmp_path / "live.json").read_text(encoding="utf-8")
