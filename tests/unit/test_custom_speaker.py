"""验证自研时序掩码、可复现增强和固定剧情验收。"""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.infrastructure.training.custom import story_evaluation
from src.infrastructure.training.custom.actor_style import (
    actor_role_mask,
    same_actor_role_loss,
)
from src.infrastructure.training.custom.augmentation import shorten_training_window
from src.infrastructure.training.custom.contrastive import (
    paired_batches,
    supervised_contrastive_loss,
)
from src.infrastructure.training.custom.inference import scale_by_frequency_consistency
from src.infrastructure.training.custom.model import CustomSpeaker
from src.infrastructure.training.custom.spectral_model import SpectralSpeaker
from src.infrastructure.training.custom.story_evaluation import (
    promotion_checks,
    publish_if_passed,
)
from src.infrastructure.training.custom.trainer import (
    make_background_bank,
    mix_training_window,
    select_acceptance_threshold,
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


def test_frequency_consistency_scales_scores_using_agreement() -> None:
    scores = torch.tensor([[5.0, -2.0], [4.0, 3.0]])
    first_view = scores.clone()
    second_view = torch.tensor([[5.0, -3.0], [3.0, 4.0]])
    scaled = scale_by_frequency_consistency(scores, [first_view, second_view], 0.45)
    torch.testing.assert_close(scaled[0], scores[0])
    torch.testing.assert_close(scaled[1], scores[1] * 0.775)
    assert torch.equal(scaled.argmax(1), scores.argmax(1))


def test_shared_actor_threshold_respects_precision_and_ties() -> None:
    scores = torch.tensor([0.995] * 32 + [0.96] * 2 + [0.90] * 35)
    correct = torch.tensor([True] * 32 + [False] * 2 + [True] * 35)
    threshold, success = select_acceptance_threshold(
        scores, correct, 0.995, minimum_threshold=0.76
    )
    assert success and threshold == pytest.approx(0.995)
    assert select_acceptance_threshold(scores[:12], correct[:12], 0.995) == (1.0, False)


def test_same_actor_loss_only_compares_roles_in_the_same_group() -> None:
    labels = ["Dori", "Mualani", "Paimon"]
    mask = actor_role_mask(labels, {"演员": {"Dori": [1], "Mualani": [2]}})
    scores = torch.tensor([[2.0, 0.0, 100.0], [40.0, 40.0, 0.0]], requires_grad=True)
    loss = same_actor_role_loss(scores, torch.tensor([0, 2]), mask)
    expected = torch.nn.functional.cross_entropy(
        scores.detach()[:1, :2], torch.tensor([0])
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.count_nonzero(scores.grad[1]) == 0


def test_story_replays_identical_pcm_for_baseline_and_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = {"correct": 29, "wrong": 1}
    manifest = tmp_path / "story.json"
    manifest.write_text(
        json.dumps(
            {
                "source_bvid": story_evaluation.STORY_BVID,
                "summary": {"original_volume": {"campp": history}},
                "windows": [
                    {
                        "page": 2,
                        "start_seconds": index * 3,
                        "end_seconds": index * 3 + 3,
                        "truth": "Paimon" if index < 43 else None,
                        "source": "fixture",
                        "campp": {"confidence": 0.5},
                    }
                    for index in range(46)
                ],
            }
        ),
        encoding="utf-8",
    )
    speech = b"\x00\x06" * (48_000 * 43)
    silence = bytes(96_000 * 3)
    monkeypatch.setattr(story_evaluation, "STORY_INTERVALS", ((2, 0, 138),))
    monkeypatch.setattr(story_evaluation, "_story_pcm", lambda *_args: speech + silence)
    monkeypatch.setattr(
        story_evaluation,
        "_public_bilibili_data",
        lambda *_args: {"pages": [{"page": 2, "cid": 1}]},
    )
    candidate_audio: list[bytes] = []
    baseline_audio: list[bytes] = []

    def scorer(received: list[bytes], threshold: float) -> SimpleNamespace:
        def logits(pcm: bytes) -> np.ndarray:
            received.append(pcm)
            return np.array([1.0, 0.0], dtype=np.float32)

        return SimpleNamespace(
            labels=["Paimon", "Lumine"],
            logits=logits,
            threshold=0.5,
            threshold_for=lambda label: threshold if label == "Paimon" else 0.5,
        )

    metrics, windows, baseline = story_evaluation.evaluate_story(
        manifest, scorer(candidate_audio, 0.5), 0.003, scorer(baseline_audio, 0.99)
    )
    assert candidate_audio == baseline_audio and len(candidate_audio) == 46
    assert metrics["correct"] == 43 and metrics["no_dialogue_predictions"] == [None] * 3
    assert baseline["campp"]["rejected"] == 43 and baseline["campp_recorded"] == history
    assert windows[0]["campp_replayed"]["top1"] == "Paimon"
