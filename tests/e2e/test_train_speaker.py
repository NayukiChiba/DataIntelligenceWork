"""在小型隔离清单上验证自研训练、权重调用和基线选择。"""

import json
import math
import struct
import wave
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from configs import speaker_training_config
from src.api.training import custom as custom_api
from src.api.training import ensemble as ensemble_api
from src.api.training import speaker as speaker_api
from src.api.training.model_registry import SpeakerModels


def make_dataset(dataset: Path) -> Path:
    """准备两类角色的独立训练、验证和测试波形。"""
    processed = dataset / "processed"
    examples = []
    for offset, split in enumerate(("train", "validation", "test")):
        for label, base in (("Aether", 220), ("Paimon", 680)):
            sample_id = f"{split}_{label}"
            path = processed / "audio" / label / f"{sample_id}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            samples = [
                round(
                    4500 * math.sin(2 * math.pi * (base + offset * 5) * index / 16000)
                )
                for index in range(16_800)
            ]
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            digest = sha256(path.read_bytes()).hexdigest()
            examples.append(
                {
                    "sample_id": sample_id,
                    "speaker": label,
                    "split": split,
                    "audio_path": path.relative_to(processed).as_posix(),
                    "duration_ms": 1050,
                    "group_id": sample_id,
                    "source_voice_id": sample_id,
                    "source_sha256": digest,
                    "audio_sha256": digest,
                    "turn_index": None,
                    "dialogue_group_id": None,
                }
            )
    manifest = "".join(json.dumps(row) + "\n" for row in examples).encode()
    (processed / "samples.jsonl").write_bytes(manifest)
    (processed / "summary.json").write_text(
        json.dumps({"manifest_sha256": sha256(manifest).hexdigest()}),
        encoding="utf-8",
    )
    return processed / "audio" / "Paimon" / "test_Paimon.wav"


@pytest.mark.parametrize("validation_only", [False, True])
def test_custom_training_and_recording_use_separate_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, validation_only: bool
) -> None:
    """验证小型训练、显式调用自研权重及缺少 CAM++ 的行为。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    pytest.importorskip("matplotlib")
    pytest.importorskip("imageio_ffmpeg")
    recorded_steps = []

    @contextmanager
    def record_metrics(run_id, log_dir, metadata, **settings):
        def log(metrics, step):
            recorded_steps.append((run_id, step, metrics))

        yield log

    monkeypatch.setattr(
        "src.infrastructure.training.shared.swanlab_tracking.track_training",
        record_metrics,
    )
    monkeypatch.setattr(
        custom_api,
        "speaker_training_config",
        replace(speaker_training_config, device="cpu"),
    )
    monkeypatch.setattr(
        custom_api,
        "custom_speaker_training_config",
        {**custom_api.custom_speaker_training_config, "batch_size": 2, "epochs": 2},
    )
    dataset, outputs = tmp_path / "dataset", tmp_path / "outputs"
    audio = make_dataset(dataset)
    result = custom_api.train_custom_speaker(
        dataset_dir=dataset, outputs_dir=outputs, validation_only=validation_only
    )
    run_id = result["run_id"]
    checkpoint = outputs / "weights" / "speaker_custom" / run_id / "best.pt"
    assert checkpoint.is_file()
    report_dir = outputs / "reports" / "speaker_custom" / run_id
    if validation_only:
        assert not (report_dir / "test_metrics.json").exists()
        assert [step for _, step, _ in recorded_steps] == [1, 2]
        monkeypatch.setattr(
            custom_api,
            "paths",
            replace(custom_api.paths, voice_dataset_dir=dataset, outputs_dir=outputs),
        )
        baseline = (
            outputs / "reports" / "speaker_realtime_eval" / "camplus_calibrated.json"
        )
        baseline.parent.mkdir()
        baseline.write_text(
            json.dumps(
                {
                    "run_id": "cam-test-fixture",
                    "manifest_sha256": result["manifest_sha256"],
                    "test": {name: {"samples": 962} for name in ("clean", "noisy")},
                }
            ),
            encoding="utf-8",
        )
        story = {"known": 43, "correct": 28, "wrong": 1, "rejected": 14}
        cam_story = {"known": 43, "correct": 29, "wrong": 1, "rejected": 13}
        with monkeypatch.context() as evaluation_setup:
            evaluation_setup.setattr(
                SpeakerModels,
                "select_cam",
                lambda _self: SimpleNamespace(run_id="cam-test-fixture"),
            )
            evaluation_setup.setattr(
                "src.infrastructure.training.custom.story_evaluation.evaluate_story",
                lambda *_args: (
                    story,
                    [],
                    {"campp": cam_story, "campp_recorded": cam_story},
                ),
            )
            evaluation = custom_api.evaluate_custom_speaker(run_id, lambda _: None)
            assert evaluation["custom_test"]["mixed"]["samples"] == 2
            assert not evaluation["promoted"]
            assert (
                custom_api.evaluate_custom_speaker(run_id, lambda _: None) == evaluation
            )
        assert [step for _, step, _ in recorded_steps] == [1, 2, 3]
        assert recorded_steps[-1][2]["story/correct"] == 28
        assert recorded_steps[-1][2]["campp_story/correct"] == 29
        sources = dataset / "raw" / "sources"
        snapshots = sources / "observatory"
        snapshots.mkdir(parents=True)
        names = {"空": "Aether", "派蒙": "Paimon"}
        (sources / "character_names.json").write_text(
            json.dumps(names), encoding="utf-8"
        )
        for index, name in enumerate(names, 1):
            payload = {
                "name": name,
                "modules": [
                    {
                        "name": "角色CV",
                        "components": [
                            {"data": json.dumps({"rich_text": "<p>中：同演员</p>"})}
                        ],
                    }
                ],
            }
            (snapshots / f"{index}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        monkeypatch.setattr(
            custom_api,
            "custom_speaker_training_config",
            {
                **custom_api.custom_speaker_training_config,
                "checkpoint_metric": "clean_accuracy",
                "contrastive_weight": 0.1,
                "same_actor_loss_weight": 0.4,
                "short_sample_repeats": 2,
            },
        )
        continued = custom_api.train_custom_speaker(
            dataset_dir=dataset,
            outputs_dir=outputs,
            validation_only=True,
            initialize_from=run_id,
        )
        assert continued["run_id"] != run_id
        assert continued["augmentation"]["checkpoint_metric"] == "clean_accuracy"
        assert continued["train_samples"] == 2
        assert continued["train_windows_per_epoch"] == 4
        continued_report = outputs / "reports" / "speaker_custom" / continued["run_id"]
        first_epoch = json.loads((continued_report / "history.json").read_bytes())[0]
        assert "train/contrastive_loss" in first_epoch["metrics"]
        assert "train/same_actor_loss" in first_epoch["metrics"]
        assert continued["shared_voice_cast"] == {
            "同演员": {"Aether": [1], "Paimon": [2]}
        }
        assert continued["validation"]["clean"]["same_actor_accuracy"] >= 0
        assert continued["initialized_from"] == {
            "run_id": run_id,
            "epoch": result["best_epoch"],
            "sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        }
        monkeypatch.setattr(
            ensemble_api,
            "speaker_training_config",
            replace(speaker_training_config, device="cpu"),
        )
        monkeypatch.setattr(
            ensemble_api,
            "custom_ensemble_config",
            {
                **ensemble_api.custom_ensemble_config,
                "frequency_consistency_weight": 0.45,
                "same_actor_precision": 0.995,
            },
        )
        combined = ensemble_api.combine_custom_speakers(
            run_id, continued["run_id"], dataset_dir=dataset, outputs_dir=outputs
        )
        combined_run = combined["run_id"]
        combined_checkpoint = (
            outputs / "weights" / "speaker_custom" / combined_run / "best.pt"
        )
        assert [source["run_id"] for source in combined["components"]] == [
            run_id,
            continued["run_id"],
        ]
        assert combined["validation"]["mixed"]["samples"] == 2
        assert combined["frequency_consistency_weight"] == 0.45
        assert combined["same_actor_acceptance"]["roles"] == ["Aether", "Paimon"]
        assert combined["same_actor_acceptance"]["threshold"] >= combined["threshold"]
        assert (
            outputs
            / "figures"
            / "speaker_custom"
            / combined_run
            / "validation_options.png"
        ).is_file()
        assert (
            0
            <= speaker_api.predict_speakers(audio, checkpoint=combined_checkpoint)[0][
                "confidence"
            ]
            <= 1
        )
        assert [
            step for identifier, step, _ in recorded_steps if identifier == combined_run
        ] == [1, 2, 3, 4, 5]
        with monkeypatch.context() as evaluation_setup:
            evaluation_setup.setattr(
                SpeakerModels,
                "select_cam",
                lambda _self: SimpleNamespace(run_id="cam-test-fixture"),
            )
            evaluation_setup.setattr(
                "src.infrastructure.training.custom.story_evaluation.evaluate_story",
                lambda *_args: (
                    story,
                    [],
                    {"campp": cam_story, "campp_recorded": cam_story},
                ),
            )
            accepted = custom_api.evaluate_custom_speaker(combined_run, lambda _: None)
        assert accepted["custom_test"]["clean"]["samples"] == 2
        assert not accepted["promoted"]
        assert recorded_steps[-1][1] == 6
        assert (
            recorded_steps[-1][2]["test_clean/accuracy"]
            == accepted["custom_test"]["clean"]["accuracy"]
        )
    else:
        assert result["test"]["clean"]["samples"] == 2
        assert [step for _, step, _ in recorded_steps] == [1, 2, 3]
    assert (
        len(list((outputs / "figures" / "speaker_custom" / run_id).glob("*.png"))) == 6
    )
    assert not (checkpoint.parent.parent / "live.json").exists()
    with pytest.raises(FileNotFoundError, match="train-cam-speaker"):
        speaker_api.predict_speakers(audio, outputs_dir=outputs)

    single = speaker_api.predict_speakers(audio, checkpoint=checkpoint)[0]
    assert single["endMs"] == 1050 and 0 <= single["confidence"] <= 1
    timeline = tmp_path / "timeline.jsonl"
    timeline.write_text(
        '{"startMs":0,"endMs":1000,"text":"台词"}\n{"startMs":1000,"endMs":1050}\n',
        encoding="utf-8",
    )
    predictions = speaker_api.predict_speakers(
        audio, segments=timeline, checkpoint=checkpoint
    )
    assert predictions[0]["text"] == "台词" and predictions[0]["confidence"] is not None
    assert predictions[1]["speakerEn"] is None and predictions[1]["confidence"] is None
    timeline.write_text('{"startMs":0,"endMs":1051}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="范围"):
        speaker_api.predict_speakers(audio, segments=timeline, checkpoint=checkpoint)

    invalid_checkpoint = tmp_path / "invalid.pt"
    torch.save({"schema_version": 1, "kind": "best"}, invalid_checkpoint)
    with pytest.raises(ValueError, match="检查点缺少"):
        speaker_api.predict_speakers(audio, checkpoint=invalid_checkpoint)
