"""在小型隔离清单上验证训练、续训和权重调用。"""

import json
import math
import struct
import wave
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from configs.configs import APP_CONFIG
from src.api import speaker as speaker_api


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


def test_training_resumes_and_calls_best_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """从首轮检查点续训，并对单段和时间轴加载同一权重。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    pytest.importorskip("matplotlib")
    pytest.importorskip("imageio_ffmpeg")
    recorded_steps = []

    @contextmanager
    def record_metrics(run_id, log_dir, metadata, **settings):
        """捕获由训练用例传出的指标，隔离本机在线凭据。"""

        def log(metrics, step):
            recorded_steps.append((run_id, step, metrics))

        yield log

    monkeypatch.setattr(
        "src.infrastructure.swanlab_tracking.track_training", record_metrics
    )
    dataset, outputs = tmp_path / "dataset", tmp_path / "outputs"
    audio = make_dataset(dataset)
    settings = replace(
        APP_CONFIG.speaker_training,
        device="cpu",
        window_seconds=1,
        n_mels=16,
        batch_size=2,
        epochs=2,
        confidence_threshold=0,
    )
    monkeypatch.setattr(
        speaker_api, "APP_CONFIG", replace(APP_CONFIG, speaker_training=settings)
    )

    def interrupt(message: str) -> None:
        if message.startswith("Epoch 01/"):
            raise InterruptedError("simulated interruption")

    with pytest.raises(InterruptedError, match="simulated"):
        speaker_api.train_speaker_model(
            dataset_dir=dataset, outputs_dir=outputs, notify=interrupt
        )
    (checkpoint,) = (outputs / "weights").rglob("last.pt")
    result = speaker_api.train_speaker_model(
        dataset_dir=dataset, outputs_dir=outputs, resume=checkpoint
    )
    epochs = [
        json.loads(line)["epoch"]
        for line in (result.report_path.parent / "history.jsonl")
        .read_bytes()
        .splitlines()
    ]
    assert epochs == [1, 2]
    assert [step for _, step, _ in recorded_steps] == [1, 2, 3]
    assert {run_id for run_id, _, _ in recorded_steps} == {result.run_id}
    assert recorded_steps[0][2]["validation/macro_f1"] >= 0
    assert recorded_steps[-1][2]["test/accuracy"] == result.test_metrics["accuracy"]
    assert result.test_metrics["samples"] == 2
    assert result.checkpoint_path.is_file() and result.report_path.is_file()
    assert len(list(result.figures_dir.glob("*.png"))) == 5
    single = speaker_api.predict_speakers(audio, outputs_dir=outputs)[0]
    assert single["speakerEn"] in {"Aether", "Paimon"} and single["endMs"] == 1050
    timeline = tmp_path / "timeline.jsonl"
    timeline.write_text(
        '{"startMs":0,"endMs":1000,"text":"台词"}\n{"startMs":1000,"endMs":1050}\n',
        encoding="utf-8",
    )
    predictions = speaker_api.predict_speakers(
        audio, segments=timeline, outputs_dir=outputs
    )
    assert predictions[0]["text"] == "台词"
    assert predictions[1]["speakerEn"] is None and predictions[1]["confidence"] is None
    timeline.write_text('{"startMs":0,"endMs":1051}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="范围"):
        speaker_api.predict_speakers(audio, segments=timeline, outputs_dir=outputs)
    invalid_checkpoint = tmp_path / "invalid.pt"
    torch.save({"schema_version": 1, "kind": "best"}, invalid_checkpoint)
    with pytest.raises(ValueError, match="检查点缺少"):
        speaker_api.predict_speakers(audio, checkpoint=invalid_checkpoint)
