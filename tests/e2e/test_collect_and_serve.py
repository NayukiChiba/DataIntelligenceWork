"""通过命令行和真实本地 HTTP 服务验证语音处理流程。"""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

from configs import acquisition_config
from configs.configs import PROJECT_ROOT

ROLE_ID = 101
SOLO_URL = "https://example.invalid/solo.wav"
DIALOGUE_URL = "https://example.invalid/dialogue.wav"
CREATE_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


@pytest.fixture
def runtime_repo(tmp_path: Path) -> Path:
    """复制启动所需源码和配置，形成隔离的测试项目。"""
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy2(PROJECT_ROOT / "main.py", project / "main.py")
    for directory in ("src", "configs"):
        shutil.copytree(
            PROJECT_ROOT / directory,
            project / directory,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    (project / "configs" / "paths.yaml").write_text(
        "config_dir: configs\nenv_file: .env\n"
        "voice_dataset_dir: datasets/voice_samples\nsaved_wiki_pages_dir: null\n"
        "frontend_dist_dir: frontend/dist\noutputs_dir: outputs\n",
        encoding="utf-8",
    )
    return project


def write_entry(
    directory: Path, entry_id: int, component_id: str, data: dict[str, Any]
) -> None:
    """写入采集器可导入的公开词条响应结构。"""
    page = {
        "id": entry_id,
        "modules": [
            {"components": [{"component_id": component_id, "data": json.dumps(data)}]}
        ],
    }
    response = {"retcode": 0, "data": {"page": page}}
    (directory / f"{entry_id}.json").write_text(
        json.dumps(response, ensure_ascii=False), encoding="utf-8"
    )


def write_source_audio(dataset_dir: Path, url: str, pcm_sample: bytes) -> Path:
    """为离线采集准备小型 PCM WAV 文件。"""
    digest = sha256(url.encode()).hexdigest()
    audio_path = dataset_dir / "audio" / digest[:2] / (digest + ".wav")
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(pcm_sample * 8_000)
    return audio_path


def prepare_source(project: Path) -> tuple[Path, Path, bytes]:
    """准备一个角色词条、两段音频及一条尚无音频的台词。"""
    saved_dir = project / "saved_pages"
    saved_dir.mkdir()
    index_entry = f'<span data-entry-id="{ROLE_ID}" data-entry-name="伊法" data-entry-status="Online"></span>'
    write_entry(
        saved_dir,
        acquisition_config.observatory_index_id,
        "filter_table",
        {"table": {"row": [[index_entry]]}},
    )
    write_entry(
        saved_dir,
        ROLE_ID,
        "role_voice",
        {
            "list": [
                {
                    "tab_name": "汉语",
                    "table": [
                        {
                            "name": "单人语音",
                            "content": "伊法：你好。",
                            "audio_url": SOLO_URL,
                        },
                        {
                            "name": "多人语音",
                            "content": "伊法：出发吧。<br>咔库库：好！",
                            "audio_url": DIALOGUE_URL,
                        },
                        {"name": "未开放语音", "content": "伊法：等一等。"},
                    ],
                }
            ]
        },
    )
    dataset_dir = project / "datasets" / "voice_samples" / "raw"
    (saved_dir / "character_names.json").write_text('{"伊法":"Ifa"}', encoding="utf-8")
    solo_file = write_source_audio(dataset_dir, SOLO_URL, b"\x11\x00")
    write_source_audio(dataset_dir, DIALOGUE_URL, b"\x22\x00")
    return saved_dir, dataset_dir, solo_file.read_bytes()


def request_http(
    port: int, path: str, headers: dict[str, str] | None = None
) -> tuple[int, bytes]:
    """访问本地测试服务并读取完整响应。"""
    connection = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", path, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@contextmanager
def running_server(project: Path) -> Iterator[int]:
    """通过项目入口启动真实服务，并在测试结束后回收进程。"""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    log_path = project / "server.log"
    with log_path.open("wb") as log:
        command = [
            sys.executable,
            "-m",
            "main",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        process = subprocess.Popen(
            command,
            cwd=project,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_FLAGS,
        )
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if request_http(port, "/health")[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.05)
            else:
                pytest.fail(
                    f"HTTP 服务启动失败：{log_path.read_text(encoding='utf-8', errors='replace')}"
                )
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def test_collect_offline_then_find_and_play_audio(runtime_repo: Path) -> None:
    """离线采集结果可以通过 HTTP 筛选，并按字节范围播放。"""
    saved_dir, dataset_dir, expected_audio = prepare_source(runtime_repo)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "main",
            "collect",
            "--offline-pages",
            "--metadata-only",
            "--saved-pages",
            str(saved_dir),
        ],
        cwd=runtime_repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        creationflags=CREATE_FLAGS,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    manifest = (dataset_dir / "voices.jsonl").read_text(encoding="utf-8")
    assert len(manifest.splitlines()) == 3
    assert (dataset_dir / "sources" / "character_names.json").is_file()
    assert not (dataset_dir / ".cache").exists()

    with running_server(runtime_repo) as port:
        status, payload = request_http(port, "/api/voices/coverage")
        assert status == 200
        coverage = json.loads(payload)
        assert coverage["annotationRows"] == 3
        assert coverage["downloadedFiles"] == 2
        assert coverage["transcriptOnlyRows"] == 1
        assert coverage["trainingSpeakers"] == {"Ifa": 1}

        status, payload = request_http(
            port, "/api/voices?character=Ifa&speaker=Cacucu&limit=1"
        )
        assert status == 200
        page = json.loads(payload)
        assert page["total"] == 1
        (dialogue,) = page["items"]
        assert dialogue["speakersEn"] == ["Ifa", "Cacucu"]
        assert Path(dialogue["audioPath"]).parts[:2] == ("audio", "_dialogues")
        assert dialogue["training"]["exclusionReason"] == "mixed_speakers"

        status, payload = request_http(port, "/api/voices?character=Ifa&limit=10")
        assert status == 200
        solo = next(
            row for row in json.loads(payload)["items"] if row["training"]["eligible"]
        )
        assert Path(solo["audioPath"]).parts[:2] == ("audio", "Ifa")
        status, payload = request_http(
            port, f"/api/voices/{solo['id']}/audio", {"Range": "bytes=0-15"}
        )
        assert status == 206
        assert payload == expected_audio[:16]
