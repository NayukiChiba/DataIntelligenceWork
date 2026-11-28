"""在本地识别对话并按指定角色保存 WAV 切片。"""

import io
import json
import re
import wave
from hashlib import file_digest
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import miniaudio
import numpy as np
import sherpa_onnx
from filelock import FileLock

from configs.configs import AlignmentConfig
from src.domain.dialogue_alignment import (
    SAMPLE_RATE_HZ,
    SAMPLE_WIDTH_BYTES,
    AnalyzedDialogue,
    TimedCharacter,
    normalize_text,
)
from src.infrastructure.atomic_file import write_file

RANGE_SIZE = 8 * 1024 * 1024
MODEL_NAME = "model.int8.onnx"
TOKENS_NAME = "tokens.txt"


class ParaformerRecognizer:
    """用 ONNX Paraformer 识别中文对话并缓存字符时间戳。

    Attributes:
        cache_dir: 按录音指纹保存识别时间线的目录。
        recognizer: 提供带时间戳识别结果的本地模型。
    """

    def __init__(
        self, model_dir: Path, cache_dir: Path, settings: AlignmentConfig
    ) -> None:
        """验证需要的模型文件并启动本地识别器。

        Args:
            model_dir: 保存固定版本模型和词表的目录。
            cache_dir: 保存识别时间线的位置。
            settings: 模型下载地址、指纹和推理线程配置。
        """
        ensure_model(model_dir, settings)
        self.cache_dir = cache_dir / settings.model_sha256
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(model_dir / MODEL_NAME),
            tokens=str(model_dir / TOKENS_NAME),
            sample_rate=SAMPLE_RATE_HZ,
            num_threads=settings.model_threads,
            provider="cpu",
        )

    def analyze_batch(self, paths: list[Path]) -> list[AnalyzedDialogue]:
        """解码录音并取得对应的识别时间线。

        Args:
            paths: 要处理的本地原始对话录音列表。

        Returns:
            与输入路径顺序一致的 PCM、时间戳或单文件错误。
        """
        items: list[AnalyzedDialogue | None] = [None] * len(paths)
        pending = []
        for index, path in enumerate(paths):
            try:
                audio = miniaudio.decode_file(
                    str(path),
                    output_format=miniaudio.SampleFormat.SIGNED16,
                    nchannels=1,
                    sample_rate=SAMPLE_RATE_HZ,
                )
                samples = np.asarray(audio.samples, dtype="<i2")
                with path.open("rb") as file:
                    digest = file_digest(file, "sha256").hexdigest()
                cached_path = self.cache_dir / f"{digest}.json"
                if cached_path.is_file():
                    chars = [
                        TimedCharacter(*row)
                        for row in json.loads(cached_path.read_text(encoding="utf-8"))
                    ]
                    items[index] = AnalyzedDialogue(samples.tobytes(), chars)
                    continue
                stream = self.recognizer.create_stream()
                stream.accept_waveform(
                    SAMPLE_RATE_HZ, samples.astype(np.float32) / 32768.0
                )
                pending.append((index, samples, stream, cached_path))
            except (miniaudio.DecodeError, OSError, ValueError) as error:
                items[index] = AnalyzedDialogue(b"", [], str(error))
        if pending:
            self.recognizer.decode_streams([item[2] for item in pending])
        for index, samples, stream, cached_path in pending:
            result = stream.result
            duration_ms = len(samples) * 1000 // SAMPLE_RATE_HZ
            chars = build_character_timeline(
                list(result.tokens), list(result.timestamps), duration_ms
            )
            if chars:
                wire = [[item.text, item.start_ms, item.end_ms] for item in chars]
                write_file(cached_path, json.dumps(wire, ensure_ascii=False) + "\n")
            items[index] = AnalyzedDialogue(samples.tobytes(), chars)
        return [
            item if item is not None else AnalyzedDialogue(b"", [], "识别无结果")
            for item in items
        ]


def build_character_timeline(
    tokens: list[str], timestamp_seconds: list[float], duration_ms: int
) -> list[TimedCharacter]:
    """将模型的词元起始时间转换为字符时间范围。"""
    if len(tokens) != len(timestamp_seconds):
        return []
    starts = [
        max(0, min(duration_ms, round(value * 1000))) for value in timestamp_seconds
    ]
    timeline = []
    for index, token in enumerate(tokens):
        text = normalize_text(token)
        if not text:
            continue
        start = starts[index]
        next_start = starts[index + 1] if index + 1 < len(starts) else duration_ms
        # 模型提供起始时间，较长空隙的末端由片段持续时间上限制约。
        end = min(next_start, start + 480 * len(text))
        width = end - start
        if width <= 0:
            continue
        timeline.extend(
            TimedCharacter(
                char,
                start + width * pos // len(text),
                start + width * (pos + 1) // len(text),
            )
            for pos, char in enumerate(text)
        )
    return timeline


def write_wav(
    output_dir: Path, speaker: str, voice_id: str, turn_index: int, pcm: bytes
) -> str:
    """原子写入一个角色的 WAV 切片并返回相对路径。"""
    path = output_dir / "audio" / speaker / f"{voice_id}-{turn_index:03}.wav"
    if not path.resolve().is_relative_to(output_dir / "audio"):
        raise ValueError("切片路径越出输出的音频目录")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav.setframerate(SAMPLE_RATE_HZ)
        wav.writeframes(pcm)
    write_file(path, buffer.getvalue())
    return path.relative_to(output_dir).as_posix()


def ensure_model(model_dir: Path, settings: AlignmentConfig) -> None:
    """并发安全地准备指定版本的模型和词表。"""
    model_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(model_dir / "model.lock", timeout=60):
        for name, digest in [
            (MODEL_NAME, settings.model_sha256),
            (TOKENS_NAME, settings.tokens_sha256),
        ]:
            path = model_dir / name
            if path.is_file():
                with path.open("rb") as file:
                    if file_digest(file, "sha256").hexdigest() == digest:
                        continue
            download_model_file(urljoin(settings.model_origin, name), path, digest)


def download_model_file(url: str, path: Path, digest: str) -> None:
    """分段下载公开模型，并在指纹匹配后发布缓存。"""
    part = path.with_name(path.name + ".part")
    try:
        downloaded = 0
        total = None
        with part.open("wb") as file:
            while total is None or downloaded < total:
                request = Request(
                    url,
                    headers={
                        "Range": f"bytes={downloaded}-{downloaded + RANGE_SIZE - 1}"
                    },
                )
                with urlopen(request, timeout=60) as response:
                    if response.status == 200 and downloaded == 0:
                        while chunk := response.read(RANGE_SIZE):
                            file.write(chunk)
                        break
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if (
                        response.status != 206
                        or not match
                        or int(match[1]) != downloaded
                    ):
                        raise ValueError("模型服务器返回了意外的字节范围")
                    body = response.read()
                    if len(body) != int(match[2]) - downloaded + 1:
                        raise ValueError("模型字节范围不完整")
                    total = int(match[3])
                    downloaded += len(body)
                    file.write(body)
        with part.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"模型文件指纹不符：{path.name}")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
