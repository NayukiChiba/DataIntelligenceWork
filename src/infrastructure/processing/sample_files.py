"""将候选音频转换为 PCM WAV，并发布持久化样本文件。"""

import csv
import io
import json
import subprocess
import wave
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path

from configs.configs import VoiceDataPaths
from src.application.processing.sample_preparation import SampleBuild
from src.domain.processing.speaker_samples import Candidate, NormalizedAudio
from src.infrastructure.common.atomic_file import write_file
from src.infrastructure.preprocessing.quality_audio import resolve_audio


def normalize_audio(
    layout: VoiceDataPaths,
    staging: Path,
    executable: str,
    sample_rate_hz: int,
    workers: int,
    timeout: int,
    notify: Callable[[str], None],
    candidates: list[Candidate],
) -> Iterator[tuple[Candidate, NormalizedAudio | str]]:
    """并行归一化候选，临时文件以标准化内容指纹寻址。"""

    def convert(candidate: Candidate) -> NormalizedAudio | str:
        try:
            path = resolve_audio(layout, candidate.audio_ref)
        except (OSError, ValueError):
            return "invalid_audio_path"
        try:
            with path.open("rb") as file:
                original = file_digest(file, "sha256").hexdigest()
        except FileNotFoundError:
            return "missing_audio_file"
        except OSError:
            return "audio_read_error"

        try:
            result = subprocess.run(
                [
                    executable,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-xerror",
                    "-nostdin",
                    "-threads",
                    "1",
                    "-i",
                    str(path),
                    "-map",
                    "0:a:0",
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate_hz),
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return "decode_timeout"
        if result.returncode:
            return "decode_error"
        pcm = result.stdout
        if not pcm or not any(pcm):
            return "empty_or_silent_audio"
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, sample_rate_hz, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        content = buffer.getbuffer()
        digest = sha256(content).hexdigest()
        temporary = staging / f"{digest}.wav"
        if not temporary.is_file():
            write_file(temporary, bytes(content))
        duration_ms = len(pcm) // 2 * 1000 // sample_rate_hz
        return NormalizedAudio(original, digest, duration_ms)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, (candidate, result) in enumerate(
            zip(candidates, executor.map(convert, candidates), strict=True), 1
        ):
            yield candidate, result
            if index % 1000 == 0 or index == len(candidates):
                notify(f"已处理 {index}/{len(candidates)} 个音频候选")


def read_review_file(path: Path, column: str) -> tuple[dict[str, str], str | None]:
    """读取可选的复核结论和对应文件指纹。"""
    if not path.is_file():
        return {}, None
    data = path.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    if not reader.fieldnames or not {"sample_id", column} <= set(reader.fieldnames):
        raise ValueError(f"复核表 {path.name} 缺少 sample_id 或 {column}")
    values = {}
    for row in reader:
        sample_id = row["sample_id"]
        if not sample_id or sample_id in values or None in row:
            raise ValueError(
                f"复核表 {path.name} 第 {reader.line_num} 行有重复或无效的 ID"
            )
        values[sample_id] = (row[column] or "").strip()
    return values, sha256(data).hexdigest()


def publish_samples(layout: VoiceDataPaths, staging: Path, result: SampleBuild) -> None:
    """先发布内容寻址的音频，最后原子替换正式样本清单。"""
    output = layout.processed_dir
    for row in result.rows:
        destination = output / row["audio_path"]
        if destination.resolve() != destination:
            raise ValueError(f"样本输出路径经过重定向：{destination}")
        if destination.exists():
            with destination.open("rb") as file:
                if file_digest(file, "sha256").hexdigest() == row["audio_sha256"]:
                    continue
        staged_audio = staging / f"{row['audio_sha256']}.wav"
        # 在目标目录创建文件，使音频继承正式数据集的访问权限。
        write_file(destination, staged_audio.read_bytes())
        staged_audio.unlink()

    manifest = encode_jsonl(result.rows)
    # 下游用摘要中的指纹校验清单版本，避免使用分步发布时混配的结果。
    result.summary["manifest_sha256"] = sha256(manifest.encode("utf-8")).hexdigest()
    write_file(
        layout.interim_dir / "sample_preparation" / "exclusions.jsonl",
        encode_jsonl(result.exclusions),
    )
    write_file(
        output / "summary.json",
        json.dumps(result.summary, ensure_ascii=False, indent=2) + "\n",
    )
    write_file(output / "samples.jsonl", manifest)


def encode_jsonl(rows: list[dict]) -> str:
    """逐行编码样本或排除记录。"""
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
