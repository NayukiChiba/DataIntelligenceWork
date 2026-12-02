"""从 JSONL 读取清单，并原子写入质量分析结果。"""

import csv
import io
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path, PurePosixPath

from src.application.preprocessing.quality_review import REVIEW_VERDICTS
from src.domain.common import Fields
from src.domain.preprocessing.voice_quality import (
    ManifestKind,
    QualityIssue,
    QualityReport,
    VoiceManifest,
)
from src.infrastructure.common.atomic_file import write_file

QUEUE_COLUMNS = (
    "sample_id",
    "bucket",
    "source_voice_id",
    "turn_index",
    "speaker",
    "source_audio_path",
    "audio_path",
    "text",
    "start_ms",
    "end_ms",
    "duration_ms",
    "clip_match_ratio",
    "turn_match_ratio",
    "reason",
)
RESULT_COLUMNS = ("sample_id", "verdict", "notes")


def read_voice_manifest(
    path: Path, dataset_dir: Path, kind: ManifestKind
) -> VoiceManifest:
    """以同一份输入字节计算指纹，保留异常行号并继续检查其他行。"""
    data = path.read_bytes()
    rows = []
    issues = []
    for line, raw_line in enumerate(data.splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            fields = json.loads(raw_line.decode("utf-8"))
            if not isinstance(fields, dict):
                raise ValueError("记录必须是 JSON 对象")
        except ValueError as error:
            issues.append(
                QualityIssue(
                    "invalid_jsonl_row",
                    kind,
                    None,
                    None,
                    None,
                    None,
                    line,
                    {"diagnostic": str(error)},
                )
            )
        else:
            rows.append((line, fields))
    relative_path = PurePosixPath(path.relative_to(dataset_dir).as_posix())
    return VoiceManifest(sha256(data).hexdigest(), rows, issues, relative_path)


def write_quality_report(report: QualityReport, output_dir: Path) -> None:
    """发布质量结果，合并人工记录后最后写入摘要。"""
    summary = report.summary
    review_path = output_dir / "review_results.csv"
    summary["review"].update(merge_review_results(review_path, report.review_queue))
    queue = [
        {key: safe_cell(value) for key, value in row.items()}
        for row in report.review_queue
    ]
    write_file(output_dir / "review_queue.csv", render_csv(QUEUE_COLUMNS, queue))
    write_file(
        output_dir / "issues.jsonl",
        "".join(
            json.dumps(asdict(issue), ensure_ascii=False) + "\n"
            for issue in report.issues
        ),
    )
    write_file(
        output_dir / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )


def merge_review_results(path: Path, queue: list[Fields]) -> Fields:
    """保留已填写记录和附加列，补齐此次抽取的样本。"""
    columns = RESULT_COLUMNS
    previous = {}
    exists = path.exists()
    if exists:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            if reader.fieldnames:
                columns = tuple(reader.fieldnames)
            if len(columns) != len(set(columns)) or not set(RESULT_COLUMNS) <= set(
                columns
            ):
                raise ValueError(
                    "review_results.csv 需要唯一的 sample_id、verdict 和 notes 列"
                )
            for row in reader:
                sample_id = row.get("sample_id")
                if not sample_id or sample_id in previous or None in row:
                    raise ValueError(
                        f"review_results.csv 第 {reader.line_num} 行存在重复或无效记录"
                    )
                previous[sample_id] = row
    current_ids = [row["sample_id"] for row in queue]
    current = set(current_ids)
    obsolete = [
        sample_id
        for sample_id, row in previous.items()
        if sample_id not in current
        and not any(value for key, value in row.items() if key != "sample_id")
    ]
    for sample_id in obsolete:
        del previous[sample_id]
    new_rows = [
        {"sample_id": sample_id}
        for sample_id in current_ids
        if sample_id not in previous
    ]
    if not exists or new_rows or obsolete:
        merged = [*previous.values(), *new_rows]
        write_file(path, render_csv(columns, merged))
    verdicts = {}
    notes = 0
    invalid = 0
    for sample_id in current_ids:
        row = previous.get(sample_id, {})
        verdict = (row.get("verdict") or "").strip()
        if verdict in REVIEW_VERDICTS:
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
        elif verdict:
            invalid += 1
        notes += bool((row.get("notes") or "").strip())
    reviewed = sum(verdicts.values())
    return {
        "reviewed": reviewed,
        "pending": len(current_ids) - reviewed,
        "verdicts": dict(sorted(verdicts.items())),
        "with_notes": notes,
        "unrecognized_verdicts": invalid,
        "retained_outside_queue": len(previous.keys() - current),
    }


def render_csv(columns: tuple[str, ...], rows: list[Fields]) -> str:
    """生成 Excel 可直接打开的 UTF-8 CSV。"""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff" + output.getvalue()


def safe_cell(value: object) -> object:
    """将可能被电子表格当作公式的台词和值作为文本导出。"""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
