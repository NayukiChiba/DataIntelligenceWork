"""读取正式样本清单并发布分析产物。"""

import json
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from configs.configs import OutputPaths
from src.domain.common import Fields
from src.infrastructure.common.atomic_file import write_file


def read_processed_samples(
    processed_dir: Path,
) -> tuple[list[Fields], str, dict[str, int]]:
    """读取与构造报告指纹对应的已发布样本。"""
    manifest = (processed_dir / "samples.jsonl").read_bytes()
    summary = json.loads((processed_dir / "summary.json").read_bytes())
    fingerprint = sha256(manifest).hexdigest()
    if not isinstance(summary, dict) or summary.get("manifest_sha256") != fingerprint:
        raise ValueError("正式样本清单与构造报告的 SHA-256 不一致")
    excluded = summary.get("excluded", {})
    if not isinstance(excluded, dict) or any(
        type(count) is not int or count < 0 for count in excluded.values()
    ):
        raise ValueError("样本构造报告的排除计数无效")
    rows = []
    for index, line in enumerate(manifest.splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"样本清单第 {index} 行无法解析") from error
        if not isinstance(row, dict):
            raise ValueError(f"样本清单第 {index} 行须为 JSON 对象")
        rows.append(row)
    return rows, fingerprint, excluded


def publish_analysis(
    outputs: OutputPaths, summary: Fields, figures: dict[str, bytes]
) -> tuple[Path, tuple[Path, ...]]:
    """写入图表与统计，并准备各类本地产物的目录。"""
    figures_dir = outputs.figures_dir / "data_analysis"
    summary_path = outputs.root_dir / "data_analysis.json"
    figure_paths = tuple(figures_dir / filename for filename in figures)
    summary["figures"] = [
        path.relative_to(outputs.root_dir).as_posix() for path in figure_paths
    ]
    directories = (
        outputs.figures_dir,
        outputs.reports_dir,
        outputs.weights_dir,
        outputs.videos_dir,
        figures_dir,
    )
    for path in (*directories, summary_path, *figure_paths):
        if path.resolve() != path:
            raise ValueError(f"分析输出路径经过重定向：{path}")

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    with FileLock(outputs.root_dir / ".analysis.lock", timeout=0):
        for path, image in zip(figure_paths, figures.values(), strict=True):
            write_file(path, image)
        write_file(
            summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
    return summary_path, figure_paths
