"""重放已标注的剧情音轨，使用固定验收门槛比较模型。"""

import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

import numpy as np

from src.domain.common import Fields
from src.domain.training.speaker_evaluation import speaker_metrics
from src.infrastructure.training.shared.artifacts import write_json
from src.infrastructure.training.shared.scoring import SpeakerScorer, best_label

STORY_BVID = "BV1G44y1t7EY"
STORY_REFERRER = f"https://www.bilibili.com/video/{STORY_BVID}/"
BYTES_PER_SECOND = 32_000
# 解码边界与此前的公开剧情基准一致，以复用相同的三秒窗口。
STORY_INTERVALS = ((2, 350, 420), (2, 755, 677), (4, 1980, 465), (48, 0, 145))
MODEL_RUN_PATTERN = r"[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}"


def _public_bilibili_data(path: str, parameters: dict[str, str | int]) -> Fields:
    request = Request(
        f"https://api.bilibili.com/{path}?{urlencode(parameters)}",
        headers={"User-Agent": "Mozilla/5.0", "Referer": STORY_REFERRER},
    )
    with urlopen(request, timeout=15) as response:
        payload = json.load(response)
    if payload.get("code") != 0 or not isinstance(payload.get("data"), dict):
        raise ValueError(f"B 站公开接口不可用：{payload.get('code')}")
    return payload["data"]


def _story_pcm(page: int, cid: int, start: int, duration: int) -> bytes:
    from imageio_ffmpeg import get_ffmpeg_exe

    playback = _public_bilibili_data(
        "x/player/playurl", {"bvid": STORY_BVID, "cid": cid, "qn": 32, "fnval": 16}
    )
    tracks = playback.get("dash", {}).get("audio", [])
    if not tracks:
        raise ValueError(f"第 {page} 集没有公开音轨")
    track = min(tracks, key=lambda item: item.get("bandwidth", 0))
    url = track.get("baseUrl") or track.get("base_url", "")
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.scheme not in ("https", "http") or not host.endswith(
        (".bilivideo.com", ".bilivideo.cn", ".bilivideo.net")
    ):
        raise ValueError(f"第 {page} 集音轨地址不属于预期的 B 站 CDN")
    command = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-user_agent",
        "Mozilla/5.0",
        "-referer",
        STORY_REFERRER,
        "-rw_timeout",
        "12000000",
        "-ss",
        str(start),
        "-i",
        url,
        "-t",
        str(duration),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "s16le",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, timeout=110, check=False)
    if result.returncode or len(result.stdout) < 0.92 * duration * BYTES_PER_SECOND:
        raise ValueError(f"第 {page} 集 {start} 秒起的公开音轨解码失败")
    return result.stdout


def promotion_checks(metrics: Fields, story: Fields) -> dict[str, bool]:
    """按事先约定的整数计数判断自研模型是否可用于悬浮窗。"""
    clean, mixed = metrics["test"]["clean"], metrics["test"]["mixed"]
    return {
        "clean": clean["samples"] == 962 and clean["correct"] >= 885,
        "mixed": mixed["samples"] == 962 and mixed["correct"] >= 814,
        "story": story["known"] == 43
        and story["correct"] >= 29
        and story["wrong"] <= 1,
    }


def _story_counts(rows: list[Fields], prediction_key: str) -> Fields:
    known = [row for row in rows if row["truth"] is not None]
    # 剧情宏平均限于实际有标注的角色，分母不会涵盖未出现的角色。
    truth_labels = sorted({row["truth"] for row in known})
    labels = sorted({*truth_labels, *(row[prediction_key]["top1"] for row in known)})
    index = {label: i for i, label in enumerate(labels)}
    confusion = [[0 for _ in labels] for _ in labels]
    for row in known:
        confusion[index[row["truth"]]][index[row[prediction_key]["top1"]]] += 1
    metrics = speaker_metrics(confusion, labels, 0.0)["by_speaker"]
    accepted = [
        row for row in known if row[prediction_key]["accepted_label"] is not None
    ]
    correct = sum(
        row["truth"] == row[prediction_key]["accepted_label"] for row in accepted
    )
    true_counts = Counter(row["truth"] for row in known)
    true_positives = Counter(
        row["truth"]
        for row in accepted
        if row["truth"] == row[prediction_key]["accepted_label"]
    )
    false_positives = Counter(
        row[prediction_key]["accepted_label"]
        for row in accepted
        if row["truth"] != row[prediction_key]["accepted_label"]
    )
    control = [
        row[prediction_key]["accepted_label"] for row in rows if row["truth"] is None
    ]
    top1_correct = sum(row["truth"] == row[prediction_key]["top1"] for row in known)
    return {
        "known": len(known),
        "correct": correct,
        "wrong": len(accepted) - correct,
        "rejected": len(known) - len(accepted),
        "top1_correct": top1_correct,
        "top1_accuracy": top1_correct / len(known),
        "macro_f1": sum(metrics[label]["f1"] for label in truth_labels)
        / len(truth_labels),
        "coverage": len(accepted) / len(known),
        "accepted_accuracy": correct / len(accepted) if accepted else None,
        "no_dialogue_predictions": control,
        "by_speaker": {
            label: {
                "samples": true_counts[label],
                "false_negative": true_counts[label] - true_positives[label],
                "false_positive": false_positives[label],
            }
            for label in sorted(set(truth_labels) | set(false_positives))
        },
    }


def evaluate_story(
    baseline_path: Path,
    scorer: SpeakerScorer,
    silence_threshold: float,
    baseline_scorer: SpeakerScorer,
) -> tuple[Fields, list[Fields], Fields]:
    """使用同一段内存音频评估自研模型和 CAM++。

    Args:
        baseline_path: 固定的剧情标注和历史基线。
        scorer: 已校准的自研候选。
        silence_threshold: 下限均方根音量。
        baseline_scorer: 已发布的 CAM++ 基线。
    Returns:
        自研指标、逐条重放记录及 CAM++ 当次重放与历史指标。
    """
    baseline = json.loads(baseline_path.read_bytes())
    rows = baseline["windows"]
    if (
        baseline.get("source_bvid") != STORY_BVID
        or len(rows) != 46
        or sum(row["truth"] is not None for row in rows) != 43
    ):
        raise ValueError("剧情基准清单与固定标注集不一致")
    pages = _public_bilibili_data("x/web-interface/view", {"bvid": STORY_BVID})["pages"]
    cids = {row["page"]: row["cid"] for row in pages}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            (page, start, duration): pool.submit(
                _story_pcm, page, cids[page], start, duration
            )
            for page, start, duration in STORY_INTERVALS
        }
        audio = {key: future.result() for key, future in futures.items()}
    results = []
    for row in rows:
        page, at = row["page"], row["start_seconds"]
        key = next(
            key
            for key in STORY_INTERVALS
            if key[0] == page and key[1] <= at and at + 3 <= key[1] + key[2]
        )
        offset = round((at - key[1]) * 16_000) * 2
        pcm = audio[key][offset : offset + 3 * BYTES_PER_SECOND]
        if len(pcm) != 3 * BYTES_PER_SECOND or (
            row["truth"]
            and (
                row["truth"] not in scorer.labels
                or row["truth"] not in baseline_scorer.labels
            )
        ):
            raise ValueError(f"剧情窗口无法与当前模型匹配：P{page} {at}s")
        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        rms = float(np.sqrt(np.mean(waveform * waveform)))
        predictions = {}
        for key, model in (("custom", scorer), ("campp_replayed", baseline_scorer)):
            top, confidence = best_label(model.logits(pcm), model.labels)
            predictions[key] = {
                "top1": top,
                "accepted_label": top
                if rms >= silence_threshold and confidence >= model.threshold_for(top)
                else None,
                "confidence": confidence,
            }
        results.append(
            {
                **{
                    key: row[key]
                    for key in (
                        "page",
                        "start_seconds",
                        "end_seconds",
                        "truth",
                        "source",
                        "campp",
                    )
                },
                "rms": rms,
                **predictions,
            }
        )
    return (
        _story_counts(results, "custom"),
        results,
        {
            "campp": _story_counts(results, "campp_replayed"),
            "campp_recorded": baseline["summary"]["original_volume"]["campp"],
        },
    )


def validate_run_id(run_id: str) -> None:
    """限制评估入口只能读取当前输出目录内的运行。"""
    if not re.fullmatch(MODEL_RUN_PATTERN, run_id):
        raise ValueError("自研模型运行标识无效")


def publish_if_passed(directory: Path, run_id: str, checks: dict[str, bool]) -> bool:
    """仅在所有固定门槛通过时原子更新悬浮窗入口。"""
    validate_run_id(run_id)
    if set(checks) != {"clean", "mixed", "story"} or not all(checks.values()):
        return False
    write_json(directory / "live.json", {"run_id": run_id})
    return True
