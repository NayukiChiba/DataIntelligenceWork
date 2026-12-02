"""定义说话人调用的时间轴契约。"""

import json

from src.domain.common import Fields


def parse_timeline(content: str | None, duration_ms: int) -> list[Fields]:
    """校验逐句 JSONL 时间轴并保留输入顺序。

    Args:
        content: 时间轴文本。为 None 时使用整条录音。
        duration_ms: 解码后的录音时长，单位为毫秒。
    Returns:
        每句的起止时间及可选台词。
    Raises:
        ValueError: 时间轴为空、格式无效或范围超出音频。
    """
    if content is None:
        return [{"startMs": 0, "endMs": duration_ms, "text": None}]
    segments = []
    for index, line in enumerate(content.splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"时间轴第 {index} 行须为 JSON 对象") from error
        if not isinstance(row, dict):
            raise ValueError(f"时间轴第 {index} 行须为 JSON 对象")
        start, end, text = row.get("startMs"), row.get("endMs"), row.get("text")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= duration_ms
            or (text is not None and not isinstance(text, str))
        ):
            raise ValueError(f"时间轴第 {index} 行的范围或台词无效")
        segments.append({"startMs": start, "endMs": end, "text": text})
    if not segments:
        raise ValueError("时间轴为空")
    return segments
