"""从观测枢采集快照解析中文配音与角色对应关系。"""

import json
import re
from collections import defaultdict
from pathlib import Path

from bs4 import BeautifulSoup

type SharedVoiceCast = dict[str, dict[str, list[int]]]


def read_shared_voice_cast(source_dir: Path, labels: list[str]) -> SharedVoiceCast:
    """返回在正式标签中为多个角色配音的演员和词条编号。

    Args:
        source_dir: 包含英文名称映射和观测枢快照的原始目录。
        labels: 本次正式训练的角色标签。
    Returns:
        演员名称到角色、观测枢词条编号的映射。
    Raises:
        OSError: 执行时所需的原始快照无法读取。
        ValueError: 所提供的标签没有可验证的同配音角色。
    """
    names = json.loads((source_dir / "character_names.json").read_bytes())
    permitted = set(labels)
    credits: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for path in sorted((source_dir / "observatory").glob("*.json")):
        if not path.stem.isdecimal():
            continue
        page = json.loads(path.read_bytes())
        label = names.get(page.get("name"))
        if label not in permitted:
            continue
        for actor in _chinese_actors(page):
            credits[label][actor].add(int(path.stem))

    groups: SharedVoiceCast = defaultdict(dict)
    for label, actors in credits.items():
        if len(actors) == 1:
            actor, entries = next(iter(actors.items()))
            groups[actor][label] = sorted(entries)
    result = {
        actor: dict(sorted(roles.items()))
        for actor, roles in sorted(groups.items())
        if len(roles) > 1
    }
    if not result:
        raise ValueError("原始观测枢快照没有可用的同配音角色")
    return result


def _chinese_actors(page: dict) -> set[str]:
    """提取可唯一归属的中文主配音记录。"""
    actors = set()
    for module in page.get("modules", []):
        if module.get("name") != "角色CV":
            continue
        for component in module.get("components", []):
            data = json.loads(component.get("data") or "{}")
            content = data.get("rich_text")
            if not isinstance(content, str):
                continue
            for line in BeautifulSoup(content, "html.parser").find_all(("p", "li")):
                match = re.fullmatch(
                    r"中(?:文)?(?:配音|CV)?[：:]\s*([\u3400-\u9fffA-Za-z·]+)",
                    line.get_text("", strip=True),
                )
                if match:
                    actors.add(match[1])
    return actors
