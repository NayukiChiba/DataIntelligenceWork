"""从中英文游戏元数据获取角色名和对话说话人名。"""

import gzip
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from configs.configs import VoiceConfig
from src.application.acquisition.contracts import CharacterNames, VoiceSourceError
from src.infrastructure.common.atomic_file import write_file

SPEAKER_PREFIX = re.compile(r"^\s*([^\n:：]{1,32})\s*[:：]", re.M)
CHINESE_NAME = re.compile(r"[\u3400-\u9fff·]{1,16}")
ENGLISH_NAME = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9 .’'-]{0,63}")


class GenshinCharacterNames:
    """从公开游戏元数据或指定的快照取得角色名称。

    Attributes:
        snapshot_path: 保存中文名到英文名映射的原始数据路径。
        settings: 控制请求超时和请求头的采集配置。
        origin: 中英文角色及语音元数据的根 URL。
    """

    def __init__(self, snapshot_path: Path, settings: VoiceConfig) -> None:
        """配置名称数据的快照位置和远程来源。

        Args:
            snapshot_path: 保存已解析角色名称映射的 JSON 路径。
            settings: 提供远程地址和请求参数的采集配置。
        """
        self.snapshot_path = snapshot_path
        self.settings = settings
        self.origin = settings.character_names_origin

    def read_names(
        self, *, offline: bool, saved_dir: Path | None = None
    ) -> CharacterNames:
        """读取角色名称，并用已确认的映射补充上游缺项。

        Args:
            offline: 是否从已保存的原始数据重放。
            saved_dir: 显式导入词条及名称映射的目录。

        Returns:
            本次采集使用的名称映射和可恢复的问题。
        """
        if saved_dir is not None:
            imported = saved_dir / self.snapshot_path.name
            catalog = self._read_snapshot(
                imported if imported.is_file() else self.snapshot_path
            )
            if imported.is_file() and catalog.names:
                self._write_snapshot(catalog.names)
        elif offline:
            catalog = self._read_snapshot(self.snapshot_path)
        else:
            catalog = self._fetch_catalog()
        return CharacterNames(
            {**self.settings.character_names_fallbacks, **catalog.names},
            catalog.warning,
        )

    def _read_snapshot(self, path: Path) -> CharacterNames:
        """读取此次明确选用的名称映射。"""
        try:
            data = json.loads(path.read_bytes())
            if not isinstance(data, dict):
                raise ValueError("角色名称文件须包含中文到英文的映射")
            names = {
                name: label
                for name, label in data.items()
                if isinstance(label, str) and ENGLISH_NAME.fullmatch(label)
            }
            if not names:
                raise ValueError("角色名称文件没有有效映射")
            return CharacterNames(names)
        except (OSError, ValueError) as error:
            return CharacterNames({}, f"无法读取英文角色名称快照 {path}：{error}")

    def _fetch_catalog(self) -> CharacterNames:
        """通过固定的取数规则生成一次新的名称快照。"""
        try:
            english, chinese = self.fetch_pair("characters")
            playable = match_playable_names(english, chinese)
            if not playable:
                raise ValueError("双语角色数据中未找到可对齐的角色 ID")
        except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
            raise VoiceSourceError(f"获取英文角色名失败：{error}") from error

        names = dict(playable)
        try:
            english_voices, chinese_voices = self.fetch_pair("voiceovers")
            names.update(match_dialogue_names(english_voices, chinese_voices, playable))
        except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
            self._write_snapshot(names)
            return CharacterNames(names, f"获取对话说话人英文名失败：{error}")

        self._write_snapshot(names)
        return CharacterNames(names)

    def _write_snapshot(self, names: dict[str, str]) -> None:
        """将提供给离线重放的名称映射作为原始数据保存。"""
        write_file(
            self.snapshot_path,
            json.dumps(names, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )

    def fetch_pair(self, folder: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """并行读取同一类元数据的两个语种。

        Args:
            folder: 元数据类别，例如 characters 或 voiceovers。

        Returns:
            依次包含英文和简体中文数据的二元组。

        Raises:
            OSError: 请求失败或压缩内容无法读取。
            ValueError: 收到的数据无法解析为 JSON。
            KeyError: 数据结构缺少所请求的语种或类别。
        """
        with ThreadPoolExecutor(max_workers=2) as executor:
            english = executor.submit(self.fetch_language, "English", folder)
            chinese = executor.submit(self.fetch_language, "ChineseSimplified", folder)
            return english.result(), chinese.result()

    def fetch_language(self, language: str, folder: str) -> dict[str, Any]:
        """读取并解压一个语种的公开元数据。

        Args:
            language: 上游语种标识，例如 English 或 ChineseSimplified。
            folder: 所请求的元数据类别。

        Returns:
            所选语种和类别下的条目映射。

        Raises:
            OSError: 请求失败或压缩内容无法读取。
            ValueError: 收到的数据无法解析为 JSON。
            KeyError: 响应缺少所选语种或类别。
        """
        url = urljoin(
            self.origin.rstrip("/") + "/", f"{language.lower()}-{folder}.min.json.gzip"
        )
        request = Request(url, headers={"User-Agent": self.settings.user_agent})
        with urlopen(request, timeout=self.settings.page_timeout_seconds) as response:
            data = json.loads(gzip.decompress(response.read()))
        return data["data"][language][folder]


def match_playable_names(
    english: dict[str, Any], chinese: dict[str, Any]
) -> dict[str, str]:
    """按游戏角色 ID 对齐可玩角色的中文名和英文名。"""
    by_id = {
        row["id"]: row["name"]
        for row in english.values()
        if ENGLISH_NAME.fullmatch(row["name"])
    }
    return {
        row["name"]: by_id[row["id"]] for row in chinese.values() if row["id"] in by_id
    }


def match_dialogue_names(
    english: dict[str, Any], chinese: dict[str, Any], known_names: dict[str, str]
) -> dict[str, str]:
    """从同 ID 双语台词一致出现的说话人前缀提取对话角色名。"""
    evidence: dict[str, Counter[str]] = defaultdict(Counter)
    for key in chinese.keys() & english.keys():
        english_lines = {
            row["voicelineId"]: row["description"]
            for row in english[key].get("friendLines", [])
        }
        for row in chinese[key].get("friendLines", []):
            cn_names = [
                name.strip() for name in SPEAKER_PREFIX.findall(row["description"])
            ]
            en_text = english_lines.get(row["voicelineId"], "")
            en_names = [name.strip() for name in SPEAKER_PREFIX.findall(en_text)]
            if len(cn_names) != len(en_names) or len(cn_names) < 2:
                continue
            pairs = set(zip(cn_names, en_names))
            if any(
                name in known_names and known_names[name] != label
                for name, label in pairs
            ):
                continue
            for name, label in pairs:
                if (
                    CHINESE_NAME.fullmatch(name)
                    and ENGLISH_NAME.fullmatch(label)
                    and name not in known_names
                ):
                    evidence[name][label] += 1

    return {
        name: next(iter(candidates))
        for name, candidates in evidence.items()
        if len(candidates) == 1 and candidates.total() >= 2
    }
