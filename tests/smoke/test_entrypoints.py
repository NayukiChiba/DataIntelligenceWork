"""检查项目的 CLI、HTTP 和终端界面入口。"""

import asyncio
import subprocess
import sys
from pathlib import Path

from textual.widgets import DataTable

from configs.configs import PROJECT_ROOT
from src.api import create_voice_service
from src.api.main import create_app
from src.launchers.tui import VoiceTui


def test_cli_help_lists_subcommands() -> None:
    """统一入口能输出所有主要子命令。"""
    result = subprocess.run(
        [sys.executable, "-m", "main", "-h"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )

    assert result.returncode == 0, result.stderr
    assert all(
        command in result.stdout
        for command in (
            "serve",
            "tui",
            "collect",
            "split-dialogues",
            "analyze-quality",
            "prepare-samples",
        )
    )


def test_http_app_registers_core_routes(tmp_path: Path) -> None:
    """HTTP 应用可以使用空数据目录生成 OpenAPI。"""
    app = create_app(create_voice_service(tmp_path), frontend_dir=tmp_path / "frontend")

    paths = app.openapi()["paths"]
    assert "get" in paths["/health"]
    assert "get" in paths["/api/voices"]
    assert "get" in paths["/api/voices/coverage"]
    assert (
        paths["/api/voices/{voice_id}/audio"]["get"]["parameters"][0]["name"]
        == "voice_id"
    )
    assert "post" in paths["/api/voices/collect"]


def test_tui_starts_with_empty_dataset(tmp_path: Path) -> None:
    """数据目录尚为空时，终端界面仍可启动和退出。"""
    app = VoiceTui(create_voice_service(tmp_path))

    async def open_tui() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            table = app.query_one(DataTable)
            assert table.row_count == 0
            table.focus()
            await pilot.press("q")

    asyncio.run(open_tui())
