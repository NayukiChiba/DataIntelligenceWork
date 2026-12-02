"""检查项目的 CLI、HTTP 和终端界面入口。"""

import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.widgets import DataTable

from configs.configs import PROJECT_ROOT
from src.api import create_voice_service
from src.api.asgi import create_app
from src.launchers.arguments import build_parser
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
            "analyze-data",
            "train-speaker",
            "train-live-speaker",
            "predict-speaker",
        )
    )


def test_default_and_explicit_web_forms_share_options() -> None:
    """直接指定 Web 监听参数和使用 serve 时共享参数定义。"""
    parser = build_parser()
    implicit = parser.parse_args(["--host", "localhost", "--port", "9000"])
    explicit = parser.parse_args(["--host", "localhost", "serve", "--port", "9000"])
    assert (implicit.command, implicit.host, implicit.port) == (None, "localhost", 9000)
    assert (explicit.command, explicit.host, explicit.port) == (
        "serve",
        "localhost",
        9000,
    )


def test_windows_default_opens_desktop_and_web_options_skip_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证统一入口的桌面默认行为和独立 Web 路由。"""
    from src.launchers import cli, desktop, web

    web_calls = []
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(desktop, "run_desktop", lambda: 42)
    monkeypatch.setattr(web, "run_web", lambda **kwargs: web_calls.append(kwargs))

    assert cli.main([]) == 42
    assert cli.main(["serve"]) == 0
    assert cli.main(["--port", "9000"]) == 0
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="linux"))
    assert cli.main([]) == 0
    assert web_calls == [
        {"host": None, "port": None},
        {"host": None, "port": 9000},
        {"host": None, "port": None},
    ]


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
    assert "get" in paths["/api/speaker/live/settings"]
    assert "post" in paths["/api/speaker/live"]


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
