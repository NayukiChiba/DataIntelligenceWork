"""准备桌面前端并启动与本地 API 同生命周期的悬浮窗。"""

import os
import shutil
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path

from filelock import FileLock

from configs.configs import PROJECT_ROOT
from src.launchers.web import desktop_api_port


def run_desktop() -> int:
    """运行桌面悬浮窗，窗口关闭后停止本地 API。

    Returns:
        桌面程序的退出码，启动失败为 1，终端中断为 130。
    """
    root = PROJECT_ROOT
    manifest = root / "desktop" / "Cargo.toml"
    try:
        cargo = shutil.which("cargo")
        if cargo is None:
            raise RuntimeError("请先安装 Rust MSVC 工具链，并将 cargo 加入 PATH。")
        prepare_dashboard(root / "dashboard", manifest.parent / "target")
        with desktop_api_port() as port:
            return subprocess.run(
                [cargo, "run", "--locked", "--manifest-path", str(manifest)],
                cwd=root,
                env={**os.environ, "DATA_INTELLIGENCE_DESKTOP_PORT": str(port)},
                check=False,
            ).returncode
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"悬浮窗启动失败：{error}", file=sys.stderr)
        return 1


def prepare_dashboard(dashboard: Path, build_dir: Path) -> None:
    """根据依赖锁和源码指纹准备 Tauri 需要的前端产物。

    Args:
        dashboard: Vue 前端源码目录。
        build_dir: 保存构建状态和互斥锁的 Rust 构建目录。
    """
    build_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(build_dir / "dashboard.lock"):
        manifests = [dashboard / "package.json", dashboard / "package-lock.json"]
        dep_stamp = dashboard / "node_modules" / ".desktop-dependencies"
        build_stamp = build_dir / "dashboard-build"
        dep_digest = _fingerprint(dashboard, manifests)
        inputs = [
            *manifests,
            dashboard / "index.html",
            dashboard / "vite.config.js",
            *sorted(path for path in (dashboard / "src").rglob("*") if path.is_file()),
        ]
        build_digest = _fingerprint(dashboard, inputs)
        dist = dashboard / "dist"
        needs_install = not (
            _stamp_matches(dep_stamp, dep_digest)
            and (dashboard / "node_modules" / "vite" / "package.json").is_file()
        )
        needs_build = (
            needs_install
            or not _stamp_matches(build_stamp, build_digest)
            or not (dist / "index.html").is_file()
            or not any((dist / "assets").glob("*.js"))
        )
        if not needs_build:
            return

        npm = shutil.which("npm.cmd")
        if npm is None:
            raise RuntimeError("请先安装 Node.js，并将 npm 加入 PATH。")
        if needs_install:
            print("正在安装前端依赖。", flush=True)
            subprocess.run(
                [npm, "ci", "--include=dev", "--no-audit", "--no-fund"],
                cwd=dashboard,
                check=True,
            )
            dep_stamp.write_text(dep_digest, encoding="ascii")
        print("正在构建悬浮窗界面。", flush=True)
        subprocess.run([npm, "run", "build"], cwd=dashboard, check=True)
        build_stamp.write_text(build_digest, encoding="ascii")


def _stamp_matches(path: Path, digest: str) -> bool:
    """判断构建状态是否对应当前指纹，缺少记录时需要构建。"""
    try:
        return path.read_text(encoding="ascii") == digest
    except (FileNotFoundError, UnicodeError):
        return False


def _fingerprint(root: Path, sources: list[Path]) -> str:
    """计算包含相对路径与内容的稳定指纹。"""
    digest = sha256()
    for path in sources:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        with path.open("rb") as handle:
            digest.update(file_digest(handle, "sha256").digest())
    return digest.hexdigest()
