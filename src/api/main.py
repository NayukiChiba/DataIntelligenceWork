"""注册项目 HTTP 接口并导出 FastAPI 的 ASGI 应用。"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from configs.configs import PATHS
from src.api import VoiceService, create_voice_service
from src.api.voice_routes import create_voice_router


def create_app(
    service: VoiceService | None = None, *, frontend_dir: Path = PATHS.frontend_dist_dir
) -> FastAPI:
    """创建应用并注册所有对外接口。"""
    app = FastAPI(title="从数据到智能", description="原神中文角色语音采集与查询")

    @app.get("/health", name="getHealth")
    def get_health() -> dict[str, str]:
        """确认 API 服务已运行。"""
        return {"status": "ok"}

    app.include_router(
        create_voice_router(service if service is not None else create_voice_service())
    )
    if (frontend_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    else:

        @app.get("/", include_in_schema=False)
        def open_docs() -> RedirectResponse:
            """无前端构建产物时，将浏览器引导到交互式 API 文档。"""
            return RedirectResponse("/docs")

    return app


app = create_app()
