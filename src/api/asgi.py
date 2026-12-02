"""注册项目 HTTP 接口并导出 FastAPI 的 ASGI 应用。"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from configs import paths
from src.api.acquisition.routes import create_voice_router
from src.api.acquisition.service import create_voice_service
from src.api.training.live_speaker import create_live_speaker_router
from src.application.acquisition.service import VoiceService


def create_app(
    service: VoiceService | None = None, *, frontend_dir: Path = paths.frontend_dist_dir
) -> FastAPI:
    """组装语音接口和浏览器入口，返回 FastAPI 应用。

    Args:
        service: 可选的语音服务，省略时使用项目配置组装。
        frontend_dir: 前端构建目录。目录含 index.html 时挂载静态页面。
    Returns:
        已注册健康检查、语音路由和浏览器入口的 ASGI 应用。
    """
    app = FastAPI(title="从数据到智能", description="原神中文角色语音采集与查询")

    @app.get("/health")
    def get_health() -> dict[str, str]:
        """确认 API 服务已运行。"""
        return {"status": "ok"}

    voice_service = create_voice_service() if service is None else service
    app.include_router(create_voice_router(voice_service))
    app.include_router(create_live_speaker_router())

    # 根路径上的静态挂载会匹配任意路径，因此先注册 API 路由。
    if (frontend_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
        return app

    @app.get("/", include_in_schema=False)
    def open_docs() -> RedirectResponse:
        """将浏览器引导到交互式 API 文档。"""
        return RedirectResponse("/docs")

    return app


app = create_app()
