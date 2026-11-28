"""通过 Uvicorn 启动项目 Web 服务。"""

import uvicorn

from configs.configs import APP_CONFIG
from src.api.main import app


def run_web(*, host: str | None = None, port: int | None = None) -> None:
    """按配置监听地址和端口，命令行参数可覆盖默认值。"""
    uvicorn.run(
        app,
        host=APP_CONFIG.api.host if host is None else host,
        port=APP_CONFIG.api.port if port is None else port,
    )
