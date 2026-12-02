"""通过 Uvicorn 启动项目 Web 服务。"""

import uvicorn

from configs import web_config
from src.api.asgi import app


def run_web(*, host: str | None = None, port: int | None = None) -> None:
    """启动 Uvicorn 并运行到服务停止。

    Args:
        host: 本次启动的监听地址，省略时使用 web.yaml 中的配置。
        port: 本次启动的监听端口，省略时使用 web.yaml 中的配置。
    """
    uvicorn.run(
        app,
        host=web_config.host if host is None else host,
        port=web_config.port if port is None else port,
    )
