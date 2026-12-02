"""通过 Uvicorn 启动项目 Web 服务。"""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Thread
from time import monotonic, sleep

import uvicorn

from configs import web_config

ASGI_APP = "src.api.asgi:app"


def run_web(*, host: str | None = None, port: int | None = None) -> None:
    """启动 Uvicorn 并运行到服务停止。

    Args:
        host: 本次启动的监听地址，省略时使用 web.yaml 中的配置。
        port: 本次启动的监听端口，省略时使用 web.yaml 中的配置。
    """
    uvicorn.run(
        ASGI_APP,
        host=web_config.host if host is None else host,
        port=web_config.port if port is None else port,
    )


@contextmanager
def desktop_api_port() -> Iterator[int]:
    """在桌面窗口的生命周期内提供就绪的本地 API 端口。

    Yields:
        操作系统分配的环回监听端口。
    Raises:
        RuntimeError: API 进程线程提前停止或启动超时。
    """
    config = uvicorn.Config(ASGI_APP, host="127.0.0.1", port=0)
    server = uvicorn.Server(config)
    # 由操作系统分配端口，直接把绑定好的套接字交给 Uvicorn。
    with config.bind_socket() as listener:
        port = listener.getsockname()[1]
        thread = Thread(
            target=server.run,
            kwargs={"sockets": [listener]},
            name="desktop-api",
            daemon=True,
        )
        thread.start()
        try:
            deadline = monotonic() + 15
            while not server.started:
                if not thread.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("本地 API 未能启动")
                sleep(0.05)
            yield port
        finally:
            server.should_exit = True
            thread.join(timeout=5)
