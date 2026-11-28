"""原子写入缓存与数据文件。"""

import time
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_file(path: Path, data: str | bytes) -> None:
    """用同目录临时文件替换目标，避免留下未写完的缓存或音频。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        # Windows 上，查询接口短暂打开清单时可能阻止替换。
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
