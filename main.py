"""项目统一入口，支持桌面悬浮窗、HTTP 服务和终端界面。"""

import sys
from io import TextIOWrapper

from src.launchers.cli import main

if __name__ == "__main__":
    # Windows 重定向的控制台可能使用 GBK，保留日志中无法直接编码的字符。
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, TextIOWrapper):
                stream.reconfigure(errors="backslashreplace")
    sys.exit(main())
