"""项目统一入口，支持桌面悬浮窗、HTTP 服务和终端界面。"""

import sys

from src.launchers.cli import main

if __name__ == "__main__":
    sys.exit(main())
