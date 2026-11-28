"""项目统一入口，支持 HTTP 服务、命令行和终端界面。"""

import sys

from src.launchers.cli import main

if __name__ == "__main__":
    sys.exit(main())
