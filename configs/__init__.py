"""从项目配置目录加载并导出各模块配置。"""

from ._loader import load_config
from .configs import PATHS as paths

swanlab_config = load_config(
    "swanlab.yaml", paths=paths, env_prefix="DATA_INTELLIGENCE_SWANLAB_"
)

__all__ = ["paths", "swanlab_config"]
