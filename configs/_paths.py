"""声明运行路径及数据集和产物的固定布局。"""

from dataclasses import dataclass
from pathlib import Path

# 以配置包位置定位仓库，CLI 从不同工作目录调用时也能找到输入。
CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CONFIG_DIR.parent


@dataclass(frozen=True)
class VoiceDataPaths:
    """同一语音数据集各阶段的固定目录布局。

    Attributes:
        root_dir: 包含 raw、interim 和 processed 的数据集根目录。
    """

    root_dir: Path

    @property
    def raw_dir(self) -> Path:
        """返回采集音频、原始标注和词条快照目录。"""
        return self.root_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        """返回切片、质量检查和中间处理结果目录。"""
        return self.root_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        """返回正式训练、验证和测试样本目录。"""
        return self.root_dir / "processed"

    @property
    def segments_dir(self) -> Path:
        """返回逐轮切片的默认输出目录。"""
        return self.interim_dir / "segments"

    @property
    def quality_dir(self) -> Path:
        """返回质量报告和复核记录目录。"""
        return self.interim_dir / "quality"

    @property
    def models_dir(self) -> Path:
        """返回按配置指纹校验的预训练模型目录。"""
        return self.interim_dir / "models"


@dataclass(frozen=True)
class OutputPaths:
    """本地分析、训练和课程材料的输出布局。

    Attributes:
        root_dir: 所有本地产物的根目录。
    """

    root_dir: Path

    @property
    def figures_dir(self) -> Path:
        """返回图表目录。"""
        return self.root_dir / "figures"

    @property
    def reports_dir(self) -> Path:
        """返回报告与课件目录。"""
        return self.root_dir / "reports"

    @property
    def weights_dir(self) -> Path:
        """返回模型权重目录。"""
        return self.root_dir / "weights"

    @property
    def videos_dir(self) -> Path:
        """返回录屏和演示视频目录。"""
        return self.root_dir / "videos"


@dataclass(frozen=True)
class PathsConfig:
    """以仓库根目录解析的运行时路径。

    Attributes:
        config_dir: 各模块 YAML 所在的目录。
        env_file: 项目本地环境变量文件。
        voice_dataset_dir: 语音数据集根目录。
        saved_wiki_pages_dir: 本地词条 JSON 导入目录，未配置时为 None。
        frontend_dist_dir: 向 Web 服务提供静态页面的前端构建目录。
        outputs_dir: 图表、课程材料、模型权重和演示视频的输出根目录。
    """

    config_dir: Path
    env_file: Path
    voice_dataset_dir: Path
    saved_wiki_pages_dir: Path | None
    frontend_dist_dir: Path
    outputs_dir: Path

    @property
    def voice_data(self) -> VoiceDataPaths:
        """返回语音数据集在各处理阶段的目录。"""
        return VoiceDataPaths(self.voice_dataset_dir)

    @property
    def outputs(self) -> OutputPaths:
        """返回各类本地产物的输出目录。"""
        return OutputPaths(self.outputs_dir)
