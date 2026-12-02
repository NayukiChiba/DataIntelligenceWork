"""加载项目 YAML，并导出已解析的运行时配置。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yaml import safe_load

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


@dataclass(frozen=True)
class ApiConfig:
    """HTTP 服务的默认监听配置。

    Attributes:
        host: 服务监听的主机名或 IP 地址。
        port: 服务监听端口，取值范围为 1 到 65535。
    """

    host: str
    port: int

    def __post_init__(self) -> None:
        """校验 HTTP 监听地址和端口。

        Raises:
            ValueError: 监听地址为空或端口超出范围。
        """
        if not self.host.strip() or not 1 <= self.port <= 65535:
            raise ValueError("app.yaml 中的 API 监听地址或端口无效")


@dataclass(frozen=True)
class VoiceConfig:
    """角色词条、英文名和音频的采集配置。

    Attributes:
        observatory_page_api: 观测枢公开词条接口的 URL。
        observatory_index_id: 观测枢角色索引的词条 ID。
        character_names_origin: 中英文角色及台词元数据的根 URL。
        character_names_fallbacks: 上游未提供时使用的已确认中文名与英文名映射。
        user_agent: 网络请求使用的 User-Agent 请求头。
        page_delay_seconds: 请求在线词条前等待的秒数。
        page_timeout_seconds: 词条和角色名称元数据请求的超时时间，单位为秒。
        audio_delay_seconds: 下载缺失的原始音频前等待的秒数。
        audio_timeout_seconds: 每次音频请求的超时时间，单位为秒。
        download_workers: 并发准备音频的工作线程数。
        blocked_statuses: 触发暂停远程采集的 HTTP 状态码。
    """

    observatory_page_api: str
    observatory_index_id: int
    character_names_origin: str
    user_agent: str
    page_delay_seconds: float
    page_timeout_seconds: float
    audio_delay_seconds: float
    audio_timeout_seconds: float
    download_workers: int
    blocked_statuses: tuple[int, ...]
    character_names_fallbacks: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """校验请求间隔、超时和下载并发数。

        Raises:
            ValueError: 请求间隔为负，或超时和并发数不为正。
        """
        if min(self.page_delay_seconds, self.audio_delay_seconds) < 0:
            raise ValueError("app.yaml 中的请求间隔不能小于零")
        if (
            min(
                self.page_timeout_seconds,
                self.audio_timeout_seconds,
                self.download_workers,
            )
            <= 0
        ):
            raise ValueError("app.yaml 中的请求超时和下载并发数必须大于零")


@dataclass(frozen=True)
class AlignmentConfig:
    """对话切分模型和文字对齐的运行参数。

    Attributes:
        model_origin: 固定版本的 ONNX 模型及词表下载地址。
        model_sha256: 模型文件的 SHA-256 指纹。
        tokens_sha256: 词表文件的 SHA-256 指纹。
        model_threads: 本地语音识别使用的 CPU 线程数。
        batch_size: 每批处理的原始对话录音数。
        clip_match_threshold: 整段录音需要达到的最低文字匹配率。
        turn_match_threshold: 每轮台词需要达到的最低文字匹配率。
        padding_ms: 切分边界可补留的静音时间，单位为毫秒。
        min_segment_ms: 自动导出的切片最短时长，单位为毫秒。
    """

    model_origin: str
    model_sha256: str
    tokens_sha256: str
    model_threads: int
    batch_size: int
    clip_match_threshold: float
    turn_match_threshold: float
    padding_ms: int
    min_segment_ms: int

    def __post_init__(self) -> None:
        """校验识别、批处理和切分阈值。

        Raises:
            ValueError: 模型指纹、线程、时长或匹配阈值无效。
        """
        if any(
            len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
            for value in (self.model_sha256, self.tokens_sha256)
        ):
            raise ValueError("模型和词表需要有效的 SHA-256 指纹")
        if (
            min(self.model_threads, self.batch_size, self.min_segment_ms) <= 0
            or self.padding_ms < 0
        ):
            raise ValueError("线程数、批次大小和切片时长必须有效")
        if not all(
            0 < ratio <= 1
            for ratio in (self.clip_match_threshold, self.turn_match_threshold)
        ):
            raise ValueError("对话匹配阈值必须在 (0, 1] 内")


@dataclass(frozen=True)
class QualityConfig:
    """全量音频检查和分层试听抽样的配置。

    Attributes:
        seed: 可复现抽样使用的随机种子。
        raw_samples: 原始单人录音的试听名额。
        aligned_samples_per_bucket: 每个角色在每类对齐切片中的试听名额。
        review_samples_per_reason: 每类待复核原因的试听名额。
        short_duration_thresholds_ms: 递增的累计短音频统计阈值，单位为毫秒。
        decode_workers: 同时运行的音频解码进程数。
        decode_timeout_seconds: 单个音频的解码超时时间，单位为秒。
    """

    seed: int
    raw_samples: int
    aligned_samples_per_bucket: int
    review_samples_per_reason: int
    short_duration_thresholds_ms: tuple[int, ...]
    decode_workers: int
    decode_timeout_seconds: int

    def __post_init__(self) -> None:
        """校验抽样名额、统计阈值和解码资源参数。"""
        counts = (
            self.raw_samples,
            self.aligned_samples_per_bucket,
            self.review_samples_per_reason,
        )
        thresholds = self.short_duration_thresholds_ms
        if type(self.seed) is not int or any(
            type(value) is not int or value < 0 for value in counts
        ):
            raise ValueError("质量分析的种子必须是整数，抽样名额必须是非负整数")
        if not thresholds or any(
            type(value) is not int or value <= 0 for value in thresholds
        ):
            raise ValueError("短音频统计阈值必须是正整数毫秒")
        if tuple(sorted(set(thresholds))) != thresholds:
            raise ValueError("短音频统计阈值必须严格递增")
        if any(
            type(value) is not int or value <= 0
            for value in (self.decode_workers, self.decode_timeout_seconds)
        ):
            raise ValueError("质量分析的解码进程数和超时必须是正整数")


@dataclass(frozen=True)
class SamplePreparationConfig:
    """说话人识别样本的筛选、标准化和划分配置。

    Attributes:
        sample_rate_hz: 导出音频的采样率，单位为赫兹。
        min_duration_ms: 音频的最短允许时长，单位为毫秒。
        clip_match_threshold: 对齐候选的整段文字匹配率下限。
        turn_match_threshold: 对齐候选的逐轮文字匹配率下限。
        validation_ratio: 验证集的目标样本比例。
        test_ratio: 测试集的目标样本比例。
        seed: 控制同等候选划分顺序的随机种子。
    """

    sample_rate_hz: int
    min_duration_ms: int
    clip_match_threshold: float
    turn_match_threshold: float
    validation_ratio: float
    test_ratio: float
    seed: int

    def __post_init__(self) -> None:
        """校验音频参数、匹配门槛和划分目标。"""
        integers = (self.sample_rate_hz, self.min_duration_ms)
        if any(type(value) is not int or value <= 0 for value in integers):
            raise ValueError("样本采样率和最短时长必须是正整数")
        if type(self.seed) is not int:
            raise ValueError("样本划分种子必须是整数")
        if not all(
            0 <= value <= 1
            for value in (self.clip_match_threshold, self.turn_match_threshold)
        ):
            raise ValueError("样本对齐门槛必须在 [0, 1] 内")
        if not (
            0 < self.validation_ratio < 1
            and 0 < self.test_ratio < 1
            and self.validation_ratio + self.test_ratio < 1
        ):
            raise ValueError("验证集、测试集目标比例须为正，且总和小于 1")


@dataclass(frozen=True)
class SpeakerTrainingConfig:
    """说话人 CNN 的特征、优化和调用配置。

    Attributes:
        sample_rate_hz: 输入音频的采样率，单位为赫兹。
        window_seconds: 模型处理的窗口长度，单位为秒。
        n_mels: Mel 频带数。
        n_fft: FFT 点数。
        win_length: 分析帧的采样点数。
        hop_length: 相邻帧的采样点间隔。
        seed: 初始化、打乱及音频裁剪的随机种子。
        batch_size: 每批窗口数。
        epochs: 最大训练轮次。
        patience: 验证 Macro-F1 连续不提升时允许的轮次数。
        learning_rate: AdamW 初始学习率。
        weight_decay: AdamW 权重衰减。
        confidence_threshold: 调用时接受角色预测的最低置信度。
        device: 计算设备，可为 auto、cuda 或 cpu。
    """

    sample_rate_hz: int
    window_seconds: int
    n_mels: int
    n_fft: int
    win_length: int
    hop_length: int
    seed: int
    batch_size: int
    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    confidence_threshold: float
    device: str

    def __post_init__(self) -> None:
        """校验卷积输入、训练轮次和置信度参数。"""
        integers = (
            self.sample_rate_hz,
            self.window_seconds,
            self.n_mels,
            self.n_fft,
            self.win_length,
            self.hop_length,
            self.batch_size,
            self.epochs,
            self.patience,
        )
        if any(type(value) is not int or value <= 0 for value in integers):
            raise ValueError("说话人训练的特征尺寸及轮次必须为正整数")
        if not (
            0 < self.hop_length <= self.win_length <= self.n_fft
            and self.n_mels >= 8
            and self.sample_rate_hz >= self.n_fft + 7 * self.hop_length
        ):
            raise ValueError("Log-Mel 参数不满足三层卷积的输入要求")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("训练种子必须为非负整数")
        if not (self.learning_rate > 0 and self.weight_decay >= 0):
            raise ValueError("学习率须为正，权重衰减须为非负")
        if not 0 <= self.confidence_threshold <= 1 or self.device not in (
            "auto",
            "cuda",
            "cpu",
        ):
            raise ValueError("置信度须在 [0, 1] 内，设备须为 auto、cuda 或 cpu")


@dataclass(frozen=True)
class AppConfig:
    """从应用 YAML 读取的运行时配置。

    Attributes:
        api: HTTP 服务的监听配置。
        voices: 角色词条、英文名和音频的采集配置。
        alignment: 对话对齐和音频切分配置。
        quality: 音频质量分析和试听抽样配置。
        sample_preparation: 说话人识别样本的处理配置。
        speaker_training: 说话人 CNN 的训练和调用配置。
    """

    api: ApiConfig
    voices: VoiceConfig
    alignment: AlignmentConfig
    quality: QualityConfig
    sample_preparation: SamplePreparationConfig
    speaker_training: SpeakerTrainingConfig


def load_yaml(filename: str, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """读取一个 YAML 配置文件，检查根节点格式。"""
    with (config_dir / filename).open(encoding="utf-8") as file:
        content = safe_load(file)
    if not isinstance(content, dict):
        raise ValueError(f"{filename} 的根节点必须是配置映射")
    return content


def load_paths() -> PathsConfig:
    """以仓库根目录解析 YAML 中的相对路径。"""
    paths = load_yaml("paths.yaml")
    saved_dir = paths.pop("saved_wiki_pages_dir", None)
    return PathsConfig(
        **{key: (PROJECT_ROOT / value).resolve() for key, value in paths.items()},
        saved_wiki_pages_dir=(PROJECT_ROOT / saved_dir).resolve()
        if saved_dir is not None
        else None,
    )


def load_app_config(config_dir: Path = CONFIG_DIR) -> AppConfig:
    """把应用 YAML 装载为各模块可直接使用的配置对象。"""
    config = load_yaml("app.yaml", config_dir)
    voices = config["voices"]
    voices["blocked_statuses"] = tuple(voices["blocked_statuses"])
    quality = config["quality"]
    quality["short_duration_thresholds_ms"] = tuple(
        quality["short_duration_thresholds_ms"]
    )
    return AppConfig(
        api=ApiConfig(**config["api"]),
        voices=VoiceConfig(**voices),
        alignment=AlignmentConfig(**config["alignment"]),
        quality=QualityConfig(**quality),
        sample_preparation=SamplePreparationConfig(**config["sample_preparation"]),
        speaker_training=SpeakerTrainingConfig(**config["speaker_training"]),
    )


PATHS = load_paths()
APP_CONFIG = load_app_config(PATHS.config_dir)
