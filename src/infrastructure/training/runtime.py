"""提供训练和调用共用的设备选择和批量前向计算。"""

import torch

from src.infrastructure.training.speaker_cnn import SpeakerCnn
from src.infrastructure.training.speaker_features import LogMelFrontend

type AudioWindow = tuple[torch.Tensor, int]


def select_device(requested: str) -> torch.device:
    """选择训练或调用使用的计算设备。

    Args:
        requested: 计算设备，可为 auto、cuda 或 cpu。
    Returns:
        PyTorch 设备。auto 优先选择可用的 CUDA。
    Raises:
        RuntimeError: 显式要求 CUDA 但当前环境无可用 GPU。
    """
    if requested == "cpu":
        return torch.device("cpu")
    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("配置要求使用 CUDA，但 PyTorch 没有检测到可用 GPU")
    return torch.device("cuda" if available else "cpu")


def batch_logits(
    model: SpeakerCnn,
    frontend: LogMelFrontend,
    windows: list[AudioWindow],
    device: torch.device,
) -> torch.Tensor:
    """成批提取 Log-Mel，并按有效帧计算分类 logits。

    Args:
        model: 已加载到目标设备的说话人分类器。
        frontend: 提取 Log-Mel 特征的前端。
        windows: 本批音频张量及各窗口的有效采样点数。
        device: 执行前向计算的设备。
    Returns:
        按输入顺序排列的浮点分类 logits。
    """
    waveforms, lengths = zip(*windows, strict=True)
    audio = torch.stack(waveforms).to(device)
    features, frames = frontend(audio, torch.tensor(lengths, device=device))
    if device.type == "cuda":
        features = features.contiguous(memory_format=torch.channels_last)
    with torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        return model(features, frames).float()
