"""提供训练和调用共用的设备选择。"""

import torch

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
