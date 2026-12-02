"""训练用例使用的实验指标记录接口。"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from src.domain.voice_quality import Fields

type MetricLogger = Callable[[dict[str, float], int], None]
type TrainingTracker = Callable[
    [str, Path, Fields], AbstractContextManager[MetricLogger | None]
]
