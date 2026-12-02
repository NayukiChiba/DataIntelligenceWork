"""将训练用例指标记录到 SwanLab 实验。"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from configs._loader import read_environment
from src.application.training_tracking import MetricLogger
from src.domain.voice_quality import Fields


@contextmanager
def track_training(
    run_id: str,
    log_dir: Path,
    metadata: Fields,
    *,
    settings: Mapping[str, Any],
    env_file: Path,
    notify: Callable[[str], None],
) -> Iterator[MetricLogger | None]:
    """建立实验并返回逐步指标记录器。

    Args:
        run_id: 本地训练标识，在线续训使用同一实验 ID。
        log_dir: 该次训练的本地 SwanLab 日志目录。
        metadata: 数据清单指纹、训练参数和集合条数。
        settings: SwanLab 项目、工作空间和记录模式。
        env_file: 项目的环境变量文件。
        notify: 训练进度回调。
    Yields:
        指标记录函数。禁用模式下产出 None。
    Raises:
        ValueError: 配置值、日志路径无效或显式在线模式缺少密钥。
    """
    mode, project, workspace = (
        settings["mode"],
        settings["project"],
        settings["workspace"],
    )
    if mode not in ("auto", "online", "offline", "disabled"):
        raise ValueError("SwanLab 模式须为 auto、online、offline 或 disabled")
    if mode == "disabled":
        yield None
        return
    if not isinstance(project, str) or not project.strip():
        raise ValueError("SwanLab 项目名不能为空")
    if workspace is not None and (
        not isinstance(workspace, str) or not workspace.strip()
    ):
        raise ValueError("SwanLab 工作空间须为非空字符串或 null")

    api_key = read_environment(env_file).get("DATA_INTELLIGENCE_SWANLAB_API_KEY")
    if mode == "auto":
        mode = "online" if api_key else "offline"
    if mode == "online" and not api_key:
        raise ValueError("SwanLab 在线模式需要 DATA_INTELLIGENCE_SWANLAB_API_KEY")

    import swanlab

    if log_dir.resolve() != log_dir:
        raise ValueError("SwanLab 日志目录经过重定向")
    log_dir.mkdir(parents=True, exist_ok=True)
    sdk_settings = swanlab.Settings(
        api_key=api_key if mode == "online" else None,
        api_host="https://api.swanlab.cn",
        interactive=False,
        probe=swanlab.Settings.Probe(
            hardware=False,
            runtime=False,
            requirements=False,
            conda=False,
            git=False,
            swanlab=False,
            monitor=False,
        ),
    )
    resume_options = {"id": run_id, "resume": "allow"} if mode == "online" else {}
    with swanlab.init(
        project=project,
        workspace=workspace,
        experiment_name=run_id,
        config=metadata,
        logdir=str(log_dir),
        mode=mode,
        public=False,
        on_online_error="offline",
        settings=sdk_settings,
        **resume_options,
    ) as experiment:
        if experiment.mode == "online":
            notify(f"SwanLab 实验 {experiment.url}")
        else:
            notify(f"SwanLab 本地日志 {log_dir}")
        yield lambda metrics, step: experiment.log(metrics, step=step)
