"""接收本地桌面端的内存 PCM 窗口并返回角色预测。"""

import json
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from configs import (
    acquisition_config,
    live_speaker_config,
    paths,
    speaker_training_config,
)
from src.application.training.live_speaker import LiveState, recognize_live_pcm

if TYPE_CHECKING:
    from src.infrastructure.training.predictor import PcmSpeakerScorer

PCM_SAMPLE_WIDTH_BYTES = 2


class LiveSettings(BaseModel):
    """原生客户端读取的 PCM 契约及滚动采样设置。

    Attributes:
        sample_rate_hz: 小端单声道 PCM 的采样率。
        window_ms: 推荐的识别窗口时长。
        hop_ms: 桌面端每次提交音频的间隔。
    """

    sample_rate_hz: int
    window_ms: int
    hop_ms: int


class LiveResponse(BaseModel):
    """向客户端发布当前角色或待确认状态。

    Attributes:
        state: 本窗识别状态。
        speaker_en: 已通过阈值的英文角色标签。
        speaker_name: 已知的角色中文名。
        confidence: 本窗最高类别分数。
        model_run: 产生本次预测的权重版本。
    """

    state: LiveState
    speaker_en: str | None
    speaker_name: str | None
    confidence: float | None
    model_run: str | None


class LiveModel:
    """在同一服务进程内保留最近完成的说话人模型。"""

    def __init__(self) -> None:
        self._lock = Lock()
        self._checkpoint: Path | None = None
        self._scorer: PcmSpeakerScorer | None = None

    def score(self, pcm: bytes) -> tuple[str, float, str]:
        """串行调用模型，训练发布新权重后在下一请求重新加载。"""
        from src.infrastructure.training.predictor import (
            PcmSpeakerScorer,
            load_speaker_checkpoint,
        )
        from src.infrastructure.training.speaker_artifacts import latest_checkpoint

        if not self._lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="模型正在处理另一段音频")
        try:
            path = latest_checkpoint(paths.outputs)
            if self._scorer is None or self._checkpoint != path:
                checkpoint, settings = load_speaker_checkpoint(path)
                if settings.sample_rate_hz != speaker_training_config.sample_rate_hz:
                    raise ValueError("当前权重的采样率与实时接口配置不一致")
                self._scorer = PcmSpeakerScorer(
                    checkpoint, settings, speaker_training_config.device
                )
                self._checkpoint = path
            label, confidence = self._scorer.score(pcm)
            return label, confidence, path.parent.name
        finally:
            self._lock.release()


def create_live_speaker_router() -> APIRouter:
    """注册本地系统音频识别 API。"""
    router = APIRouter(prefix="/api/speaker/live", tags=["实时说话人"])
    model = LiveModel()
    settings = LiveSettings(
        sample_rate_hz=speaker_training_config.sample_rate_hz,
        window_ms=live_speaker_config.window_ms,
        hop_ms=live_speaker_config.hop_ms,
    )
    min_bytes = settings.sample_rate_hz * PCM_SAMPLE_WIDTH_BYTES
    max_bytes = min_bytes * 4

    @router.get("/settings")
    def get_live_settings() -> LiveSettings:
        """返回系统回环客户端的采样与窗口参数。"""
        return settings

    @router.post(
        "",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/octet-stream": {
                        "schema": {"type": "string", "format": "binary"}
                    }
                },
            }
        },
    )
    async def identify_live_speaker(request: Request) -> LiveResponse:
        """识别 1 至 4 秒的小端 16 位单声道 PCM。"""
        content_type = request.headers.get("content-type", "").partition(";")[0]
        if content_type.strip().lower() != "application/octet-stream":
            raise HTTPException(status_code=415, detail="请提交原始 PCM 字节")
        pcm = bytearray()
        async for chunk in request.stream():
            if len(pcm) + len(chunk) > max_bytes:
                raise HTTPException(status_code=413, detail="音频窗口超过 4 秒")
            pcm.extend(chunk)
        if len(pcm) < min_bytes or len(pcm) % PCM_SAMPLE_WIDTH_BYTES:
            raise HTTPException(
                status_code=422, detail="音频至少 1 秒，且须对齐 16 位采样点"
            )
        try:
            result = await run_in_threadpool(
                recognize_live_pcm,
                bytes(pcm),
                rms_floor=live_speaker_config.rms_floor,
                threshold=speaker_training_config.confidence_threshold,
                score=model.score,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise HTTPException(
                status_code=503, detail="实时推理需要可用的本地最佳权重和运行设备"
            ) from error
        return LiveResponse(
            state=result.state,
            speaker_en=result.speaker_en,
            speaker_name=lookup_speaker_name(result.speaker_en),
            confidence=result.confidence,
            model_run=result.model_run,
        )

    return router


def lookup_speaker_name(label: str | None) -> str | None:
    """从项目已采集的名称映射中查找中文显示名。"""
    if label is None:
        return None
    source = paths.voice_data.raw_dir / "sources" / "character_names.json"
    try:
        names = json.loads(source.read_bytes())
    except (OSError, ValueError):
        names = {}
    if isinstance(names, dict):
        for name, english in names.items():
            if english == label:
                return name
    return next(
        (
            name
            for name, english in acquisition_config.character_names_fallbacks.items()
            if english == label
        ),
        None,
    )
