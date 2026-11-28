"""语音数据的 HTTP 接口与请求校验。"""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from configs.configs import PATHS
from src.api import (
    CollectionBusy,
    CollectionResult,
    VoiceService,
    VoiceSourceError,
)

logger = logging.getLogger(__name__)


class CollectRequest(BaseModel):
    """从本地页面或 BWIKI 采集语音的选项。"""

    offline_pages: bool = Field(default=True, alias="offlinePages")
    metadata_only: bool = Field(default=False, alias="metadataOnly")
    include_saved_pages: bool = Field(default=True, alias="includeSavedPages")


def create_voice_router(service: VoiceService) -> APIRouter:
    """注册语音查询、播放和采集路由。"""
    router = APIRouter(prefix="/api/voices", tags=["语音"])

    @router.get("", name="listVoices")
    def list_voices(
        character: str | None = None,
        speaker: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        """按角色或说话人分页查询已采集的标注。"""
        try:
            return service.list_voices(
                character=character, speaker=speaker, offset=offset, limit=limit
            )
        except FileNotFoundError as error:
            raise HTTPException(404, "语音标注尚未生成") from error

    @router.get("/coverage", name="getCoverage")
    def get_coverage() -> dict[str, Any]:
        """查看最近一次采集的覆盖情况。"""
        try:
            return service.get_coverage()
        except FileNotFoundError as error:
            raise HTTPException(404, "采集报告尚未生成") from error

    @router.get("/{voiceId}/audio", name="getAudio", response_class=FileResponse)
    def get_audio(
        voice_id: Annotated[str, Path(alias="voiceId", pattern=r"^[0-9a-f]{24}$")],
    ) -> FileResponse:
        """播放一条标注对应的本地音频。"""
        try:
            path = service.get_audio_file(voice_id)
        except FileNotFoundError as error:
            raise HTTPException(404, "语音音频未找到") from error
        return FileResponse(
            path, media_type="audio/ogg" if path.suffix == ".ogg" else None
        )

    @router.post("/collect", name="collectVoices")
    def collect_voices(request: CollectRequest) -> CollectionResult:
        """执行采集，在完成后返回覆盖报告。"""
        try:
            return service.collect(
                offline_pages=request.offline_pages,
                metadata_only=request.metadata_only,
                saved_dir=PATHS.saved_wiki_pages_dir
                if request.include_saved_pages
                else None,
                notify=logger.info,
            )
        except CollectionBusy as error:
            raise HTTPException(409, str(error)) from error
        except VoiceSourceError as error:
            raise HTTPException(503, str(error)) from error

    return router
