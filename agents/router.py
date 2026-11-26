import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse, StreamingResponse

from auth import verify_token
from config import settings
from Memory.store import memory_store
from schemas import ChatRequest, ResponseSchema
from agents.chat_agents import ChatAgent
from agents.coding_agents import CodingAgent

router = APIRouter(prefix="/api/v1/agents", tags=["Agents"])

BASE_DIR = Path(os.getenv("CODING_AGENT_ROOT", ".")).resolve()
ASSETS_DIR = BASE_DIR / "generated_assets"

chat_agent = ChatAgent(name="ChatSupport", memory_store=memory_store)
coding_agent = CodingAgent(name="CodeMaster", memory_store=memory_store)


def _format_sse(event: str, payload: Any) -> str:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n"


def _pick_latest_file(kind: str | None = None) -> Path | None:
    if not ASSETS_DIR.exists():
        return None

    normalized_kind = (kind or "").strip().lower()
    prefix_map = {
        "image": ("img_",),
        "video": ("vid_",),
        "audio": ("voice_",),
        "pptx": ("presentation",),
    }
    prefixes = prefix_map.get(normalized_kind)

    candidates: list[Path] = []
    for p in ASSETS_DIR.iterdir():
        if not p.is_file():
            continue
        if not normalized_kind:
            candidates.append(p)
        elif normalized_kind == "pptx" and (
            p.name.startswith("presentation") or p.suffix.lower() == ".pptx"
        ):
            candidates.append(p)
        elif prefixes and p.name.startswith(prefixes):
            candidates.append(p)

    if not candidates:
        return None

    return max(candidates, key=lambda p: p.stat().st_mtime)


@router.post("/stream")
async def handle_agent_stream(
    request: ChatRequest, token: str = Depends(verify_token)
):
    if request.mode not in ("agent", "stream"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid mode for this endpoint",
        )

    async def event_generator():
        try:
            async for item in coding_agent.execute_stream(
                request.prompt, request.session_id, request.mode
            ):
                if isinstance(item, dict):
                    event_name = item.get("event", "message")
                    event_data = item.get("data", item)
                    yield _format_sse(event_name, event_data)
                else:
                    yield _format_sse("chunk", item)
            yield _format_sse("close", {"status": "done"})
        except Exception as exc:
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/download/latest")
async def download_latest_asset(
    kind: str | None = None,
    token: str = Depends(verify_token),
):
    target_file = _pick_latest_file(kind)
    if not target_file:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No generated asset found.",
        )

    media_type, _ = mimetypes.guess_type(str(target_file))
    return FileResponse(
        path=str(target_file),
        media_type=media_type or "application/octet-stream",
        filename=target_file.name,
    )


@router.get("/download/{filename}")
async def download_agent_asset(
    filename: str,
    token: str = Depends(verify_token),
):
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename",
        )

    target_file = (ASSETS_DIR / safe_name).resolve()
    if (
        target_file.parent != ASSETS_DIR
        or not target_file.exists()
        or not target_file.is_file()
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found",
        )

    media_type, _ = mimetypes.guess_type(str(target_file))
    return FileResponse(
        path=str(target_file),
        media_type=media_type or "application/octet-stream",
        filename=safe_name,
    )