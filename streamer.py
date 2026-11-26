from fastapi import APIRouter, Depends, HTTPException, Request, status
from auth import verify_token
from Memory.store import memory_store
from schemas import ChatRequest, ResponseSchema
from agents.chat_agents import ChatAgent
from agents.coding_agents import CodingAgent
from agents.streamer import get_streaming_response  # import path apne folder ke hisaab se adjust kar lena

router = APIRouter(prefix="/api/v1/agents", tags=["Agents"])

chat_agent = ChatAgent(name="ChatSupport", memory_store=memory_store)

coding_agent = CodingAgent(
    name="CodeMaster",
    memory_store=memory_store,
)


@router.post("/chat", response_model=ResponseSchema)
async def handle_chat_request(
    request_data: ChatRequest, token: str = Depends(verify_token)
):
    if request_data.mode != "chat":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid mode for this endpoint",
        )

    full_response = ""
    async for chunk in chat_agent.execute(
        request_data.prompt, request_data.session_id, request_data.mode
    ):
        full_response += chunk

    return ResponseSchema(
        response=full_response,
        session_id=request_data.session_id,
        mode=request_data.mode,
    )


@router.post("/execute", response_model=ResponseSchema)
async def handle_agent_request(
    request_data: ChatRequest, token: str = Depends(verify_token)
):
    if request_data.mode != "agent":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid mode for this endpoint",
        )

    full_response = await coding_agent.execute(
        request_data.prompt, request_data.session_id, request_data.mode
    )

    return ResponseSchema(
        response=full_response,
        session_id=request_data.session_id,
        mode=request_data.mode,
    )


@router.post("/stream")
async def handle_agent_stream(
    request: Request,
    request_data: ChatRequest,
    token: str = Depends(verify_token),
):
    if request_data.mode not in ("agent", "stream"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid mode for this endpoint",
        )

    stream_iterator = coding_agent.execute_stream(
        request_data.prompt, request_data.session_id, request_data.mode
    )
    return get_streaming_response(request, stream_iterator)