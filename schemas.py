from typing import Any, Literal  # Literal for allowed mode options; Any available if needed later
from pydantic import BaseModel, Field  # BaseModel for schema validation, Field for defaults/rules
import uuid  # Used to generate unique session IDs


class ChatRequest(BaseModel):
    # Required user message; ellipsis (...) means no default value
    prompt: str = Field(...)

    # Auto-generates a fresh UUID string per request if session_id isn't passed
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Restricts mode strictly to either "chat" or "agent"
    mode: Literal["chat", "agent"]


class ResponseSchema(BaseModel):
    # Main reply text sent back from the backend/agent
    response: str

    # Same session ID so the client can track the ongoing conversation
    session_id: str

    # Indicates which mode ("chat" or "agent") handled the request
    mode: str