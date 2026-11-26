from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class ChatMessage:
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ChatSession:
    session_id: str
    mode: str
    messages: list[ChatMessage] = field(default_factory=list)
    last_updated: datetime = field(default_factory=datetime.utcnow)

    def add_message(self, role: str, content: str, max_limit: int = 12):
        self.messages.append(ChatMessage(role=role, content=content))
        self.last_updated = datetime.utcnow()
        if len(self.messages) > max_limit * 2:
            self.messages = self.messages[-(max_limit * 2) :]


class MemoryStore:

    def __init__(self):
        self.sessions: dict[str, ChatSession] = {}

    def get_session(self, session_id: str, mode: str) -> ChatSession:
        if session_id not in self.sessions:
            self.sessions[session_id] = ChatSession(
                session_id=session_id, mode=mode
            )
        return self.sessions[session_id]

    def save_message(
        self, session_id: str, mode: str, role: str, content: str, limit: int
    ):
        session = self.get_session(session_id, mode)
        session.add_message(role, content, max_limit=limit)

    def get_history(self, session_id: str) -> list[str]:
        if session_id in self.sessions:
            return [
                f"{msg.role}: {msg.content}"
                for msg in self.sessions[session_id].messages
            ]
        return []


memory_store = MemoryStore()