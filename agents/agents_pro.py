from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator


class BaseAgent(ABC):

    @abstractmethod
    def __init__(self, name: str, memory_store: Any):
        self.name = name
        self.memory_store = memory_store

    @abstractmethod
    async def execute(
        self, prompt: str, session_id: str, mode: str
    ) -> AsyncGenerator[Any, None]:
        pass