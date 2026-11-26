from typing import Any, AsyncGenerator
from  .agents_pro import BaseAgent

class ChatAgent(BaseAgent):

    def __init__(self, name: str, memory_store: Any):
        super().__init__(name, memory_store)

    async def execute(
        self, prompt: str, session_id: str, mode: str
    ) -> AsyncGenerator[Any, None]:
        # Yahan tumhara LLM ya chat logic aayega
        self.memory_store.save_message(session_id, mode, "user", prompt, limit=12)

        response_text = f"Chat response to: {prompt}"

        self.memory_store.save_message(session_id, mode, "assistant", response_text, limit=12)

        yield response_text