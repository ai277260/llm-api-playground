import json
import os
from collections.abc import AsyncIterator
from typing import Any

from anthropic import AsyncAnthropic

from .base import Completion, LLMAdapter, Message, ToolCall, ToolResult, Usage


class AnthropicAdapter(LLMAdapter):
    provider = "anthropic"

    def __init__(self, client: AsyncAnthropic | None = None):
        self.client = client or AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    @staticmethod
    def _messages(messages: list[Message]) -> tuple[str, list[dict]]:
        system = "\n".join(m.content for m in messages if m.role == "system")
        return system, AnthropicAdapter._to_wire([m for m in messages if m.role != "system"])

    @staticmethod
    def _to_wire(messages: list[Message]) -> list[dict]:
        wire = []
        for message in messages:
            content = message.content
            if message.role == "assistant" and message.tool_calls:
                content = ([{"type": "text", "text": message.content}] if message.content else []) + [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in message.tool_calls]
            if message.role == "tool":
                content = message.content if isinstance(message.content, list) else [{"type": "tool_result", "tool_use_id": message.tool_call_id,
                            "content": message.content, "is_error": message.is_error}]
                wire.append({"role": "user", "content": content})
            elif message.role == "assistant" and isinstance(content, str) and content.startswith("["):
                wire.append({"role": "assistant", "content": json.loads(content)})
            else:
                wire.append({"role": message.role, "content": content})
        return wire

    async def complete(self, model: str, messages: list[Message], *, tools: list[dict] | None = None,
                       response_schema: dict | None = None) -> Completion:
        system, converted = self._messages(messages)
        params: dict[str, Any] = {"model": model, "max_tokens": 1024, "messages": converted}
        if system:
            params["system"] = system
        if tools:
            params["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                                "input_schema": t["function"]["parameters"]} for t in tools]
        response = await self.client.messages.create(**params)
        texts, calls = [], []
        for block in response.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))
        u = response.usage
        return Completion(text="".join(texts), usage=Usage(input=u.input_tokens, output=u.output_tokens,
                          total=u.input_tokens + u.output_tokens), tool_calls=calls, raw=response.model_dump(), stop_reason=response.stop_reason, assistant_content=[b.model_dump() for b in response.content])

    def append_tool_exchange(self, messages: list[Message], completion: Completion, results: list[ToolResult]) -> list[Message]:
        blocks = completion.assistant_content or []
        assistant_text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        calls = [ToolCall(id=str(b["id"]), name=b["name"], arguments=b["input"]) for b in blocks if b.get("type") == "tool_use"]
        assistant = Message(role="assistant", content=assistant_text, tool_calls=calls)
        result_blocks = [{"type": "tool_result", "tool_use_id": r.call_id, "content": r.content, "is_error": r.is_error} for r in results]
        return [*messages, assistant, Message(role="tool", content=result_blocks)]

    async def stream(self, model: str, messages: list[Message], *, state=None) -> AsyncIterator[str]:
        from .base import StreamState
        state = state or StreamState()
        system, converted = self._messages(messages)
        params: dict[str, Any] = {"model": model, "max_tokens": 1024, "messages": converted}
        if system:
            params["system"] = system
        async with self.client.messages.stream(**params) as response:
            async for text in response.text_stream:
                yield text
            final = await response.get_final_message()
            usage = final.usage
            state.usage = Usage(input=usage.input_tokens, output=usage.output_tokens,
                                      total=usage.input_tokens + usage.output_tokens)
            state.raw_provider_fields = final.model_dump()

    async def embed(self, model: str, texts: list[str], **kwargs) -> list[list[float]]:
        raise NotImplementedError("Anthropic does not provide an embeddings endpoint; configure an embedding provider.")
