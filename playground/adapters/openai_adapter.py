import json
import os
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from .base import Completion, LLMAdapter, Message, ToolCall, ToolResult, Usage


class OpenAIAdapter(LLMAdapter):
    provider = "openai"

    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client or AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    @staticmethod
    def _to_wire(messages: list[Message]) -> list[dict]:
        wire = []
        for message in messages:
            row = {"role": message.role, "content": message.content}
            if message.name is not None: row["name"] = message.name
            if message.tool_call_id is not None: row["tool_call_id"] = message.tool_call_id
            if message.role == "assistant" and message.tool_calls:
                row["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": json.dumps(c.arguments, separators=(",", ":"))}} for c in message.tool_calls]
            wire.append(row)
        return wire

    async def complete(self, model: str, messages: list[Message], *, tools: list[dict] | None = None,
                       response_schema: dict | None = None) -> Completion:
        params: dict[str, Any] = {"model": model, "messages": self._to_wire(messages)}
        if tools:
            params["tools"] = tools
        if response_schema:
            params["response_format"] = {"type": "json_schema", "json_schema": response_schema}
        result = await self.client.chat.completions.create(**params)
        choice = result.choices[0].message
        calls = [ToolCall(id=c.id, name=c.function.name, arguments=json.loads(c.function.arguments)) for c in (choice.tool_calls or [])]
        u = result.usage
        return Completion(text=choice.content or "", usage=Usage(input=u.prompt_tokens, output=u.completion_tokens,
                          total=u.total_tokens) if u else Usage(), tool_calls=calls, raw=result.model_dump(), assistant_content=choice.model_dump())

    def append_tool_exchange(self, messages: list[Message], completion: Completion, results: list[ToolResult]) -> list[Message]:
        calls = [ToolCall(id=str(c["id"]), name=c["function"]["name"], arguments=json.loads(c["function"]["arguments"]))
                 for c in (completion.assistant_content or {}).get("tool_calls", [])]
        assistant_content = (completion.assistant_content or {}).get("content")
        output = [*messages, Message(role="assistant", content=assistant_content, tool_calls=calls)]
        output.extend(Message(role="tool", content=r.content, name=r.name, tool_call_id=r.call_id, is_error=r.is_error) for r in results)
        return output

    async def stream(self, model: str, messages: list[Message], *, state=None) -> AsyncIterator[str]:
        from .base import StreamState
        state = state or StreamState()
        response = await self.client.chat.completions.create(model=model, messages=self._to_wire(messages), stream=True, stream_options={"include_usage": True})
        async for chunk in response:
            if chunk.usage:
                state.usage = Usage(input=chunk.usage.prompt_tokens, output=chunk.usage.completion_tokens,
                                          total=chunk.usage.total_tokens)
                state.raw_provider_fields = chunk.model_dump()
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    async def embed(self, model: str, texts: list[str], **kwargs) -> list[list[float]]:
        result = await self.client.embeddings.create(model=model, input=texts, **kwargs)
        return [row.embedding for row in result.data]
