import asyncio
import json
import time
import numpy as np
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, ValidationError

from playground.adapters.base import Completion, LLMAdapter, Message, ToolCall, ToolResult
from playground.logging_.store import LogStore
from playground.core.structured import StructuredOutputError


class Playground:
    def __init__(self, adapters: dict[str, LLMAdapter], logs: LogStore):
        self.adapters, self.logs = adapters, logs

    def adapter(self, provider: str) -> LLMAdapter:
        if provider not in self.adapters:
            raise ValueError(f"Unsupported provider: {provider}")
        return self.adapters[provider]

    async def chat(self, provider: str, model: str, messages: list[Message], tools: list[dict] | None = None) -> Completion:
        adapter, start = self.adapter(provider), time.perf_counter()
        raw, status, result = None, "error", None
        try:
            result = await adapter.complete(model, messages, tools=tools)
            raw, status = result.raw, "success"
            if result.tool_calls:
                result = await self._run_tools(provider, model, messages, result, tools or [])
            return result
        finally:
            await self.logs.write(provider, model, messages, raw, result.usage.model_dump() if result else {},
                                  (time.perf_counter()-start)*1000, status)

    async def _run_tools(self, provider: str, model: str, messages: list[Message], result: Completion,
                         tools: list[dict]) -> Completion:
        definitions = {t["function"]["name"]: t["function"] for t in tools}
        for _ in range(5):
            if not result.tool_calls:
                return result
            async def execute(call):
                definition = definitions.get(call.name)
                if definition is None:
                    raise ValueError(f"Unknown tool: {call.name}")
                value = definition.get("handler")
                if not callable(value):
                    raise ValueError(f"Tool {call.name} has no callable handler")
                try:
                    answer = value(**call.arguments)
                    if asyncio.iscoroutine(answer): answer = await answer
                    return ToolResult(call_id=call.id, name=call.name, content=json.dumps(answer, default=str))
                except Exception as exc:
                    return ToolResult(call_id=call.id, name=call.name, content=str(exc), is_error=True)
            replies = await asyncio.gather(*(execute(call) for call in result.tool_calls))
            messages = self.adapter(provider).append_tool_exchange(messages, result, replies)
            result = await self.adapter(provider).complete(model, messages, tools=tools)
        raise ValueError("Tool loop exceeded 5 rounds")

    async def structured(self, provider: str, model: str, messages: list[Message], schema: type[BaseModel]) -> BaseModel:
        adapter, start, errors, raw, usage = self.adapter(provider), time.perf_counter(), [], None, {}
        status = "error"
        try:
            for attempt in range(3):
                prompt = list(messages)
                if errors:
                    prompt.append(Message(role="user", content="Correct the shape errors in your previous JSON: " + json.dumps(errors)))
                response = await adapter.complete(model, prompt, response_schema={"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True})
                raw, usage = response.raw, response.usage.model_dump()
                try:
                    from playground.core.parsing import strip_fence
                    parsed = schema.model_validate_json(strip_fence(response.text))
                    status = "success"
                    return parsed
                except ValidationError as exc:
                    errors = exc.errors(include_url=False)
            raise StructuredOutputError(response.text, errors)
        finally:
            await self.logs.write(provider, model, messages, raw, usage, (time.perf_counter()-start)*1000, status)

    async def stream(self, provider: str, model: str, messages: list[Message], state=None) -> AsyncIterator[str]:
        adapter, start, parts, status = self.adapter(provider), time.perf_counter(), [], "error"
        from playground.adapters.base import StreamState
        state = state or StreamState()
        try:
            async for part in adapter.stream(model, messages, state=state):
                parts.append(part)
                yield part
            status = "success" if state.usage is not None else "streamed_usage_missing"
        finally:
            usage = state.usage.model_dump() if state.usage is not None else {}
            await self.logs.write(provider, model, messages,
                                  {"text": "".join(parts), "raw_provider_fields": state.raw_provider_fields}, usage,
                                  (time.perf_counter()-start)*1000, status)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Vectors must have equal, non-zero dimensions")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        raise ValueError("Zero vectors do not have a cosine similarity")
    return float(np.dot(a, b) / denom)
