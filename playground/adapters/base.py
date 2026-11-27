from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel


class Message(BaseModel):
    role: str
    content: Any
    tool_call_id: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    is_error: bool = False


class Usage(BaseModel):
    input: int = 0
    output: int = 0
    total: int = 0


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class StreamState(BaseModel):
    usage: Usage | None = None
    raw_provider_fields: Any = None


class ToolResult(BaseModel):
    call_id: str
    name: str
    content: str
    is_error: bool = False


class Completion(BaseModel):
    text: str
    usage: Usage = Usage()
    tool_calls: list[ToolCall] = []
    raw: Any = None
    stop_reason: str | None = None
    assistant_content: Any = None


class LLMAdapter(ABC):
    provider: str


    @abstractmethod
    async def complete(self, model: str, messages: list[Message], *, tools: list[dict] | None = None,
                       response_schema: dict | None = None) -> Completion: ...

    @abstractmethod
    def append_tool_exchange(self, messages: list[Message], completion: Completion,
                             results: list[ToolResult]) -> list[Message]: ...

    @abstractmethod
    def stream(self, model: str, messages: list[Message], *, state: StreamState | None = None) -> AsyncIterator[str]: ...

    @abstractmethod
    async def embed(self, model: str, texts: list[str], **kwargs) -> list[list[float]]: ...
