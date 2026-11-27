import json

import pytest
from pydantic import BaseModel

from playground.adapters.base import Completion, LLMAdapter, Message, ToolCall, ToolResult, Usage
from playground.core.service import Playground, StructuredOutputError, cosine_similarity
from playground.core.agent_loop import run_agent
from playground.core.structured import call_structured
from playground.logging_.store import LogStore


class FakeAdapter(LLMAdapter):
    provider = "fake"

    def __init__(self, texts): self.texts = list(texts); self.prompts = []
    async def complete(self, model, messages, *, tools=None, response_schema=None):
        self.prompts.append(messages)
        return Completion(text=self.texts.pop(0), usage=Usage(input=2, output=1, total=3), raw={"text": "raw"})
    async def stream(self, model, messages, *, state=None):
        yield "a"
        yield "b"
        if state is not None:
            state.usage = Usage(input=1, output=1, total=2)
    async def embed(self, model, texts): return [[1.0, 0.0] for _ in texts]
    def append_tool_exchange(self, messages, completion, results):
        self.tool_results = results
        return messages + [Message(role="tool", content=r.content) for r in results]


class Result(BaseModel):
    count: int


@pytest.mark.asyncio
async def test_chat_and_logs(tmp_path):
    store = LogStore(tmp_path / "calls.db")
    app = Playground({"fake": FakeAdapter(["ok"])}, store)
    result = await app.chat("fake", "m", [Message(role="user", content="hi")])
    assert result.text == "ok"
    import sqlite3
    with sqlite3.connect(store.path) as db:
        row = db.execute("select provider, model, status from calls").fetchone()
    assert row == ("fake", "m", "success")


@pytest.mark.asyncio
async def test_structured_retries_with_shape_feedback(tmp_path):
    adapter = FakeAdapter(['{"count":"bad"}', '{"count":3}'])
    app = Playground({"fake": adapter}, LogStore(tmp_path / "calls.db"))
    output = await app.structured("fake", "m", [Message(role="user", content="go")], Result)
    assert output.count == 3
    assert "shape errors" in adapter.prompts[1][-1].content


@pytest.mark.asyncio
async def test_structured_failure_after_three(tmp_path):
    app = Playground({"fake": FakeAdapter(['{}', '{}', '{}'])}, LogStore(tmp_path / "calls.db"))
    with pytest.raises(StructuredOutputError):
        await app.structured("fake", "m", [], Result)


@pytest.mark.asyncio
async def test_stream_yields_parts(tmp_path):
    app = Playground({"fake": FakeAdapter([])}, LogStore(tmp_path / "calls.db"))
    assert [part async for part in app.stream("fake", "m", [])] == ["a", "b"]


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [0, 1]) == 0
    with pytest.raises(ValueError): cosine_similarity([1], [1, 2])


class ToolAdapter(FakeAdapter):
    def __init__(self): self.round = 0; self.tool_results = []
    async def complete(self, model, messages, *, tools=None, response_schema=None):
        self.round += 1
        if self.round == 1:
            return Completion(text="", tool_calls=[ToolCall(id="call-1", name="double", arguments={"n": 4})])
        self.final_messages = messages
        return Completion(text="8", raw={"answer": "8"})


@pytest.mark.asyncio
async def test_agent_executes_tool_and_returns_result(tmp_path):
    adapter = ToolAdapter()
    calls = []
    def double(n): calls.append(n); return n * 2
    result = await run_agent(adapter, "m", [Message(role="user", content="double")],
        [{"function": {"name": "double", "handler": double}}])
    assert calls == [4] and result.text == "8"
    assert json.loads(adapter.tool_results[0].content) == 8
    assert adapter.tool_results[0].call_id == "call-1"


@pytest.mark.asyncio
async def test_structured_bad_json_then_valid():
    adapter = FakeAdapter(["not json", '{"count":5}'])
    result = await call_structured(adapter, "m", Result, "give count")
    assert result.count == 5 and len(adapter.prompts) == 2


@pytest.mark.asyncio
async def test_structured_three_bad_json_has_raw_and_errors():
    adapter = FakeAdapter(["bad one", "bad two", "bad three"])
    with pytest.raises(Exception) as error:
        await call_structured(adapter, "m", Result, "give count")
    assert error.value.raw_output == "bad three" and error.value.errors and len(adapter.prompts) == 3


@pytest.mark.asyncio
async def test_structured_strips_markdown_fence():
    adapter = FakeAdapter(['```json\n{"count":7}\n```'])
    assert (await call_structured(adapter, "m", Result, "give count")).count == 7
