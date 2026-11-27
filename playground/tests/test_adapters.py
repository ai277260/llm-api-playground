import json
import asyncio
import time

import httpx
import pytest
import respx
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic

from playground.adapters.base import Message, StreamState, ToolResult
from playground.adapters.openai_adapter import OpenAIAdapter
from playground.adapters.anthropic_adapter import AnthropicAdapter


@pytest.mark.asyncio
@respx.mock
async def test_openai_adapter_mocked_http():
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }))
    async with httpx.AsyncClient() as http:
        adapter = OpenAIAdapter(AsyncOpenAI(api_key="test", http_client=http))
        result = await adapter.complete("m", [Message(role="user", content="hi")])
        await adapter.client.close()
    assert route.called and result.text == "hello" and result.usage.total == 3


@pytest.mark.asyncio
@respx.mock
async def test_openai_stream_mocked_http():
    body = ("data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n"
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n"
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n"
            "data: [DONE]\n\n")
    respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"}))
    adapter = OpenAIAdapter(AsyncOpenAI(api_key="test"))
    state = StreamState()
    assert "".join([part async for part in adapter.stream("m", [Message(role="user", content="hi")], state=state)]) == "hello"
    assert state.usage.total == 3
    await adapter.client.close()


@pytest.mark.asyncio
@respx.mock
async def test_anthropic_stream_mocked_http():
    body = ("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"x\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"m\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":2,\"output_tokens\":0}}}\n\n"
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n"
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":1}}\n\n"
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
    respx.post("https://api.anthropic.com/v1/messages").mock(return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"}))
    adapter = AnthropicAdapter(AsyncAnthropic(api_key="test"))
    state = StreamState()
    assert "".join([part async for part in adapter.stream("m", [Message(role="user", content="hi")], state=state)]) == "hello"
    assert state.usage.total == 3
    await adapter.client.close()


@pytest.mark.asyncio
@respx.mock
async def test_openai_stream_sends_only_wire_message_fields():
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=httpx.Response(
        200, text="data: [DONE]\n\n", headers={"content-type": "text/event-stream"}))
    adapter = OpenAIAdapter(AsyncOpenAI(api_key="test"))
    from playground.adapters.base import StreamState
    async for _ in adapter.stream("m", [Message(role="user", content="hi")], state=StreamState()):
        pass
    assert set(json.loads(route.calls[0].request.content)["messages"][0]) == {"role", "content"}
    await adapter.client.close()


@pytest.mark.asyncio
@respx.mock
async def test_openai_second_hop_tool_wire_payload_and_error_result():
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=[
        httpx.Response(200, json={"id":"x","object":"chat.completion","created":1,"model":"m",
            "choices":[{"index":0,"message":{"role":"assistant","content":None,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"double","arguments":"{\"n\":4}"}}]},"finish_reason":"tool_calls"}]}),
        httpx.Response(200, json={"id":"y","object":"chat.completion","created":1,"model":"m",
            "choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]})])
    adapter = OpenAIAdapter(AsyncOpenAI(api_key="test"))
    messages = [Message(role="user", content="double")]
    completion = await adapter.complete("m", messages)
    messages2 = adapter.append_tool_exchange(messages, completion, [ToolResult(call_id="call-1", name="double", content="8")])
    await adapter.complete("m", messages2)
    second = json.loads(route.calls[1].request.content)["messages"]
    assistant = next(m for m in second if m["role"] == "assistant")
    call = assistant["tool_calls"][0]
    assert (call["id"], call["type"], call["function"]["name"]) == ("call-1", "function", "double")
    assert isinstance(call["function"]["arguments"], str) and json.loads(call["function"]["arguments"]) == {"n": 4}
    tool = next(m for m in second if m["role"] == "tool")
    assert tool["tool_call_id"] == "call-1" and tool["name"] == "double" and "is_error" not in tool and tool["content"] == "8"
    wire_error = adapter._to_wire([Message(role="tool", tool_call_id="call-1", name="double", content="failed", is_error=True)])[0]
    assert wire_error["content"] == "failed" and "is_error" not in wire_error
    await adapter.client.close()


@pytest.mark.asyncio
@respx.mock
async def test_anthropic_second_hop_tool_wire_payload_and_error_flag():
    first = {"id":"msg1","type":"message","role":"assistant","model":"m","content":[{"type":"tool_use","id":"call-1","name":"double","input":{"n":4}}],"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1}}
    second = {"id":"msg2","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":1}}
    route = respx.post("https://api.anthropic.com/v1/messages").mock(side_effect=[httpx.Response(200,json=first), httpx.Response(200,json=second)])
    adapter = AnthropicAdapter(AsyncAnthropic(api_key="test"))
    messages = [Message(role="user", content="double")]
    completion = await adapter.complete("m", messages)
    messages2 = adapter.append_tool_exchange(messages, completion, [ToolResult(call_id="call-1", name="double", content="8")])
    await adapter.complete("m", messages2)
    second_request = json.loads(route.calls[1].request.content)["messages"]
    assert second_request[-2]["role"] == "assistant" and isinstance(second_request[-2]["content"], list)
    assert any(b.get("type") == "tool_use" and b.get("id") == "call-1" for b in second_request[-2]["content"])
    result = second_request[-1]["content"][0]
    assert (second_request[-1]["role"], result["type"], result["tool_use_id"], result["content"]) == ("user", "tool_result", "call-1", "8")
    error_message = adapter.append_tool_exchange(messages, completion, [ToolResult(call_id="call-1", name="double", content="bad", is_error=True)])[-1]
    assert adapter._to_wire([error_message])[0]["content"][0]["is_error"] is True
    await adapter.client.close()


@pytest.mark.asyncio
async def test_playground_parallel_tool_calls_keep_order_and_handle_errors(tmp_path):
    from playground.adapters.base import Completion, LLMAdapter, ToolCall, Usage
    from playground.core.service import Playground
    from playground.logging_.store import LogStore

    class Adapter(LLMAdapter):
        provider = "fake"
        def __init__(self, fail=False): self.round=0; self.results=[]; self.fail=fail
        async def complete(self, model, messages, *, tools=None, response_schema=None):
            self.round += 1
            if self.round == 1:
                return Completion(text="", tool_calls=[ToolCall(id="call-1",name="slow",arguments={}),ToolCall(id="call-2",name="fast",arguments={})])
            self.results = [m for m in messages if m.role == "tool"]
            return Completion(text="finished", usage=Usage())
        async def stream(self, model, messages, *, state=None):
            if False: yield ""
        async def embed(self, model, texts, **kwargs): return []
        def append_tool_exchange(self, messages, completion, results):
            self.results = results
            return messages + [Message(role="assistant",content="",tool_calls=completion.tool_calls)] + [Message(role="tool",tool_call_id=r.call_id,name=r.name,content=r.content,is_error=r.is_error) for r in results]

    seen=[]
    async def slow(): await asyncio.sleep(.05); seen.append("slow"); return "one"
    async def fast(): await asyncio.sleep(.05); seen.append("fast"); return "two"
    adapter=Adapter()
    pg=Playground({"fake":adapter},LogStore(tmp_path/"parallel.db"))
    tools=[{"function":{"name":"slow","handler":slow}},{"function":{"name":"fast","handler":fast}}]
    started=time.perf_counter(); answer=await pg.chat("fake","m",[Message(role="user",content="go")],tools); elapsed=time.perf_counter()-started
    assert answer.text == "finished" and seen == ["slow","fast"] and [r.tool_call_id for r in adapter.results] == ["call-1","call-2"]
    assert elapsed < .09

    class ErrorAdapter(Adapter):
        async def complete(self, model, messages, *, tools=None, response_schema=None):
            if self.round == 0: self.round=1; return Completion(text="",tool_calls=[ToolCall(id="bad-1",name="broken",arguments={})])
            self.results=[m for m in messages if m.role=="tool"]; return Completion(text="continued")
    error_adapter=ErrorAdapter()
    async def broken(): raise RuntimeError("tool broke")
    error_pg=Playground({"fake":error_adapter},LogStore(tmp_path/"error.db"))
    result=await error_pg.chat("fake","m",[Message(role="user",content="go")],[{"function":{"name":"broken","handler":broken}}])
    assert result.text == "continued" and error_adapter.results[0].is_error is True


@pytest.mark.asyncio
async def test_tool_handler_exception_returns_error_and_continues(tmp_path):
    from playground.adapters.base import Completion, LLMAdapter, ToolCall
    from playground.core.service import Playground
    from playground.logging_.store import LogStore
    class Adapter(LLMAdapter):
        provider="fake"
        def __init__(self): self.round=0; self.result=None
        async def complete(self, model, messages, *, tools=None, response_schema=None):
            self.round+=1
            if self.round==1: return Completion(text="",tool_calls=[ToolCall(id="bad-1",name="broken",arguments={})])
            self.result=next(m for m in messages if m.role=="tool"); return Completion(text="continued")
        async def stream(self, model, messages, *, state=None):
            if False: yield ""
        async def embed(self, model, texts, **kwargs): return []
        def append_tool_exchange(self, messages, completion, results):
            return messages+[Message(role="tool",content=r.content,tool_call_id=r.call_id,is_error=r.is_error) for r in results]
    async def broken(): raise RuntimeError("tool broke")
    adapter=Adapter(); pg=Playground({"fake":adapter},LogStore(tmp_path/"handler_error.db"))
    result=await pg.chat("fake","m",[Message(role="user",content="go")],[{"function":{"name":"broken","handler":broken}}])
    assert result.text=="continued" and adapter.result.is_error is True and "tool broke" in adapter.result.content
