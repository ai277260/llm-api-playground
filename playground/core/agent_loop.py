import asyncio
import inspect
import json

from playground.adapters.base import Completion, LLMAdapter, Message, ToolResult


async def run_agent(adapter: LLMAdapter, model: str, messages: list[Message], tools: list[dict], *, max_rounds: int = 10) -> Completion:
    definitions = {t["function"]["name"]: t["function"] for t in tools}
    conversation = list(messages)
    for _ in range(max_rounds):
        completion = await adapter.complete(model, conversation, tools=tools)
        if not completion.tool_calls:
            return completion

        async def execute(call):
            definition = definitions.get(call.name)
            handler = definition.get("handler") if definition else None
            if not callable(handler):
                raise ValueError(f"Unknown or unavailable tool: {call.name}")
            value = handler(**call.arguments)
            if inspect.isawaitable(value):
                value = await value
            return ToolResult(call_id=call.id, name=call.name, content=json.dumps(value, default=str))

        results = await asyncio.gather(*(execute(call) for call in completion.tool_calls))
        conversation = adapter.append_tool_exchange(conversation, completion, results)
    raise RuntimeError(f"Tool loop exceeded {max_rounds} rounds")
