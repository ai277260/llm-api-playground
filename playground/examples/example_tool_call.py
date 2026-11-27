"""Env: OPENAI_API_KEY. Run: python -m playground.examples.example_tool_call [--mock]"""
import argparse
import asyncio
import json
import os
from types import SimpleNamespace

from openai import AsyncOpenAI
from playground.adapters.base import Message
from playground.adapters.openai_adapter import OpenAIAdapter
from playground.core.agent_loop import run_agent


def lookup_weather(city: str): return {"city": city, "temperature_c": 20}


async def main(mock: bool):
    tool = {"type": "function", "function": {"name": "lookup_weather", "description": "Look up weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, "handler": lookup_weather}}
    if mock:
        class Completions:
            def __init__(self): self.round = 0
            async def create(self, **kwargs):
                self.round += 1
                if self.round == 1:
                    call = SimpleNamespace(id="call-1", function=SimpleNamespace(name="lookup_weather", arguments='{"city":"Paris"}'))
                    message = SimpleNamespace(content=None, tool_calls=[call], model_dump=lambda: {"role":"assistant", "content":None, "tool_calls":[{"id":"call-1"}]})
                else: message = SimpleNamespace(content="It is 20 C in Paris.", tool_calls=[], model_dump=lambda: {})
                return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None, model_dump=lambda: {})
        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    else:
        client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    result = await run_agent(OpenAIAdapter(client), "gpt-4o-mini", [Message(role="user", content="Weather in Paris?")], [tool])
    print(result.text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--mock", action="store_true")
    asyncio.run(main(parser.parse_args().mock))
