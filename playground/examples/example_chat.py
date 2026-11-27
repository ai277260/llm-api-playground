"""Env: OPENAI_API_KEY. Run: python -m playground.examples.example_chat [--mock]"""
import argparse
import asyncio
import os

from openai import AsyncOpenAI

from playground.adapters.base import Message
from playground.adapters.openai_adapter import OpenAIAdapter


async def main(mock: bool):
    if mock:
        from types import SimpleNamespace
        class Chat:
            class Completions:
                async def create(self, **kwargs):
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Mock hello", tool_calls=[]))], usage=None)
            completions = Completions()
        client = SimpleNamespace(chat=Chat())
    else:
        client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    answer = await OpenAIAdapter(client).complete("gpt-4o-mini", [Message(role="user", content="Say hello")])
    print(answer.text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--mock", action="store_true")
    asyncio.run(main(parser.parse_args().mock))
