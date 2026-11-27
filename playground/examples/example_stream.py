"""Env: OPENAI_API_KEY. Run: python -m playground.examples.example_stream [--mock]"""
import argparse
import asyncio
import os
from types import SimpleNamespace

from openai import AsyncOpenAI
from playground.adapters.base import Message
from playground.adapters.openai_adapter import OpenAIAdapter


async def main(mock: bool):
    if mock:
        class Stream:
            def __aiter__(self): self.parts = iter(["Hello", " stream"]); return self
            async def __anext__(self):
                try: return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=next(self.parts)))])
                except StopIteration: raise StopAsyncIteration
        class Completions:
            async def create(self, **kwargs): return Stream()
        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    else:
        client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    async for text in OpenAIAdapter(client).stream("gpt-4o-mini", [Message(role="user", content="Say hello")]):
        print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--mock", action="store_true")
    asyncio.run(main(parser.parse_args().mock))
