"""Env: OPENAI_API_KEY. Run: python -m playground.examples.example_embedding [--mock]"""
import argparse
import asyncio
import os
from types import SimpleNamespace

from openai import AsyncOpenAI
from playground.adapters.openai_adapter import OpenAIAdapter
from playground.embeddings.service import cosine_similarity, generate


async def main(mock: bool):
    if mock:
        client = SimpleNamespace(embeddings=SimpleNamespace(create=lambda **kwargs: None))
        class Embeddings:
            async def create(self, **kwargs):
                return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0]), SimpleNamespace(embedding=[0.8, 0.2])])
        client.embeddings = Embeddings()
    else:
        client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    vectors = await generate(OpenAIAdapter(client), "text-embedding-3-small", ["hello", "hi"])
    print("dimensions:", len(vectors[0]), "similarity:", cosine_similarity(*vectors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--mock", action="store_true")
    asyncio.run(main(parser.parse_args().mock))
