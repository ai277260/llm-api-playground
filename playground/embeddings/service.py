from playground.adapters.base import LLMAdapter


import numpy as np

from playground.adapters.base import LLMAdapter


async def generate(adapter: LLMAdapter, model: str, texts: list[str], *, dimensions: int | None = None) -> list[list[float]]:
    if dimensions is not None and dimensions <= 0:
        raise ValueError("dimensions must be positive")
    options = {"dimensions": dimensions} if dimensions is not None and adapter.provider == "openai" else {}
    vectors = await adapter.embed(model, texts, **options)
    if dimensions is not None and adapter.provider != "openai":
        vectors = [vector[:dimensions] for vector in vectors]
    return vectors


def cosine_similarity(left: list[float], right: list[float]) -> float:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Vectors must have equal, non-zero dimensions")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        raise ValueError("Zero vectors do not have a cosine similarity")
    return float(np.dot(a, b) / denominator)
