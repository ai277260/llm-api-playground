import json
import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from playground.adapters.anthropic_adapter import AnthropicAdapter
from playground.adapters.base import Message
from playground.adapters.openai_adapter import OpenAIAdapter
from playground.core.service import Playground
from playground.core.structured import StructuredOutputError
from playground.embeddings.service import generate, cosine_similarity
from playground.logging_.store import LogStore


class ChatRequest(BaseModel):
    provider: str
    model: str
    messages: list[Message]
    tools: list[dict[str, Any]] | None = None


class StructuredRequest(ChatRequest):
    schema: dict[str, Any]


class EmbeddingRequest(BaseModel):
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    texts: list[str] = Field(min_length=1)
    dimensions: int | None = Field(default=None, gt=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.playground = Playground({"openai": OpenAIAdapter(), "anthropic": AnthropicAdapter()},
                                      LogStore(os.getenv("PLAYGROUND_DB", "playground.db")))
    yield


app = FastAPI(title="LLM API Playground", lifespan=lifespan)


def _model_from_json_schema(name: str, schema: dict) -> type[BaseModel]:
    if schema.get("type") != "object" or not isinstance(schema.get("properties"), dict):
        raise ValueError("unsupported_schema: expected object with properties")
    mapping = {"string": str, "integer": int, "number": float, "boolean": bool,
               "array": list, "object": dict, "null": type(None)}
    required = set(schema.get("required", []))
    fields = {}
    for field_name, spec in schema["properties"].items():
        if not isinstance(spec, dict) or "$ref" in spec or "anyOf" in spec or "oneOf" in spec or "allOf" in spec:
            raise ValueError(f"unsupported_schema: unsupported definition for {field_name}")
        kind = spec.get("type")
        if kind not in mapping:
            raise ValueError(f"unsupported_schema: unsupported type {kind!r} for {field_name}")
        annotation = mapping[kind]
        if "enum" in spec:
            values = tuple(spec["enum"])
            if not values:
                raise ValueError(f"unsupported_schema: empty enum for {field_name}")
            annotation = Literal[values]
        fields[field_name] = (annotation, ... if field_name in required else None)
    return create_model(name, __config__=ConfigDict(extra="forbid"), **fields)


@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        result = await app.state.playground.chat(request.provider, request.model, request.messages, request.tools)
        return result.model_dump(exclude={"raw"})
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def events():
        try:
            async for part in app.state.playground.stream(request.provider, request.model, request.messages):
                yield f"data: {json.dumps({'text': part})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/chat/structured")
async def structured(request: StructuredRequest):
    try:
        schema = _model_from_json_schema("OutputContract", request.schema)
        result = await app.state.playground.structured(request.provider, request.model, request.messages, schema)
        return result.model_dump()
    except StructuredOutputError as exc:
        raise HTTPException(422, {"error": "structured_output_failed", "details": exc.errors, "raw_output": exc.raw_output}) from exc
    except ValueError as exc:
        if "unsupported_schema" in str(exc):
            raise HTTPException(422, {"error": "unsupported_schema", "details": str(exc)}) from exc
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/embeddings")
async def embeddings(request: EmbeddingRequest):
    try:
        adapter = app.state.playground.adapter(request.provider)
        return {"embeddings": await generate(adapter, request.model, request.texts, dimensions=request.dimensions)}
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


class SimilarityRequest(BaseModel):
    left: list[float]
    right: list[float]


@app.post("/similarity")
async def similarity(request: SimilarityRequest):
    try:
        return {"similarity": cosine_similarity(request.left, request.right)}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
