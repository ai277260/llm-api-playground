import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from playground.adapters.base import LLMAdapter, Message
from playground.core.parsing import strip_fence

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(Exception):
    def __init__(self, raw_output: str, errors: list[dict]):
        self.raw_output, self.errors = raw_output, errors
        super().__init__("Model output did not match the required schema after 3 attempts")


async def call_structured(adapter: LLMAdapter, model: str, schema: type[T], prompt: str) -> T:
    errors: list[dict] = []
    raw = ""
    for _ in range(3):
        messages = [Message(role="user", content=prompt)]
        if errors:
            messages.append(Message(role="user", content="Fix only these JSON shape errors and return JSON: " + json.dumps(errors)))
        response = await adapter.complete(model, messages, response_schema={"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True})
        raw = response.text
        try:
            return schema.model_validate_json(strip_fence(raw))
        except ValidationError as exc:
            errors = exc.errors(include_url=False)
    raise StructuredOutputError(raw, errors)
