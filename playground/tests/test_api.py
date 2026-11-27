import httpx
import pytest
from pydantic import ValidationError

from playground.adapters.base import Completion, Usage
from playground.api.app import app


class FakeAdapter:
    provider = "fake"
    def __init__(self, answer): self.answer = answer
    async def complete(self, model, messages, **kwargs):
        return Completion(text=self.answer, usage=Usage(input=1, output=1, total=2), raw={"text": self.answer})


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "status", "fragment"), [
    ('{"count":"abc"}', 422, "structured_output_failed"),
    ('{"count":1}', 200, None),
    ('{"count":1,"unexpected":2}', 422, "structured_output_failed"),
    ('```json\n{"count":2}\n```', 200, None),
])
async def test_structured_schema_contract(answer, status, fragment, tmp_path):
    from playground.core.service import Playground
    from playground.logging_.store import LogStore
    app.state.playground = Playground({"fake": FakeAdapter(answer)}, LogStore(tmp_path / "api.db"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/chat/structured", json={"provider":"fake", "model":"m",
            "messages":[{"role":"user", "content":"count"}],
            "schema":{"type":"object", "properties":{"count":{"type":"integer"}}, "required":["count"]}})
    assert response.status_code == status
    if fragment:
        assert fragment in response.text
