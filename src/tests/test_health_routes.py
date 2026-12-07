from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from routes.health import health_router, liveness, readiness
from services.observability import request_observability


class FakeMongoAdmin:
    def __init__(self, error=None):
        self.error = error

    async def command(self, command):
        if self.error:
            raise self.error
        assert command == "ping"
        return {"ok": 1}


class FakeVectorStore:
    def __init__(self, error=None):
        self.error = error

    async def health_check(self):
        if self.error:
            raise self.error
        return True


def make_request(*, mongo_error=None, qdrant_error=None, llm_provider=None):
    state = SimpleNamespace(
        mongo_conn=SimpleNamespace(admin=FakeMongoAdmin(mongo_error)),
        vector_store=FakeVectorStore(qdrant_error),
        llm_provider=llm_provider,
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


@pytest.mark.asyncio
async def test_liveness_does_not_depend_on_external_services():
    assert await liveness() == {"status": "alive"}


@pytest.mark.asyncio
async def test_readiness_reports_required_dependencies_and_optional_llm():
    response = await readiness(make_request())

    assert response == {
        "status": "ready",
        "dependencies": {
            "mongodb": "ok",
            "qdrant": "ok",
            "llm": "disabled",
        },
    }


@pytest.mark.asyncio
async def test_readiness_fails_when_qdrant_is_unavailable():
    with pytest.raises(HTTPException) as error:
        await readiness(make_request(qdrant_error=RuntimeError("offline")))

    assert error.value.status_code == 503
    assert error.value.detail["dependencies"]["qdrant"] == "unavailable"


@pytest.mark.asyncio
async def test_readiness_fails_when_mongodb_is_unavailable():
    with pytest.raises(HTTPException) as error:
        await readiness(make_request(mongo_error=RuntimeError("offline")))

    assert error.value.status_code == 503
    assert error.value.detail["dependencies"]["mongodb"] == "unavailable"


@pytest.mark.asyncio
async def test_request_middleware_adds_request_id_header():
    app = FastAPI()
    app.middleware("http")(request_observability)
    app.include_router(health_router)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health/live")

    request_id = response.headers["X-Request-ID"]
    assert response.status_code == 200
    assert len(request_id) == 32
    assert all(character in "0123456789abcdef" for character in request_id)
