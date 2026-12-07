import os
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException
from motor.motor_asyncio import AsyncIOMotorClient

from models.ProjectModel import ProjectModel
from routes.data import data_router
from routes.projects import (
    create_project,
    issue_key_for_legacy_project,
    rotate_project_key,
)
from routes.schemes.projects import ProjectCreateRequest
from services.project_security import (
    generate_project_api_key,
    hash_project_api_key,
    require_project_access,
    verify_project_api_key,
)


@pytest_asyncio.fixture
async def project_db():
    client = AsyncIOMotorClient(os.environ["MONGODB_URL"])
    database_name = f"mini_rag_project_security_{uuid4().hex}"
    database = client[database_name]
    try:
        await ProjectModel(database).init_collection()
        yield database
    finally:
        await client.drop_database(database_name)
        client.close()


class FakeRateLimiter:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    async def check(self, subject, *, limit, window_seconds):
        self.calls.append(
            {"subject": subject, "limit": limit, "window_seconds": window_seconds}
        )
        if self.error:
            raise self.error
        return {"limit": limit, "remaining": limit - 1, "reset_after": window_seconds}


def make_request(database, *, auth_required=True, admin_key=None, rate_limiter=None):
    state = SimpleNamespace(
        db_client=database,
        rate_limiter=rate_limiter or FakeRateLimiter(),
        settings=SimpleNamespace(
            AUTH_REQUIRED=auth_required,
            PROJECT_ADMIN_KEY=admin_key,
            AUTH_ATTEMPTS_PER_IP=120,
            RATE_LIMIT_REQUESTS=60,
            RATE_LIMIT_WINDOW_SECONDS=60,
            PROJECT_CREATE_REQUESTS=5,
            PROJECT_CREATE_WINDOW_SECONDS=3600,
        ),
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


@pytest.mark.asyncio
async def test_project_creation_returns_key_but_stores_only_hash(project_db):
    request = make_request(project_db)
    response = await create_project(
        request,
        ProjectCreateRequest(project_id="projectA"),
    )
    stored = await ProjectModel(project_db).get_by_project_id("projectA")

    assert response["api_key"].startswith("mrk_")
    assert stored.api_key_hash == hash_project_api_key(response["api_key"])
    assert stored.api_key_hash != response["api_key"]
    assert stored.api_key_prefix == response["key_prefix"]
    assert verify_project_api_key(response["api_key"], stored.api_key_hash)


@pytest.mark.asyncio
async def test_project_creation_rejects_duplicate_project_id(project_db):
    request = make_request(project_db)
    await create_project(request, ProjectCreateRequest(project_id="projectA"))

    with pytest.raises(HTTPException) as error:
        await create_project(request, ProjectCreateRequest(project_id="projectA"))

    assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_project_key_rotation_invalidates_previous_key(project_db):
    request = make_request(project_db)
    created = await create_project(request, ProjectCreateRequest(project_id="projectA"))

    rotated = await rotate_project_key(
        request,
        "projectA",
        created["api_key"],
    )
    stored = await ProjectModel(project_db).get_by_project_id("projectA")

    assert rotated["api_key"] != created["api_key"]
    assert verify_project_api_key(rotated["api_key"], stored.api_key_hash)
    assert not verify_project_api_key(created["api_key"], stored.api_key_hash)


@pytest.mark.asyncio
async def test_admin_can_issue_key_for_legacy_project_without_key(project_db):
    from models.db_schemes import Project

    model = ProjectModel(project_db)
    await model.create_project(Project(project_id="legacyA"))
    request = make_request(project_db, admin_key="admin-secret")

    response = await issue_key_for_legacy_project(
        request,
        "legacyA",
        "admin-secret",
    )
    stored = await model.get_by_project_id("legacyA")

    assert verify_project_api_key(response["api_key"], stored.api_key_hash)


@pytest.mark.asyncio
async def test_legacy_key_issuance_requires_configured_admin_secret(project_db):
    from models.db_schemes import Project

    await ProjectModel(project_db).create_project(Project(project_id="legacyA"))
    request = make_request(project_db, admin_key=None)

    with pytest.raises(HTTPException) as error:
        await issue_key_for_legacy_project(request, "legacyA", "anything")

    assert error.value.status_code == 503


@pytest.mark.asyncio
async def test_project_access_dependency_requires_valid_key(project_db):
    request = make_request(project_db)
    created = await create_project(request, ProjectCreateRequest(project_id="projectA"))

    project = await require_project_access(request, "projectA", created["api_key"])

    assert project.project_id == "projectA"

    with pytest.raises(HTTPException) as missing:
        await require_project_access(request, "projectA", None)
    assert missing.value.status_code == 401

    with pytest.raises(HTTPException) as invalid:
        await require_project_access(request, "projectA", "mrk_invalid")
    assert invalid.value.status_code == 403


@pytest.mark.asyncio
async def test_data_router_enforces_project_key_header(project_db):
    request = make_request(project_db)
    created = await create_project(request, ProjectCreateRequest(project_id="projectA"))

    app = FastAPI()
    app.state.db_client = project_db
    app.state.settings = request.app.state.settings
    app.state.rate_limiter = request.app.state.rate_limiter
    app.include_router(data_router)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        missing = await client.get("/api/v1/data/list/projectA")
        invalid = await client.get(
            "/api/v1/data/list/projectA",
            headers={"X-Project-Key": "mrk_wrong"},
        )
        valid = await client.get(
            "/api/v1/data/list/projectA",
            headers={"X-Project-Key": created["api_key"]},
        )

    assert missing.status_code == 401
    assert invalid.status_code == 403
    assert valid.status_code == 200
    assert valid.json()["documents"] == []


@pytest.mark.asyncio
async def test_auth_can_be_disabled_for_local_development(project_db):
    request = make_request(project_db, auth_required=False)
    app = FastAPI()
    app.state.db_client = project_db
    app.state.settings = request.app.state.settings
    app.state.rate_limiter = request.app.state.rate_limiter
    app.include_router(data_router)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/api/v1/data/list/localProject")

    assert response.status_code == 200



@pytest.mark.asyncio
async def test_project_access_dependency_returns_429_when_rate_limited(project_db):
    from services.rate_limiter import RateLimitExceeded

    request = make_request(
        project_db,
        rate_limiter=FakeRateLimiter(error=RateLimitExceeded(17)),
    )
    created = await create_project(
        make_request(project_db),
        ProjectCreateRequest(project_id="projectA"),
    )

    with pytest.raises(HTTPException) as error:
        await require_project_access(request, "projectA", created["api_key"])

    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"] == "17"


@pytest.mark.asyncio
async def test_project_creation_is_rate_limited(project_db):
    from services.rate_limiter import RateLimitExceeded

    request = make_request(
        project_db,
        rate_limiter=FakeRateLimiter(error=RateLimitExceeded(3600)),
    )

    with pytest.raises(HTTPException) as error:
        await create_project(
            request,
            ProjectCreateRequest(project_id="projectA"),
        )

    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"] == "3600"



@pytest.mark.asyncio
async def test_auth_attempts_are_rate_limited_before_key_validation(project_db):
    from services.rate_limiter import RateLimitExceeded

    request = make_request(
        project_db,
        rate_limiter=FakeRateLimiter(error=RateLimitExceeded(22)),
    )

    with pytest.raises(HTTPException) as error:
        await require_project_access(request, "unknownProject", None)

    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"] == "22"
