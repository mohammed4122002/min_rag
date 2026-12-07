"""Project creation and API-key lifecycle endpoints."""

import hmac
import logging

from fastapi import APIRouter, Header, HTTPException, Path, Request, status
from pymongo.errors import DuplicateKeyError

from models.ProjectModel import ProjectModel
from models.db_schemes import Project
from services.rate_limiter import RateLimitExceeded
from services.project_security import (
    generate_project_api_key,
    hash_project_api_key,
    verify_project_api_key,
)
from .schemes.projects import ProjectCreateRequest

logger = logging.getLogger("uvicorn.error")

project_router = APIRouter(
    prefix="/api/v1/projects",
    tags=["api_v1", "projects"],
)


def _new_key_record(project_id: str, api_key: str) -> tuple[str, str]:
    return hash_project_api_key(api_key), api_key[:12]


@project_router.post("", status_code=status.HTTP_201_CREATED)
async def create_project(request: Request, body: ProjectCreateRequest):
    settings = request.app.state.settings
    client_host = getattr(getattr(request, "client", None), "host", "unknown")
    try:
        await request.app.state.rate_limiter.check(
            f"project-create:{client_host}",
            limit=settings.PROJECT_CREATE_REQUESTS,
            window_seconds=settings.PROJECT_CREATE_WINDOW_SECONDS,
        )
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="Project creation rate limit exceeded",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc

    model = ProjectModel(request.app.state.db_client)
    api_key = generate_project_api_key()
    api_key_hash, api_key_prefix = _new_key_record(body.project_id, api_key)

    try:
        project = await model.create_project(
            Project(
                project_id=body.project_id,
                api_key_hash=api_key_hash,
                api_key_prefix=api_key_prefix,
            )
        )
    except DuplicateKeyError as exc:
        raise HTTPException(status_code=409, detail="Project already exists") from exc

    return {
        "project_id": project.project_id,
        "api_key": api_key,
        "key_prefix": api_key_prefix,
        "message": "Store this key securely; it will not be shown again.",
    }


@project_router.post("/{project_id}/rotate-key")
async def rotate_project_key(
    request: Request,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
    x_project_key: str | None = Header(default=None, alias="X-Project-Key"),
):
    model = ProjectModel(request.app.state.db_client)
    project = await model.get_by_project_id(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if not verify_project_api_key(x_project_key or "", project.api_key_hash):
        raise HTTPException(status_code=403, detail="Invalid project API key")

    new_key = generate_project_api_key()
    api_key_hash, api_key_prefix = _new_key_record(project_id, new_key)
    updated = await model.update_api_key(
        project_id,
        api_key_hash,
        api_key_prefix,
        expected_hash=project.api_key_hash,
    )
    if not updated:
        raise HTTPException(status_code=409, detail="Project key changed concurrently; retry with the current key")
    return {
        "project_id": project_id,
        "api_key": new_key,
        "key_prefix": api_key_prefix,
        "message": "The previous key is now invalid. Store this key securely.",
    }


@project_router.post("/{project_id}/issue-key")
async def issue_key_for_legacy_project(
    request: Request,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
    x_admin_key: str | None = Header(default=None, alias="X-Project-Admin-Key"),
):
    settings = request.app.state.settings
    if not settings.PROJECT_ADMIN_KEY:
        raise HTTPException(
            status_code=503,
            detail="Legacy project key issuance is disabled; configure PROJECT_ADMIN_KEY.",
        )
    if not x_admin_key or not hmac.compare_digest(x_admin_key, settings.PROJECT_ADMIN_KEY):
        raise HTTPException(status_code=403, detail="Invalid project admin key")

    model = ProjectModel(request.app.state.db_client)
    project = await model.get_by_project_id(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.api_key_hash:
        raise HTTPException(
            status_code=409,
            detail="Project already has an API key; use the rotate-key endpoint.",
        )

    new_key = generate_project_api_key()
    api_key_hash, api_key_prefix = _new_key_record(project_id, new_key)
    updated = await model.update_api_key(
        project_id,
        api_key_hash,
        api_key_prefix,
        expected_hash=None,
    )
    if not updated:
        raise HTTPException(status_code=409, detail="A project key was issued concurrently")
    return {
        "project_id": project_id,
        "api_key": new_key,
        "key_prefix": api_key_prefix,
        "message": "Store this key securely; it will not be shown again.",
    }
