"""Project API-key generation, hashing, and request authentication."""

import hashlib
import hmac
import secrets

from fastapi import Header, HTTPException, Path, Request

from models.ProjectModel import ProjectModel
from services.rate_limiter import RateLimitExceeded


def generate_project_api_key() -> str:
    return "mrk_" + secrets.token_urlsafe(32)


def hash_project_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def verify_project_api_key(api_key: str, stored_hash: str | None) -> bool:
    if not api_key or not stored_hash:
        return False
    return hmac.compare_digest(hash_project_api_key(api_key), stored_hash)


async def _check_limit(request: Request, subject: str, *, limit: int, window_seconds: int):
    try:
        await request.app.state.rate_limiter.check(
            subject,
            limit=limit,
            window_seconds=window_seconds,
        )
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="Request rate limit exceeded",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc


async def require_project_access(
    request: Request,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
    x_project_key: str | None = Header(default=None, alias="X-Project-Key"),
):
    settings = request.app.state.settings
    project_model = ProjectModel(request.app.state.db_client)
    if settings.AUTH_REQUIRED:
        client_host = getattr(getattr(request, "client", None), "host", "unknown")
        await _check_limit(
            request,
            f"auth-ip:{client_host}",
            limit=settings.AUTH_ATTEMPTS_PER_IP,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
        )
        project = await project_model.get_by_project_id(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        if not x_project_key:
            raise HTTPException(status_code=401, detail="X-Project-Key header is required")
        if not verify_project_api_key(x_project_key, project.api_key_hash):
            raise HTTPException(status_code=403, detail="Invalid project API key")
    else:
        project = await project_model.get_project_or_create_one(project_id)

    await _check_limit(
        request,
        f"project:{project.id}",
        limit=settings.RATE_LIMIT_REQUESTS,
        window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
    )
    return project
