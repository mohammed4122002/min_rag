"""Liveness and readiness probes for container orchestration."""

import logging

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger("uvicorn.error")

health_router = APIRouter(tags=["health"])


@health_router.get("/health/live")
async def liveness():
    return {"status": "alive"}


@health_router.get("/health/ready")
async def readiness(request: Request):
    dependencies = {
        "mongodb": "unavailable",
        "qdrant": "unavailable",
        "llm": "configured" if getattr(request.app.state, "llm_provider", None) else "disabled",
    }

    try:
        await request.app.state.mongo_conn.admin.command("ping")
        dependencies["mongodb"] = "ok"
    except Exception:
        logger.exception("MongoDB readiness check failed")

    try:
        await request.app.state.vector_store.health_check()
        dependencies["qdrant"] = "ok"
    except Exception:
        logger.exception("Qdrant readiness check failed")

    if dependencies["mongodb"] != "ok" or dependencies["qdrant"] != "ok":
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "dependencies": dependencies},
        )

    return {"status": "ready", "dependencies": dependencies}
