import asyncio
import os
from uuid import uuid4

import pytest
import pytest_asyncio
from motor.motor_asyncio import AsyncIOMotorClient

from services.rate_limiter import MongoRateLimiter, RateLimitExceeded


@pytest_asyncio.fixture
async def rate_limiter():
    client = AsyncIOMotorClient(os.environ["MONGODB_URL"])
    database_name = f"mini_rag_rate_limits_{uuid4().hex}"
    database = client[database_name]
    limiter = MongoRateLimiter(database)
    try:
        await limiter.init_collection()
        yield limiter
    finally:
        await client.drop_database(database_name)
        client.close()


@pytest.mark.asyncio
async def test_fixed_window_allows_limit_and_rejects_next_request(rate_limiter):
    first = await rate_limiter.check("project:one", limit=2, window_seconds=60)
    second = await rate_limiter.check("project:one", limit=2, window_seconds=60)

    assert first["remaining"] == 1
    assert second["remaining"] == 0

    with pytest.raises(RateLimitExceeded) as error:
        await rate_limiter.check("project:one", limit=2, window_seconds=60)

    assert error.value.retry_after >= 1


@pytest.mark.asyncio
async def test_rate_limits_are_isolated_by_subject(rate_limiter):
    await rate_limiter.check("project:one", limit=1, window_seconds=60)
    result = await rate_limiter.check("project:two", limit=1, window_seconds=60)

    assert result["remaining"] == 0


@pytest.mark.asyncio
async def test_concurrent_requests_cannot_exceed_fixed_window_limit(rate_limiter):
    results = await asyncio.gather(
        *[
            rate_limiter.check("project:concurrent", limit=5, window_seconds=60)
            for _ in range(10)
        ],
        return_exceptions=True,
    )

    allowed = [item for item in results if isinstance(item, dict)]
    rejected = [item for item in results if isinstance(item, RateLimitExceeded)]
    assert len(allowed) == 5
    assert len(rejected) == 5


@pytest.mark.asyncio
async def test_rate_limit_storage_does_not_keep_raw_subject(rate_limiter):
    subject = "project:secret-project-identifier"
    await rate_limiter.check(subject, limit=2, window_seconds=60)

    record = await rate_limiter.collection.find_one({})
    assert record is not None
    assert subject not in str(record)
    assert "subject_hash" in record
