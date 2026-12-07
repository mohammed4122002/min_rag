"""MongoDB-backed fixed-window rate limiting for API subjects."""

import hashlib
import math
import time
from datetime import datetime, timedelta, timezone

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from models.enums.DataBaseEnum import DataBaseEnum


class RateLimitExceeded(RuntimeError):
    def __init__(self, retry_after: int):
        self.retry_after = max(1, retry_after)
        super().__init__("Rate limit exceeded")


class MongoRateLimiter:
    def __init__(self, db_client: object):
        self.collection = db_client[DataBaseEnum.COLLECTION_RATE_LIMIT_NAME.value]

    async def init_collection(self):
        await self.collection.create_index(
            "expires_at",
            name="rate_limit_expiry_ttl",
            expireAfterSeconds=0,
        )

    async def check(
        self,
        subject: str,
        *,
        limit: int,
        window_seconds: int,
    ) -> dict[str, int]:
        if not subject:
            raise ValueError("subject is required")
        if limit < 1 or window_seconds < 1:
            raise ValueError("limit and window_seconds must be positive")

        now = time.time()
        bucket = int(now // window_seconds)
        window_start = bucket * window_seconds
        reset_after = max(1, math.ceil(window_start + window_seconds - now))
        subject_hash = hashlib.sha256(subject.encode("utf-8")).hexdigest()
        record_id = f"{subject_hash}:{bucket}"
        expires_at = datetime.fromtimestamp(
            window_start + (window_seconds * 2),
            tz=timezone.utc,
        )

        try:
            record = await self.collection.find_one_and_update(
                {"_id": record_id},
                {
                    "$inc": {"count": 1},
                    "$setOnInsert": {
                        "subject_hash": subject_hash,
                        "bucket": bucket,
                        "expires_at": expires_at,
                    },
                },
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            record = await self.collection.find_one_and_update(
                {"_id": record_id},
                {"$inc": {"count": 1}},
                return_document=ReturnDocument.AFTER,
            )

        count = record["count"]
        if count > limit:
            raise RateLimitExceeded(reset_after)

        return {
            "limit": limit,
            "remaining": max(0, limit - count),
            "reset_after": reset_after,
        }
