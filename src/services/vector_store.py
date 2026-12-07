"""Project-scoped asynchronous Qdrant vector storage."""

import math
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models


class VectorStoreError(RuntimeError):
    """Raised when vector storage operations cannot be completed."""


class QdrantVectorStore:
    REQUIRED_PAYLOAD_FIELDS = (
        "project_id", "file_id", "mongo_chunk_id", "generation_id", "chunk_text"
    )

    def __init__(
        self,
        *,
        url: str,
        collection_name: str,
        vector_size: int,
        api_key: str | None = None,
        client: Any | None = None,
    ):
        if not url.strip():
            raise ValueError("Qdrant URL must not be empty")
        if not collection_name.strip():
            raise ValueError("collection_name must not be empty")
        if vector_size < 1:
            raise ValueError("vector_size must be positive")

        self.collection_name = collection_name
        self.vector_size = vector_size
        self.client = client or AsyncQdrantClient(url=url, api_key=api_key)

    async def ensure_collection(self) -> None:
        try:
            exists = await self.client.collection_exists(self.collection_name)
            if not exists:
                await self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )

            collection = await self.client.get_collection(self.collection_name)
            vectors_config = collection.config.params.vectors
            if not isinstance(vectors_config, models.VectorParams):
                raise VectorStoreError(
                    "Qdrant collection must use one unnamed dense vector"
                )
            if (
                vectors_config.size != self.vector_size
                or vectors_config.distance != models.Distance.COSINE
            ):
                raise VectorStoreError(
                    "Qdrant collection vector schema does not match "
                    "the configured dimensions and cosine distance"
                )

            payload_schema = collection.payload_schema or {}
            for field_name in ("project_id", "file_id", "generation_id"):
                existing_index = payload_schema.get(field_name)
                if existing_index is not None:
                    if existing_index.data_type != models.PayloadSchemaType.KEYWORD:
                        raise VectorStoreError(
                            f"Qdrant payload index {field_name} must use keyword type"
                        )
                    continue
                await self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )

            text_index = payload_schema.get("chunk_text")
            if text_index is not None:
                if text_index.data_type != models.PayloadSchemaType.TEXT:
                    raise VectorStoreError("Qdrant chunk_text index must use text type")
            else:
                await self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="chunk_text",
                    field_schema=models.TextIndexParams(
                        type=models.TextIndexType.TEXT,
                        scoring=True,
                    ),
                    wait=True,
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Could not initialize Qdrant collection") from exc

    def _validate_vector(self, vector: Sequence[float]) -> list[float]:
        values = [float(value) for value in vector]
        if len(values) != self.vector_size:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.vector_size}, received {len(values)}"
            )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Vector contains a non-finite value")
        return values

    async def upsert(
        self,
        points: Sequence[dict[str, Any]],
    ) -> int:
        if not points:
            return 0

        qdrant_points = []
        seen_ids = set()
        for point in points:
            point_id = point.get("id")
            if not isinstance(point_id, (str, int, UUID)):
                raise ValueError("Each vector point requires a UUID, string, or integer id")
            if point_id in seen_ids:
                raise ValueError("Vector point IDs must be unique within a batch")
            seen_ids.add(point_id)

            payload = point.get("payload")
            if not isinstance(payload, dict):
                raise ValueError("Each vector point requires a payload object")
            missing = [field for field in self.REQUIRED_PAYLOAD_FIELDS if not payload.get(field)]
            if missing:
                raise ValueError("Vector payload is missing required fields: " + ", ".join(missing))

            qdrant_points.append(
                models.PointStruct(
                    id=point_id,
                    vector=self._validate_vector(point.get("vector", [])),
                    payload=payload,
                )
            )

        try:
            await self.client.upsert(
                collection_name=self.collection_name,
                points=qdrant_points,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError("Could not upsert vector points") from exc
        return len(qdrant_points)

    async def search(
        self,
        *,
        query_vector: Sequence[float],
        query_text: str,
        project_id: str,
        limit: int = 5,
        file_id: str | None = None,
        generation_id: str | None = None,
        generation_ids: Sequence[str] | None = None,
    ):
        if not project_id:
            raise ValueError("project_id is required for vector search")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text is required for hybrid search")
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        if not generation_id and generation_ids is None:
            raise ValueError("A generation filter is required for vector search")

        conditions = [
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            )
        ]
        if file_id:
            conditions.append(
                models.FieldCondition(key="file_id", match=models.MatchValue(value=file_id))
            )
        if generation_id:
            conditions.append(
                models.FieldCondition(
                    key="generation_id",
                    match=models.MatchValue(value=generation_id),
                )
            )
        if generation_ids is not None:
            if not generation_ids:
                return []
            conditions.append(
                models.FieldCondition(
                    key="generation_id",
                    match=models.MatchAny(any=list(generation_ids)),
                )
            )

        try:
            query_filter = models.Filter(must=conditions)
            candidate_limit = min(max(limit * 4, 20), 100)
            response = await self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=self._validate_vector(query_vector),
                        filter=query_filter,
                        limit=candidate_limit,
                    ),
                    models.Prefetch(
                        query=models.TextQuery(text=query_text),
                        using="chunk_text",
                        filter=query_filter,
                        limit=candidate_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            return response.points
        except Exception as exc:
            raise VectorStoreError("Vector search failed") from exc

    async def delete_file(self, *, project_id: str, file_id: str) -> None:
        if not project_id or not file_id:
            raise ValueError("project_id and file_id are required for vector deletion")

        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="project_id",
                        match=models.MatchValue(value=project_id),
                    ),
                    models.FieldCondition(
                        key="file_id",
                        match=models.MatchValue(value=file_id),
                    ),
                ]
            )
        )
        try:
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=selector,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError("Could not delete file vectors") from exc

    async def delete_generation(
        self,
        *,
        project_id: str,
        file_id: str,
        generation_id: str,
    ) -> None:
        if not project_id or not file_id or not generation_id:
            raise ValueError("project_id, file_id, and generation_id are required")

        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
                    models.FieldCondition(key="file_id", match=models.MatchValue(value=file_id)),
                    models.FieldCondition(
                        key="generation_id",
                        match=models.MatchValue(value=generation_id),
                    ),
                ]
            )
        )
        try:
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=selector,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError("Could not delete vector generation") from exc

    async def health_check(self) -> bool:
        try:
            await self.client.get_collection(self.collection_name)
            return True
        except Exception as exc:
            raise VectorStoreError("Qdrant collection is not ready") from exc

    async def close(self) -> None:
        await self.client.close()
