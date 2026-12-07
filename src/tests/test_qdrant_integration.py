"""End-to-end Qdrant test against the service container used in CI."""

import os
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient

from services.vector_store import QdrantVectorStore


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("QDRANT_INTEGRATION_TESTS") != "true",
    reason="Set QDRANT_INTEGRATION_TESTS=true to run against a live Qdrant service",
)
async def test_qdrant_hybrid_bm25_and_dense_query_round_trip():
    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    collection_name = "mini_rag_integration_" + uuid4().hex
    client = AsyncQdrantClient(url=url)
    store = QdrantVectorStore(
        url=url,
        collection_name=collection_name,
        vector_size=3,
        client=client,
    )

    try:
        await store.ensure_collection()
        await store.upsert(
            [
                {
                    "id": str(uuid4()),
                    "vector": [1.0, 0.0, 0.0],
                    "payload": {
                        "project_id": "project-integration",
                        "file_id": "report.txt",
                        "mongo_chunk_id": "65f000000000000000000001",
                        "generation_id": "generation-integration",
                        "chunk_text": "The contract renewal date is the first of October.",
                    },
                }
            ]
        )

        results = await store.search(
            query_vector=[0.0, 1.0, 0.0],
            query_text="contract renewal date October",
            project_id="project-integration",
            generation_ids=["generation-integration"],
            limit=3,
        )

        assert len(results) == 1
        assert results[0].payload["file_id"] == "report.txt"
        assert results[0].payload["generation_id"] == "generation-integration"

        await store.delete_file(
            project_id="project-integration",
            file_id="report.txt",
        )
        after_delete = await store.search(
            query_vector=[0.0, 1.0, 0.0],
            query_text="contract renewal date October",
            project_id="project-integration",
            generation_ids=["generation-integration"],
            limit=3,
        )
        assert after_delete == []
    finally:
        await client.delete_collection(collection_name)
        await client.close()
