import pytest
from qdrant_client import models

from services.vector_store import QdrantVectorStore, VectorStoreError


class FakeQdrantClient:
    def __init__(self, exists=False, vector_size=3):
        self.exists = exists
        self.vector_size = vector_size
        self.payload_schema = {}
        self.created = []
        self.indexes = []
        self.upserted = []
        self.queries = []
        self.deletions = []
        self.closed = False
        self.points = []

    async def collection_exists(self, collection_name):
        return self.exists

    async def create_collection(self, **kwargs):
        self.created.append(kwargs)
        self.exists = True

    async def get_collection(self, collection_name):
        return type(
            "CollectionInfo",
            (),
            {
                "config": type(
                    "Config",
                    (),
                    {
                        "params": type(
                            "Params",
                            (),
                            {
                                "vectors": models.VectorParams(
                                    size=self.vector_size,
                                    distance=models.Distance.COSINE,
                                )
                            },
                        )()
                    },
                )(),
                "payload_schema": self.payload_schema,
            },
        )()

    async def create_payload_index(self, **kwargs):
        self.indexes.append(kwargs)
        data_type = (
            models.PayloadSchemaType.TEXT
            if isinstance(kwargs["field_schema"], models.TextIndexParams)
            else kwargs["field_schema"]
        )
        self.payload_schema[kwargs["field_name"]] = type(
            "PayloadIndex",
            (),
            {"data_type": data_type},
        )()

    async def upsert(self, **kwargs):
        self.upserted.append(kwargs)

    async def query_points(self, **kwargs):
        self.queries.append(kwargs)
        return type("QueryResult", (), {"points": self.points})()

    async def delete(self, **kwargs):
        self.deletions.append(kwargs)

    async def close(self):
        self.closed = True


def make_store(client):
    return QdrantVectorStore(
        url="http://localhost:6333",
        collection_name="test_chunks",
        vector_size=3,
        client=client,
    )


def make_point(point_id="00000000-0000-0000-0000-000000000001"):
    return {
        "id": point_id,
        "vector": [0.1, 0.2, 0.3],
        "payload": {
            "project_id": "projectA",
            "file_id": "report.pdf",
            "mongo_chunk_id": "65f000000000000000000001",
            "generation_id": "generation-1",
            "chunk_text": "This is the source text for BM25.",
        },
    }


@pytest.mark.asyncio
async def test_ensure_collection_creates_vector_schema_and_payload_indexes():
    client = FakeQdrantClient()
    store = make_store(client)

    await store.ensure_collection()

    assert len(client.created) == 1
    vector_config = client.created[0]["vectors_config"]
    assert vector_config.size == 3
    assert vector_config.distance == models.Distance.COSINE
    assert {item["field_name"] for item in client.indexes} == {
        "project_id", "file_id", "generation_id", "chunk_text"
    }
    text_index = next(item for item in client.indexes if item["field_name"] == "chunk_text")
    assert text_index["field_schema"].scoring is True


@pytest.mark.asyncio
async def test_ensure_collection_does_not_recreate_existing_collection():
    client = FakeQdrantClient(exists=True)
    store = make_store(client)

    await store.ensure_collection()

    assert client.created == []
    assert len(client.indexes) == 4


@pytest.mark.asyncio
async def test_upsert_builds_points_and_validates_payload():
    client = FakeQdrantClient()
    store = make_store(client)

    count = await store.upsert([make_point()])

    assert count == 1
    assert len(client.upserted[0]["points"]) == 1
    assert client.upserted[0]["points"][0].payload["project_id"] == "projectA"


@pytest.mark.asyncio
async def test_upsert_rejects_wrong_dimensions_and_missing_project_scope():
    client = FakeQdrantClient()
    store = make_store(client)

    bad_dimension = make_point()
    bad_dimension["vector"] = [0.1, 0.2]
    with pytest.raises(ValueError, match="dimension mismatch"):
        await store.upsert([bad_dimension])

    missing_scope = make_point()
    missing_scope["payload"] = {**missing_scope["payload"], "project_id": ""}
    with pytest.raises(ValueError, match="missing required fields"):
        await store.upsert([missing_scope])


@pytest.mark.asyncio
async def test_search_always_filters_by_project_and_can_filter_generation():
    client = FakeQdrantClient()
    store = make_store(client)

    await store.search(
        query_vector=[0.1, 0.2, 0.3],
        query_text="find this phrase",
        project_id="projectA",
        generation_id="generation-1",
    )

    query = client.queries[0]
    assert query["query"].fusion == models.Fusion.RRF
    assert len(query["prefetch"]) == 2
    dense_filter = query["prefetch"][0].filter
    lexical_prefetch = query["prefetch"][1]
    lexical_filter = lexical_prefetch.filter
    dense_conditions = {item.key: item.match.value for item in dense_filter.must}
    lexical_conditions = {item.key: item.match.value for item in lexical_filter.must}
    assert dense_conditions == {
        "project_id": "projectA",
        "generation_id": "generation-1",
    }
    assert lexical_conditions == dense_conditions
    assert lexical_prefetch.using == "chunk_text"
    assert lexical_prefetch.query.text == "find this phrase"


@pytest.mark.asyncio
async def test_search_requires_project_scope():
    store = make_store(FakeQdrantClient())

    with pytest.raises(ValueError, match="project_id is required"):
        await store.search(query_vector=[0.1, 0.2, 0.3], query_text="q", project_id="")


@pytest.mark.asyncio
async def test_delete_file_filters_by_both_project_and_file():
    client = FakeQdrantClient()
    store = make_store(client)

    await store.delete_file(project_id="projectA", file_id="report.pdf")

    selector = client.deletions[0]["points_selector"]
    conditions = {condition.key: condition.match.value for condition in selector.filter.must}
    assert conditions == {"project_id": "projectA", "file_id": "report.pdf"}


@pytest.mark.asyncio
async def test_delete_generation_filters_by_generation_too():
    client = FakeQdrantClient()
    store = make_store(client)

    await store.delete_generation(
        project_id="projectA",
        file_id="report.pdf",
        generation_id="generation-1",
    )

    selector = client.deletions[0]["points_selector"]
    conditions = {condition.key: condition.match.value for condition in selector.filter.must}
    assert conditions == {
        "project_id": "projectA",
        "file_id": "report.pdf",
        "generation_id": "generation-1",
    }


@pytest.mark.asyncio
async def test_close_closes_qdrant_client():
    client = FakeQdrantClient()
    await make_store(client).close()

    assert client.closed is True



@pytest.mark.asyncio
async def test_existing_collection_with_wrong_vector_size_is_rejected():
    store = make_store(FakeQdrantClient(exists=True, vector_size=768))

    with pytest.raises(VectorStoreError, match="schema does not match"):
        await store.ensure_collection()



@pytest.mark.asyncio
async def test_ensure_collection_is_idempotent_for_existing_payload_indexes():
    client = FakeQdrantClient()
    store = make_store(client)

    await store.ensure_collection()
    first_index_count = len(client.indexes)
    await store.ensure_collection()

    assert first_index_count == 4
    assert len(client.indexes) == first_index_count



@pytest.mark.asyncio
async def test_search_can_filter_to_active_generation_ids():
    client = FakeQdrantClient()
    store = make_store(client)

    await store.search(
        query_vector=[0.1, 0.2, 0.3],
        query_text="query text",
        project_id="projectA",
        generation_ids=["generation-1", "generation-2"],
    )

    conditions = client.queries[0]["prefetch"][0].filter.must
    generation_condition = next(item for item in conditions if item.key == "generation_id")
    assert generation_condition.match.any == ["generation-1", "generation-2"]


@pytest.mark.asyncio
async def test_search_returns_empty_without_querying_when_no_active_generations():
    client = FakeQdrantClient()
    store = make_store(client)

    results = await store.search(
        query_vector=[0.1, 0.2, 0.3],
        query_text="query text",
        project_id="projectA",
        generation_ids=[],
    )

    assert results == []
    assert client.queries == []



@pytest.mark.asyncio
async def test_search_requires_generation_filter():
    store = make_store(FakeQdrantClient())

    with pytest.raises(ValueError, match="generation filter is required"):
        await store.search(
            query_vector=[0.1, 0.2, 0.3],
            query_text="query text",
            project_id="projectA",
        )



@pytest.mark.asyncio
async def test_hybrid_search_requires_non_empty_query_text():
    store = make_store(FakeQdrantClient())

    with pytest.raises(ValueError, match="query_text is required"):
        await store.search(
            query_vector=[0.1, 0.2, 0.3],
            query_text=" ",
            project_id="projectA",
            generation_ids=["generation-1"],
        )
