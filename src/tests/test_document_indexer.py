import pytest
from bson import ObjectId

from models.db_schemes import DataChunk
from services.document_indexer import DocumentIndexer, DocumentIndexingError


class FakeEmbeddingProvider:
    def __init__(self, vectors=None, error=None):
        self.vectors = [[0.1, 0.2, 0.3]] if vectors is None else vectors
        self.error = error
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(texts)
        if self.error:
            raise self.error
        return self.vectors


class FakeVectorStore:
    def __init__(self, fail_on_upsert=False):
        self.upserted = []
        self.deleted_generations = []
        self.fail_on_upsert = fail_on_upsert

    async def upsert(self, points):
        if self.fail_on_upsert:
            raise RuntimeError("Qdrant unavailable")
        self.upserted.extend(points)

    async def delete_generation(self, **kwargs):
        self.deleted_generations.append(kwargs)


def make_chunk(chunk_id=None, order=1, file_id="report.pdf", project_id=None):
    return DataChunk(
        _id=chunk_id or ObjectId(),
        chunk_text=f"chunk {order}",
        chunk_metadata={
            "file_id": file_id,
            "source_name": "report.pdf",
            "page_number": 2,
            "char_start": 100,
            "char_end": 120,
        },
        chunk_order=order,
        chunk_project_id=project_id or ObjectId(),
    )


@pytest.mark.asyncio
async def test_indexer_embeds_and_upserts_project_scoped_points():
    project_id = ObjectId()
    chunk = make_chunk(project_id=project_id)
    provider = FakeEmbeddingProvider(vectors=[[0.1, 0.2, 0.3]])
    store = FakeVectorStore()
    indexer = DocumentIndexer(
        embedding_provider=provider,
        vector_store=store,
        model_name="test-model",
        batch_size=4,
    )

    count = await indexer.index_chunks(
        project_id=str(project_id),
        file_id="report.pdf",
        generation_id="generation-1",
        chunks=[chunk],
    )

    assert count == 1
    assert provider.calls == [["chunk 1"]]
    point = store.upserted[0]
    assert point["payload"]["project_id"] == str(project_id)
    assert point["payload"]["file_id"] == "report.pdf"
    assert point["payload"]["mongo_chunk_id"] == str(chunk.id)
    assert point["payload"]["generation_id"] == "generation-1"
    assert point["payload"]["chunk_text"] == "chunk 1"
    assert point["payload"]["page_number"] == 2
    assert len(point["id"]) == 36
    assert store.deleted_generations == []


@pytest.mark.asyncio
async def test_indexer_splits_upserts_into_batches():
    project_id = ObjectId()
    chunks = [make_chunk(order=index, project_id=project_id) for index in range(1, 4)]
    provider = FakeEmbeddingProvider(
        vectors=[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5]]
    )

    class BatchStore(FakeVectorStore):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        async def upsert(self, points):
            self.batch_sizes.append(len(points))
            await super().upsert(points)

    store = BatchStore()
    indexer = DocumentIndexer(
        embedding_provider=provider,
        vector_store=store,
        model_name="test-model",
        batch_size=2,
    )

    assert await indexer.index_chunks(
        project_id=str(project_id),
        file_id="report.pdf",
        generation_id="generation-2",
        chunks=chunks,
    ) == 3
    assert store.batch_sizes == [2, 1]


@pytest.mark.asyncio
async def test_indexer_rejects_empty_and_unpersisted_chunks():
    provider = FakeEmbeddingProvider()
    store = FakeVectorStore()
    indexer = DocumentIndexer(
        embedding_provider=provider,
        vector_store=store,
        model_name="test-model",
    )

    with pytest.raises(ValueError, match="empty chunk"):
        await indexer.index_chunks(
            project_id="project-a",
            file_id="report.pdf",
            generation_id="generation-1",
            chunks=[],
        )

    unpersisted = DataChunk(
        chunk_text="not saved",
        chunk_metadata={"file_id": "report.pdf"},
        chunk_order=1,
        chunk_project_id=ObjectId(),
    )
    with pytest.raises(ValueError, match="persisted"):
        await indexer.index_chunks(
            project_id="project-a",
            file_id="report.pdf",
            generation_id="generation-1",
            chunks=[unpersisted],
        )


@pytest.mark.asyncio
async def test_indexer_cleans_partial_generation_when_upsert_fails():
    project_id = ObjectId()
    chunk = make_chunk(project_id=project_id)
    store = FakeVectorStore(fail_on_upsert=True)
    indexer = DocumentIndexer(
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=store,
        model_name="test-model",
    )

    with pytest.raises(DocumentIndexingError, match="indexing failed"):
        await indexer.index_chunks(
            project_id=str(project_id),
            file_id="report.pdf",
            generation_id="generation-failed",
            chunks=[chunk],
        )

    assert store.deleted_generations == [
        {
            "project_id": str(project_id),
            "file_id": "report.pdf",
            "generation_id": "generation-failed",
        }
    ]


@pytest.mark.asyncio
async def test_indexer_cleans_generation_when_embedding_count_is_wrong():
    project_id = ObjectId()
    chunk = make_chunk(project_id=project_id)
    store = FakeVectorStore()
    indexer = DocumentIndexer(
        embedding_provider=FakeEmbeddingProvider(vectors=[]),
        vector_store=store,
        model_name="test-model",
    )

    with pytest.raises(DocumentIndexingError, match="count mismatch"):
        await indexer.index_chunks(
            project_id=str(project_id),
            file_id="report.pdf",
            generation_id="generation-failed",
            chunks=[chunk],
        )

    assert store.deleted_generations



@pytest.mark.asyncio
async def test_same_chunk_gets_distinct_point_id_for_new_generation():
    project_id = ObjectId()
    chunk = make_chunk(project_id=project_id)
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    indexer = DocumentIndexer(
        embedding_provider=provider,
        vector_store=store,
        model_name="test-model",
    )

    for generation_id in ("generation-1", "generation-2"):
        await indexer.index_chunks(
            project_id=str(project_id),
            file_id="report.pdf",
            generation_id=generation_id,
            chunks=[chunk],
        )

    assert store.upserted[0]["id"] != store.upserted[1]["id"]
