import json
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from fastapi import HTTPException

from controllers.ProcessController import ProcessController
from controllers.ProjectController import ProjectController
from models.ChunkModel import ChunkModel
from models.DocumentModel import DocumentModel
from models.ProjectModel import ProjectModel
from models.db_schemes import DataChunk, Document, DocumentStatus
from routes.data import (
    answer_project_documents,
    delete_project_document,
    process_endpoint,
    search_project_documents,
)
from routes.schemes.data import ProcessRequest, SearchRequest
from langchain_core.documents import Document as LangChainDocument


@pytest_asyncio.fixture
async def route_db():
    client = AsyncIOMotorClient(os.environ["MONGODB_URL"])
    database_name = f"mini_rag_document_routes_{uuid4().hex}"
    database = client[database_name]
    try:
        await ProjectModel(database).init_collection()
        await ChunkModel(database).init_collection()
        await DocumentModel(database).init_collection()
        yield database
    finally:
        await client.drop_database(database_name)
        client.close()


class FakeEmbeddingProvider:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


class FakeLLMProvider:
    def __init__(self, answer="The source supports this answer [S1]."):
        self.answer = answer
        self.calls = []

    async def generate_answer(self, *, question, sources):
        self.calls.append({"question": question, "sources": sources})
        return self.answer


class FakeVectorStore:
    def __init__(self, *, fail_upsert=False, fail_delete=False):
        self.points = []
        self.deleted_generations = []
        self.deleted_files = []
        self.fail_upsert = fail_upsert
        self.fail_delete = fail_delete
        self.search_results = []
        self.search_calls = []

    async def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return self.search_results

    async def upsert(self, points):
        if self.fail_upsert:
            raise RuntimeError("Qdrant upsert failed")
        self.points.extend(points)

    async def delete_generation(self, **kwargs):
        self.deleted_generations.append(kwargs)

    async def delete_file(self, **kwargs):
        self.deleted_files.append(kwargs)
        if self.fail_delete:
            raise RuntimeError("Qdrant delete failed")


def make_request(database, vector_store=None):
    state = SimpleNamespace(
        db_client=database,
        vector_store=vector_store or FakeVectorStore(),
        embedding_provider=FakeEmbeddingProvider(),
        embedding_model="test-model",
        embedding_batch_size=16,
        llm_provider=FakeLLMProvider(),
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


def make_document(project, file_id="stored.pdf", stored_filename=None):
    return Document(
        file_id=file_id,
        project_id=project.id,
        project_key=project.project_id,
        original_filename="original.pdf",
        stored_filename=stored_filename or file_id,
        content_type="application/pdf",
        file_extension=".pdf",
        size_bytes=10,
        sha256="a" * 64,
    )


async def add_chunk(model, project_id, file_id, text):
    await model.create_chunk(
        DataChunk(
            chunk_text=text,
            chunk_metadata={"file_id": file_id},
            chunk_order=1,
            chunk_project_id=project_id,
        )
    )


@pytest.mark.asyncio
async def test_delete_route_removes_only_target_project_document_and_chunks(
    route_db, tmp_path, monkeypatch
):
    project_model = ProjectModel(route_db)
    document_model = DocumentModel(route_db)
    chunk_model = ChunkModel(route_db)
    project_a = await project_model.get_project_or_create_one("projectA")
    project_b = await project_model.get_project_or_create_one("projectB")
    file_id = "shared.pdf"

    await document_model.create_document(make_document(project_a, file_id))
    await document_model.create_document(make_document(project_b, file_id))
    await add_chunk(chunk_model, project_a.id, file_id, "delete this")
    await add_chunk(chunk_model, project_b.id, file_id, "keep this")

    project_a_dir = tmp_path / "projectA"
    project_b_dir = tmp_path / "projectB"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / file_id).write_bytes(b"project A")
    (project_b_dir / file_id).write_bytes(b"project B")

    def project_path(self, project_id):
        return str(tmp_path / project_id)

    monkeypatch.setattr(ProjectController, "get_project_path", project_path)
    vector_store = FakeVectorStore()
    request = make_request(route_db, vector_store)

    result = await delete_project_document(request, "projectA", file_id)

    assert result["deleted_chunks"] == 1
    assert result["deleted_file"] is True
    assert result["deleted_document_record"] is True
    assert vector_store.deleted_files == [
        {"project_id": str(project_a.id), "file_id": file_id}
    ]
    assert not (project_a_dir / file_id).exists()
    assert (project_b_dir / file_id).read_bytes() == b"project B"
    assert await document_model.get_by_file_id(project_a.id, file_id) is None
    assert await document_model.get_by_file_id(project_b.id, file_id) is not None
    assert await chunk_model.collection.count_documents(
        {"chunk_project_id": project_a.id, "chunk_metadata.file_id": file_id}
    ) == 0
    assert await chunk_model.collection.count_documents(
        {"chunk_project_id": project_b.id, "chunk_metadata.file_id": file_id}
    ) == 1


@pytest.mark.asyncio
async def test_delete_route_rejects_document_being_processed(route_db, tmp_path, monkeypatch):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project))
    await document_model.update_status(
        project.id, "stored.pdf", DocumentStatus.PROCESSING.value
    )

    monkeypatch.setattr(
        ProjectController,
        "get_project_path",
        lambda self, project_id: str(tmp_path / project_id),
    )
    request = make_request(route_db)

    with pytest.raises(HTTPException) as error:
        await delete_project_document(request, "projectA", "stored.pdf")

    assert error.value.status_code == 409
    assert await document_model.get_by_file_id(project.id, "stored.pdf") is not None


@pytest.mark.asyncio
async def test_delete_route_retains_registry_when_stored_filename_is_unsafe(
    route_db, tmp_path, monkeypatch
):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    monkeypatch.setattr(
        ProjectController,
        "get_project_path",
        lambda self, project_id: str(tmp_path / project_id),
    )
    document_model = DocumentModel(route_db)
    await document_model.create_document(
        make_document(project, stored_filename="../outside.pdf")
    )
    request = make_request(route_db)

    with pytest.raises(HTTPException) as error:
        await delete_project_document(request, "projectA", "stored.pdf")

    assert error.value.status_code == 400
    retained = await document_model.get_by_file_id(project.id, "stored.pdf")
    assert retained is not None
    assert retained.status == DocumentStatus.FAILED
    assert "Unsafe stored filename" in retained.last_error



@pytest.mark.asyncio
async def test_process_route_indexes_chunks_and_activates_generation(
    route_db, tmp_path, monkeypatch
):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project, "report.txt"))
    await document_model.mark_processed_with_vectors(
        project.id,
        "report.txt",
        chunk_count=1,
        generation_id="previous-generation",
        embedding_model="previous-model",
        vector_count=1,
    )

    monkeypatch.setattr(
        ProjectController,
        "get_project_path",
        lambda self, project_id: str(tmp_path / project_id),
    )
    monkeypatch.setattr(
        ProcessController,
        "get_file_content",
        lambda self, file_id: [LangChainDocument(page_content="raw text")],
    )
    monkeypatch.setattr(
        ProcessController,
        "process_file_content",
        lambda self, **kwargs: [
            LangChainDocument(
                page_content="indexed chunk",
                metadata={
                    "source_name": "report.txt",
                    "page_number": 1,
                    "char_start": 0,
                    "char_end": 13,
                },
            )
        ],
    )

    vector_store = FakeVectorStore()
    request = make_request(route_db, vector_store)
    response = await process_endpoint(
        request,
        ProcessRequest(file_id="report.txt"),
        "projectA",
    )
    payload = json.loads(response.body)
    document = await document_model.get_by_file_id(project.id, "report.txt")

    assert payload["indexed_vectors"] == 1
    assert payload["active_generation_id"] == document.active_generation_id
    assert document.status == DocumentStatus.PROCESSED
    assert document.chunk_count == 1
    assert document.vector_count == 1
    assert document.embedding_model == "test-model"
    assert vector_store.points[0]["payload"]["project_id"] == str(project.id)
    assert vector_store.points[0]["payload"]["mongo_chunk_id"]
    assert {
        "project_id": str(project.id),
        "file_id": "report.txt",
        "generation_id": "previous-generation",
    } in vector_store.deleted_generations


@pytest.mark.asyncio
async def test_process_route_marks_document_failed_when_vector_indexing_fails(
    route_db, tmp_path, monkeypatch
):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project, "report.txt"))
    await document_model.mark_processed_with_vectors(
        project.id,
        "report.txt",
        chunk_count=1,
        generation_id="previous-generation",
        embedding_model="previous-model",
        vector_count=1,
    )

    monkeypatch.setattr(
        ProjectController,
        "get_project_path",
        lambda self, project_id: str(tmp_path / project_id),
    )
    monkeypatch.setattr(
        ProcessController,
        "get_file_content",
        lambda self, file_id: [LangChainDocument(page_content="raw text")],
    )
    monkeypatch.setattr(
        ProcessController,
        "process_file_content",
        lambda self, **kwargs: [
            LangChainDocument(page_content="indexed chunk", metadata={"source_name": "report.txt"})
        ],
    )

    vector_store = FakeVectorStore(fail_upsert=True)
    request = make_request(route_db, vector_store)

    with pytest.raises(HTTPException) as error:
        await process_endpoint(
            request,
            ProcessRequest(file_id="report.txt"),
            "projectA",
        )

    document = await document_model.get_by_file_id(project.id, "report.txt")
    assert error.value.status_code == 503
    assert document.status == DocumentStatus.FAILED
    assert document.active_generation_id == "previous-generation"
    assert any(
        item["generation_id"] != "previous-generation"
        for item in vector_store.deleted_generations
    )
    assert not any(
        item["generation_id"] == "previous-generation"
        for item in vector_store.deleted_generations
    )


@pytest.mark.asyncio
async def test_delete_route_retains_document_and_chunks_when_vector_delete_fails(
    route_db, tmp_path, monkeypatch
):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    chunk_model = ChunkModel(route_db)
    await document_model.create_document(make_document(project))
    await add_chunk(chunk_model, project.id, "stored.pdf", "keep until vector deletion succeeds")

    project_dir = tmp_path / "projectA"
    project_dir.mkdir()
    stored_file = project_dir / "stored.pdf"
    stored_file.write_bytes(b"document")
    monkeypatch.setattr(
        ProjectController,
        "get_project_path",
        lambda self, project_id: str(project_dir),
    )
    request = make_request(route_db, FakeVectorStore(fail_delete=True))

    with pytest.raises(HTTPException) as error:
        await delete_project_document(request, "projectA", "stored.pdf")

    retained = await document_model.get_by_file_id(project.id, "stored.pdf")
    assert error.value.status_code == 500
    assert retained is not None
    assert retained.status == DocumentStatus.FAILED
    assert await chunk_model.collection.count_documents(
        {"chunk_project_id": project.id, "chunk_metadata.file_id": "stored.pdf"}
    ) == 1
    assert stored_file.exists()



@pytest.mark.asyncio
async def test_search_route_returns_only_active_project_chunks(route_db):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project, "report.pdf"))
    await document_model.mark_processed_with_vectors(
        project.id,
        "report.pdf",
        chunk_count=1,
        generation_id="active-generation",
        embedding_model="test-model",
        vector_count=1,
    )
    chunk = await ChunkModel(route_db).create_chunk(
        DataChunk(
            chunk_text="The answer is in this paragraph.",
            chunk_metadata={"file_id": "report.pdf", "page_number": 4},
            chunk_order=1,
            chunk_project_id=project.id,
        )
    )

    vector_store = FakeVectorStore()
    vector_store.search_results = [
        SimpleNamespace(
            score=0.93,
            payload={
                "project_id": str(project.id),
                "file_id": "report.pdf",
                "mongo_chunk_id": str(chunk.id),
                "generation_id": "active-generation",
            },
        )
    ]
    request = make_request(route_db, vector_store)

    response = await search_project_documents(
        request,
        SearchRequest(query="Where is the answer?", top_k=3),
        "projectA",
    )

    assert response["results"] == [
        {
            "rank": 1,
            "score": 0.93,
            "file_id": "report.pdf",
            "filename": "original.pdf",
            "chunk_id": str(chunk.id),
            "chunk_order": 1,
            "page_number": 4,
            "text": "The answer is in this paragraph.",
        }
    ]
    assert vector_store.search_calls[0]["project_id"] == str(project.id)
    assert vector_store.search_calls[0]["query_text"] == "Where is the answer?"
    assert vector_store.search_calls[0]["generation_ids"] == ["active-generation"]


@pytest.mark.asyncio
async def test_search_route_ignores_stale_generation_and_cross_project_points(route_db):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project, "report.pdf"))
    await document_model.mark_processed_with_vectors(
        project.id,
        "report.pdf",
        chunk_count=1,
        generation_id="active-generation",
        embedding_model="test-model",
        vector_count=1,
    )
    chunk = await ChunkModel(route_db).create_chunk(
        DataChunk(
            chunk_text="Should not be returned",
            chunk_metadata={"file_id": "report.pdf"},
            chunk_order=1,
            chunk_project_id=project.id,
        )
    )
    vector_store = FakeVectorStore()
    vector_store.search_results = [
        SimpleNamespace(
            score=0.99,
            payload={
                "project_id": str(project.id),
                "file_id": "report.pdf",
                "mongo_chunk_id": str(chunk.id),
                "generation_id": "old-generation",
            },
        ),
        SimpleNamespace(
            score=0.98,
            payload={
                "project_id": "another-project",
                "file_id": "report.pdf",
                "mongo_chunk_id": str(chunk.id),
                "generation_id": "active-generation",
            },
        ),
    ]

    response = await search_project_documents(
        make_request(route_db, vector_store),
        SearchRequest(query="test query"),
        "projectA",
    )

    assert response["results"] == []


@pytest.mark.asyncio
async def test_search_route_skips_qdrant_when_project_has_no_active_generation(route_db):
    await ProjectModel(route_db).get_project_or_create_one("projectA")
    vector_store = FakeVectorStore()

    response = await search_project_documents(
        make_request(route_db, vector_store),
        SearchRequest(query="test query"),
        "projectA",
    )

    assert response["results"] == []
    assert vector_store.search_calls == []



@pytest.mark.asyncio
async def test_answer_route_generates_grounded_answer_with_source_citations(route_db):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project, "report.pdf"))
    await document_model.mark_processed_with_vectors(
        project.id,
        "report.pdf",
        chunk_count=1,
        generation_id="active-generation",
        embedding_model="test-model",
        vector_count=1,
    )
    chunk = await ChunkModel(route_db).create_chunk(
        DataChunk(
            chunk_text="The project deadline is in June.",
            chunk_metadata={"file_id": "report.pdf", "page_number": 7},
            chunk_order=1,
            chunk_project_id=project.id,
        )
    )
    vector_store = FakeVectorStore()
    vector_store.search_results = [
        SimpleNamespace(
            score=0.91,
            payload={
                "project_id": str(project.id),
                "file_id": "report.pdf",
                "mongo_chunk_id": str(chunk.id),
                "generation_id": "active-generation",
            },
        )
    ]
    request = make_request(route_db, vector_store)
    llm_provider = request.app.state.llm_provider

    response = await answer_project_documents(
        request,
        SearchRequest(query="When is the project deadline?", top_k=3),
        "projectA",
    )

    assert response["answer"] == "The source supports this answer [S1]."
    assert response["retrieved_count"] == 1
    assert response["citations"] == [
        {
            "id": "S1",
            "file_id": "report.pdf",
            "filename": "original.pdf",
            "page_number": 7,
            "chunk_id": str(chunk.id),
            "score": 0.91,
        }
    ]
    assert llm_provider.calls[0]["sources"][0]["text"] == "The project deadline is in June."


@pytest.mark.asyncio
async def test_answer_route_does_not_call_llm_when_no_relevant_chunks_exist(route_db):
    await ProjectModel(route_db).get_project_or_create_one("projectA")
    request = make_request(route_db)
    llm_provider = request.app.state.llm_provider

    response = await answer_project_documents(
        request,
        SearchRequest(query="Question with no indexed documents"),
        "projectA",
    )

    assert response["answer"] is None
    assert response["citations"] == []
    assert llm_provider.calls == []


@pytest.mark.asyncio
async def test_answer_route_requires_configured_llm_when_retrieval_has_results(route_db):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project, "report.pdf"))
    await document_model.mark_processed_with_vectors(
        project.id,
        "report.pdf",
        chunk_count=1,
        generation_id="active-generation",
        embedding_model="test-model",
        vector_count=1,
    )
    chunk = await ChunkModel(route_db).create_chunk(
        DataChunk(
            chunk_text="Relevant source passage.",
            chunk_metadata={"file_id": "report.pdf"},
            chunk_order=1,
            chunk_project_id=project.id,
        )
    )
    vector_store = FakeVectorStore()
    vector_store.search_results = [
        SimpleNamespace(
            score=0.9,
            payload={
                "project_id": str(project.id),
                "file_id": "report.pdf",
                "mongo_chunk_id": str(chunk.id),
                "generation_id": "active-generation",
            },
        )
    ]
    request = make_request(route_db, vector_store)
    request.app.state.llm_provider = None

    with pytest.raises(HTTPException) as error:
        await answer_project_documents(
            request,
            SearchRequest(query="Answer this"),
            "projectA",
        )

    assert error.value.status_code == 503


@pytest.mark.asyncio
async def test_answer_route_rejects_citations_not_present_in_retrieved_sources(route_db):
    project = await ProjectModel(route_db).get_project_or_create_one("projectA")
    document_model = DocumentModel(route_db)
    await document_model.create_document(make_document(project, "report.pdf"))
    await document_model.mark_processed_with_vectors(
        project.id,
        "report.pdf",
        chunk_count=1,
        generation_id="active-generation",
        embedding_model="test-model",
        vector_count=1,
    )
    chunk = await ChunkModel(route_db).create_chunk(
        DataChunk(
            chunk_text="Relevant source passage.",
            chunk_metadata={"file_id": "report.pdf"},
            chunk_order=1,
            chunk_project_id=project.id,
        )
    )
    vector_store = FakeVectorStore()
    vector_store.search_results = [
        SimpleNamespace(
            score=0.9,
            payload={
                "project_id": str(project.id),
                "file_id": "report.pdf",
                "mongo_chunk_id": str(chunk.id),
                "generation_id": "active-generation",
            },
        )
    ]
    request = make_request(route_db, vector_store)
    request.app.state.llm_provider = FakeLLMProvider("Unsupported claim [S9].")

    with pytest.raises(HTTPException) as error:
        await answer_project_documents(
            request,
            SearchRequest(query="Answer this"),
            "projectA",
        )

    assert error.value.status_code == 503
