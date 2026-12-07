import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest
import pytest_asyncio
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo.errors import DuplicateKeyError

from models.DocumentModel import DocumentModel
from models.db_schemes import Document, DocumentStatus


@pytest_asyncio.fixture
async def document_model():
    client = AsyncIOMotorClient(os.environ["MONGODB_URL"])
    database_name = f"mini_rag_documents_{uuid4().hex}"
    model = DocumentModel(client[database_name])
    try:
        await model.init_collection()
        yield model
    finally:
        await client.drop_database(database_name)
        client.close()


def make_document(project_id, project_key, file_id="file.pdf"):
    return Document(
        file_id=file_id,
        project_id=project_id,
        project_key=project_key,
        original_filename="report.pdf",
        stored_filename=file_id,
        content_type="application/pdf",
        file_extension=".pdf",
        size_bytes=123,
        sha256="a" * 64,
    )


@pytest.mark.asyncio
async def test_create_and_get_document(document_model):
    project_id = ObjectId()
    document = make_document(project_id, "projectA")

    created = await document_model.create_document(document)
    loaded = await document_model.get_by_file_id(project_id, "file.pdf")

    assert created.id is not None
    assert loaded is not None
    assert loaded.file_id == "file.pdf"
    assert loaded.status == DocumentStatus.UPLOADED.value
    assert loaded.size_bytes == 123
    assert loaded.sha256 == "a" * 64


@pytest.mark.asyncio
async def test_file_id_is_unique_only_inside_same_project(document_model):
    project_a = ObjectId()
    project_b = ObjectId()

    await document_model.create_document(make_document(project_a, "projectA"))
    await document_model.create_document(make_document(project_b, "projectB"))

    with pytest.raises(DuplicateKeyError):
        await document_model.create_document(make_document(project_a, "projectA"))

    assert await document_model.collection.count_documents({}) == 2


@pytest.mark.asyncio
async def test_update_status_and_chunk_count(document_model):
    project_id = ObjectId()
    await document_model.create_document(make_document(project_id, "projectA"))

    updated = await document_model.update_status(
        project_id,
        "file.pdf",
        DocumentStatus.PROCESSED.value,
        chunk_count=7,
    )
    loaded = await document_model.get_by_file_id(project_id, "file.pdf")

    assert updated is True
    assert loaded.status == DocumentStatus.PROCESSED.value
    assert loaded.chunk_count == 7
    assert loaded.last_error is None
    assert loaded.updated_at >= loaded.created_at


@pytest.mark.asyncio
async def test_list_documents_is_project_scoped_and_paginated(document_model):
    project_a = ObjectId()
    project_b = ObjectId()
    await document_model.create_document(make_document(project_a, "projectA", "a.pdf"))
    await document_model.create_document(make_document(project_a, "projectA", "b.pdf"))
    await document_model.create_document(make_document(project_b, "projectB", "c.pdf"))

    documents, total = await document_model.list_by_project(project_a, page=1, page_size=1)

    assert total == 2
    assert len(documents) == 1
    assert documents[0].file_id in {"a.pdf", "b.pdf"}


@pytest.mark.asyncio
async def test_delete_document_is_project_scoped(document_model):
    project_a = ObjectId()
    project_b = ObjectId()
    await document_model.create_document(make_document(project_a, "projectA"))
    await document_model.create_document(make_document(project_b, "projectB"))

    assert await document_model.delete_by_file_id(project_a, "file.pdf") is True
    assert await document_model.get_by_file_id(project_a, "file.pdf") is None
    assert await document_model.get_by_file_id(project_b, "file.pdf") is not None


def test_document_defaults_and_validation():
    document = make_document(ObjectId(), "projectA")

    assert document.status == DocumentStatus.UPLOADED
    assert document.chunk_count == 0
    assert document.active_generation_id is None
    assert document.embedding_model is None
    assert document.vector_count == 0
    assert document.created_at.tzinfo == timezone.utc
    assert document.updated_at.tzinfo == timezone.utc

    with pytest.raises(ValueError):
        Document.model_validate({**document.model_dump(), "size_bytes": -1})



@pytest.mark.asyncio
async def test_claim_status_blocks_conflicting_lifecycle_states(document_model):
    project_id = ObjectId()
    await document_model.create_document(make_document(project_id, "projectA"))

    claimed = await document_model.claim_status(
        project_id,
        "file.pdf",
        DocumentStatus.PROCESSING.value,
        blocked_statuses=[DocumentStatus.PROCESSING.value, DocumentStatus.DELETING.value],
    )
    blocked_delete = await document_model.claim_status(
        project_id,
        "file.pdf",
        DocumentStatus.DELETING.value,
        blocked_statuses=[DocumentStatus.PROCESSING.value, DocumentStatus.DELETING.value],
    )
    loaded = await document_model.get_by_file_id(project_id, "file.pdf")

    assert claimed is True
    assert blocked_delete is False
    assert loaded.status == DocumentStatus.PROCESSING



@pytest.mark.asyncio
async def test_mark_processed_with_vectors_persists_active_generation(document_model):
    project_id = ObjectId()
    await document_model.create_document(make_document(project_id, "projectA"))

    updated = await document_model.mark_processed_with_vectors(
        project_id,
        "file.pdf",
        chunk_count=4,
        generation_id="generation-1",
        embedding_model="test-model",
        vector_count=4,
    )
    loaded = await document_model.get_by_file_id(project_id, "file.pdf")

    assert updated is True
    assert loaded.status == DocumentStatus.PROCESSED
    assert loaded.chunk_count == 4
    assert loaded.active_generation_id == "generation-1"
    assert loaded.embedding_model == "test-model"
    assert loaded.vector_count == 4
    assert loaded.last_error is None






@pytest.mark.asyncio
async def test_get_active_generation_ids_filters_project_and_processed_status(document_model):
    project_a = ObjectId()
    project_b = ObjectId()
    await document_model.collection.insert_many([
        {
            "project_id": project_a,
            "file_id": "one.pdf",
            "status": "processed",
            "active_generation_id": "gen-a",
        },
        {
            "project_id": project_a,
            "file_id": "two.pdf",
            "status": "failed",
            "active_generation_id": "gen-failed",
        },
        {
            "project_id": project_b,
            "file_id": "three.pdf",
            "status": "processed",
            "active_generation_id": "gen-b",
        },
    ])

    assert await document_model.get_active_generation_ids(project_a) == ["gen-a"]


@pytest.mark.asyncio
async def test_get_by_file_ids_returns_only_processed_project_documents(document_model):
    project_a = ObjectId()
    project_b = ObjectId()
    await document_model.collection.insert_many([
        {
            "project_id": project_a,
            "file_id": "one.pdf",
            "project_key": "projectA",
            "original_filename": "one.pdf",
            "stored_filename": "one.pdf",
            "content_type": "application/pdf",
            "file_extension": ".pdf",
            "size_bytes": 10,
            "sha256": "a" * 64,
            "status": "processed",
        },
        {
            "project_id": project_b,
            "file_id": "two.pdf",
            "project_key": "projectB",
            "original_filename": "two.pdf",
            "stored_filename": "two.pdf",
            "content_type": "application/pdf",
            "file_extension": ".pdf",
            "size_bytes": 10,
            "sha256": "b" * 64,
            "status": "processed",
        },
    ])

    documents = await document_model.get_by_file_ids(project_a, ["one.pdf", "two.pdf"])

    assert [document.file_id for document in documents] == ["one.pdf"]
