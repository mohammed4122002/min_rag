import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from fastapi import HTTPException

from controllers.ProjectController import ProjectController
from models.ChunkModel import ChunkModel
from models.DocumentModel import DocumentModel
from models.ProjectModel import ProjectModel
from models.db_schemes import DataChunk, Document, DocumentStatus
from routes.data import delete_project_document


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
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db_client=route_db)))

    result = await delete_project_document(request, "projectA", file_id)

    assert result["deleted_chunks"] == 1
    assert result["deleted_file"] is True
    assert result["deleted_document_record"] is True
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
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db_client=route_db)))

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
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db_client=route_db)))

    with pytest.raises(HTTPException) as error:
        await delete_project_document(request, "projectA", "stored.pdf")

    assert error.value.status_code == 400
    retained = await document_model.get_by_file_id(project.id, "stored.pdf")
    assert retained is not None
    assert retained.status == DocumentStatus.FAILED
    assert "Unsafe stored filename" in retained.last_error
