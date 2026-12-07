import os
from uuid import uuid4

import pytest
import pytest_asyncio
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient

from models.ChunkModel import ChunkModel
from models.db_schemes import DataChunk
from routes.schemes.data import ProcessRequest


@pytest_asyncio.fixture
async def mongo_model():
    mongo_url = os.environ["MONGODB_URL"]
    client = AsyncIOMotorClient(mongo_url)
    database_name = f"mini_rag_test_{uuid4().hex}"
    database = client[database_name]
    model = ChunkModel(database)
    try:
        await model.init_collection()
        yield model
    finally:
        await client.drop_database(database_name)
        client.close()


def make_chunks(project_id, file_id, count, prefix):
    return [
        DataChunk(
            chunk_text=f"{prefix} chunk {index}",
            chunk_metadata={"file_id": file_id},
            chunk_order=index,
            chunk_project_id=project_id,
        )
        for index in range(1, count + 1)
    ]


def test_process_request_replaces_chunks_by_default():
    request = ProcessRequest(file_id="document.pdf")

    assert request.do_reset is True


def test_process_request_can_explicitly_append_chunks():
    request = ProcessRequest(file_id="document.pdf", do_reset=False)

    assert request.do_reset is False


@pytest.mark.asyncio
async def test_insert_multiple_files_and_replace_only_selected_file(mongo_model):
    project_id = ObjectId()
    file_a = "a.pdf"
    file_b = "b.pdf"
    file_c = "c.pdf"

    await mongo_model.insert_many_chunks(
        make_chunks(project_id, file_a, 2, "old-a")
        + make_chunks(project_id, file_b, 2, "keep-b")
        + make_chunks(project_id, file_c, 2, "keep-c")
    )

    replaced_count = await mongo_model.replace_chunks_for_file(
        project_id=project_id,
        file_id=file_a,
        chunks=make_chunks(project_id, file_a, 3, "new-a"),
        batch_size=2,
    )
    assert replaced_count == 3

    # Reprocessing the same file must replace its previous generation again.
    replaced_count = await mongo_model.replace_chunks_for_file(
        project_id=project_id,
        file_id=file_a,
        chunks=make_chunks(project_id, file_a, 3, "latest-a"),
        batch_size=2,
    )
    assert replaced_count == 3

    docs = await mongo_model.collection.find(
        {"chunk_project_id": project_id}
    ).to_list(length=None)

    by_file = {}
    for doc in docs:
        by_file.setdefault(doc["chunk_metadata"]["file_id"], []).append(doc)

    assert set(by_file) == {file_a, file_b, file_c}
    assert len(by_file[file_a]) == 3
    assert len(by_file[file_b]) == 2
    assert len(by_file[file_c]) == 2
    assert all(doc["chunk_text"].startswith("latest-a") for doc in by_file[file_a])
    assert all(doc["chunk_text"].startswith("keep-b") for doc in by_file[file_b])
    assert all(doc["chunk_text"].startswith("keep-c") for doc in by_file[file_c])
    assert all("_processing_batch_id" not in doc["chunk_metadata"] for doc in docs)


@pytest.mark.asyncio
async def test_empty_replacement_is_rejected_and_existing_chunks_remain(mongo_model):
    project_id = ObjectId()
    file_id = "keep.pdf"
    await mongo_model.insert_many_chunks(make_chunks(project_id, file_id, 2, "old"))

    with pytest.raises(ValueError, match="empty chunk list"):
        await mongo_model.replace_chunks_for_file(
            project_id=project_id,
            file_id=file_id,
            chunks=[],
        )

    count = await mongo_model.collection.count_documents(
        {
            "chunk_project_id": project_id,
            "chunk_metadata.file_id": file_id,
        }
    )
    assert count == 2


@pytest.mark.asyncio
async def test_replacement_rejects_duplicate_chunk_order(mongo_model):
    project_id = ObjectId()
    chunks = make_chunks(project_id, "duplicate.pdf", 2, "duplicate")
    chunks[1].chunk_order = 1

    with pytest.raises(ValueError, match="must be unique"):
        await mongo_model.replace_chunks_for_file(
            project_id=project_id,
            file_id="duplicate.pdf",
            chunks=chunks,
        )

    assert await mongo_model.collection.count_documents({}) == 0


@pytest.mark.asyncio
async def test_replacement_rejects_non_contiguous_chunk_order(mongo_model):
    project_id = ObjectId()
    chunks = make_chunks(project_id, "gap.pdf", 2, "gap")
    chunks[1].chunk_order = 3

    with pytest.raises(ValueError, match="contiguous"):
        await mongo_model.replace_chunks_for_file(
            project_id=project_id,
            file_id="gap.pdf",
            chunks=chunks,
        )

    assert await mongo_model.collection.count_documents({}) == 0


@pytest.mark.asyncio
async def test_file_scoped_delete_does_not_delete_other_files(mongo_model):
    project_id = ObjectId()
    await mongo_model.insert_many_chunks(
        make_chunks(project_id, "target.pdf", 2, "target")
        + make_chunks(project_id, "keep.pdf", 3, "keep")
    )

    deleted = await mongo_model.delete_chunks_by_file_id(project_id, "target.pdf")

    assert deleted == 2
    remaining = await mongo_model.collection.count_documents(
        {"chunk_project_id": project_id}
    )
    assert remaining == 3


@pytest.mark.asyncio
async def test_legacy_unique_project_index_is_removed(mongo_model):
    project_id = ObjectId()
    await mongo_model.collection.create_index(
        [("chunk_project_id", 1)],
        name="chunk_project_id_index_1",
        unique=True,
    )

    await mongo_model.init_collection()

    await mongo_model.insert_many_chunks(
        make_chunks(project_id, "first.pdf", 1, "first")
        + make_chunks(project_id, "second.pdf", 1, "second")
    )

    assert await mongo_model.collection.count_documents(
        {"chunk_project_id": project_id}
    ) == 2



@pytest.mark.asyncio
async def test_get_chunks_by_file_id_is_project_and_file_scoped(mongo_model):
    project_a = ObjectId()
    project_b = ObjectId()
    await mongo_model.insert_many_chunks(
        make_chunks(project_a, "target.pdf", 2, "target-a")
        + make_chunks(project_a, "other.pdf", 1, "other")
        + make_chunks(project_b, "target.pdf", 1, "target-b")
    )

    chunks = await mongo_model.get_chunks_by_file_id(project_a, "target.pdf")

    assert len(chunks) == 2
    assert [chunk.chunk_order for chunk in chunks] == [1, 2]
    assert all(chunk.chunk_project_id == project_a for chunk in chunks)
    assert all(chunk.chunk_metadata["file_id"] == "target.pdf" for chunk in chunks)



@pytest.mark.asyncio
async def test_get_chunks_by_ids_is_project_scoped(mongo_model):
    project_a = ObjectId()
    project_b = ObjectId()
    chunk_a = await mongo_model.create_chunk(
        DataChunk(
            chunk_text="project A chunk",
            chunk_metadata={"file_id": "one.pdf"},
            chunk_order=1,
            chunk_project_id=project_a,
        )
    )
    await mongo_model.create_chunk(
        DataChunk(
            chunk_text="project B chunk",
            chunk_metadata={"file_id": "one.pdf"},
            chunk_order=1,
            chunk_project_id=project_b,
        )
    )

    chunks = await mongo_model.get_chunks_by_ids(project_a, [chunk_a.id])

    assert list(chunks) == [str(chunk_a.id)]
    assert chunks[str(chunk_a.id)].chunk_text == "project A chunk"
