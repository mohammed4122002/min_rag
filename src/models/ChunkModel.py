import logging
from uuid import uuid4

from bson import ObjectId
from pymongo import InsertOne

from .BaseDataModel import BaseDateModel
from .db_schemes import DataChunk
from .enums.DataBaseEnum import DataBaseEnum


logger = logging.getLogger(__name__)


class ChunkModel(BaseDateModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_CHUNK_NAME.value]

    async def init_collection(self):
        # Remove the legacy unique index that allowed only one chunk per project.
        existing_indexes = await self.collection.index_information()
        legacy_index_name = "chunk_project_id_index_1"
        if legacy_index_name in existing_indexes:
            await self.collection.drop_index(legacy_index_name)

        for index in DataChunk.get_indexes():
            await self.collection.create_index(
                index["key"],
                name=index["name"],
                unique=index["unique"],
            )

    async def create_chunk(self, chunk: DataChunk):
        document = chunk.model_dump(by_alias=True, exclude_none=True)
        result = await self.collection.insert_one(document)
        chunk.id = result.inserted_id
        return chunk

    async def get_chunk(self, chunk_id: str):
        if not ObjectId.is_valid(chunk_id):
            return None

        result = await self.collection.find_one({"_id": ObjectId(chunk_id)})
        return DataChunk.model_validate(result) if result else None

    async def insert_many_chunks(self, chunks: list[DataChunk], batch_size: int = 100):
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not chunks:
            return 0

        inserted_count = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            operations = [
                InsertOne(chunk.model_dump(by_alias=True, exclude_none=True))
                for chunk in batch
            ]
            result = await self.collection.bulk_write(operations, ordered=True)
            inserted_count += result.inserted_count

        return inserted_count

    async def get_chunks_by_ids(self, project_id: ObjectId, chunk_ids: list[ObjectId]):
        if not chunk_ids:
            return []
        cursor = self.collection.find(
            {
                "_id": {"$in": list(set(chunk_ids))},
                "chunk_project_id": project_id,
            }
        )
        chunks = [
            DataChunk.model_validate(record)
            async for record in cursor
        ]
        return {str(chunk.id): chunk for chunk in chunks}

    async def get_chunks_by_file_id(self, project_id: ObjectId, file_id: str):
        cursor = (
            self.collection.find(
                {
                    "chunk_project_id": project_id,
                    "chunk_metadata.file_id": file_id,
                }
            )
            .sort([("chunk_order", 1), ("_id", 1)])
        )
        return [
            DataChunk.model_validate(record)
            async for record in cursor
        ]

    async def delete_chunks_by_project_id(self, project_id: ObjectId):
        result = await self.collection.delete_many({"chunk_project_id": project_id})
        return result.deleted_count

    async def delete_chunks_by_file_id(self, project_id: ObjectId, file_id: str):
        """Delete only the chunks produced from one file inside one project."""
        result = await self.collection.delete_many(
            {
                "chunk_project_id": project_id,
                "chunk_metadata.file_id": file_id,
            }
        )
        return result.deleted_count

    async def replace_chunks_for_file(
        self,
        project_id: ObjectId,
        file_id: str,
        chunks: list[DataChunk],
        batch_size: int = 100,
    ):
        """
        Stage all replacement chunks before deleting the previous file chunks.

        If inserting a batch fails, staged chunks are removed and the previous
        chunks are left untouched. This is not a cross-document transaction:
        a process crash can leave both generations, and a failure during
        delete_many can leave the previous generation partially deleted.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not file_id:
            raise ValueError("file_id must not be empty")
        if not chunks:
            raise ValueError("Cannot replace a file with an empty chunk list")

        chunk_orders = [chunk.chunk_order for chunk in chunks]
        if len(set(chunk_orders)) != len(chunk_orders):
            raise ValueError("chunk_order values must be unique within a file")
        if sorted(chunk_orders) != list(range(1, len(chunks) + 1)):
            raise ValueError("chunk_order values must be contiguous starting at 1")

        batch_id = uuid4().hex
        for chunk in chunks:
            if chunk.chunk_project_id != project_id:
                raise ValueError("All chunks must belong to the supplied project")
            if chunk.chunk_metadata.get("file_id") != file_id:
                raise ValueError("All chunks must belong to the supplied file")
            chunk.chunk_metadata["_processing_batch_id"] = batch_id

        staged_filter = {
            "chunk_project_id": project_id,
            "chunk_metadata.file_id": file_id,
            "chunk_metadata._processing_batch_id": batch_id,
        }

        inserted_count = 0
        try:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                operations = [
                    InsertOne(chunk.model_dump(by_alias=True, exclude_none=True))
                    for chunk in batch
                ]
                result = await self.collection.bulk_write(operations, ordered=True)
                inserted_count += result.inserted_count
        except Exception:
            # A failed ordered bulk can still have inserted earlier operations.
            await self.collection.delete_many(staged_filter)
            raise

        try:
            # The new generation is fully stored; now remove only the old
            # generation for this file, never chunks from sibling files.
            await self.collection.delete_many(
                {
                    "chunk_project_id": project_id,
                    "chunk_metadata.file_id": file_id,
                    "chunk_metadata._processing_batch_id": {"$ne": batch_id},
                }
            )
        except Exception:
            # Best-effort cleanup of staged records. delete_many is not atomic,
            # so MongoDB may already have deleted some previous records.
            await self.collection.delete_many(staged_filter)
            raise

        # This marker is only needed during replacement, not during retrieval.
        try:
            await self.collection.update_many(
                staged_filter,
                {"$unset": {"chunk_metadata._processing_batch_id": ""}},
            )
        except Exception:
            # The new chunks are already stored and old chunks replaced.
            # A leftover marker is harmless; log it for later cleanup.
            logger.exception("Could not remove temporary chunk batch marker")

        return inserted_count
