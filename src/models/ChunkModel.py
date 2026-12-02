from bson import ObjectId
from pymongo import InsertOne

from .BaseDataModel import BaseDateModel
from .db_schemes import DataChunk
from .enums.DataBaseEnum import DataBaseEnum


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

    async def delete_chunks_by_project_id(self, project_id: ObjectId):
        result = await self.collection.delete_many({"chunk_project_id": project_id})
        return result.deleted_count
