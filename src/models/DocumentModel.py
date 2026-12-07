from datetime import datetime, timezone

from bson import ObjectId

from .BaseDataModel import BaseDateModel
from .db_schemes import Document
from .enums.DataBaseEnum import DataBaseEnum


class DocumentModel(BaseDateModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_DOCUMENT_NAME.value]

    async def init_collection(self):
        for index in Document.get_indexes():
            await self.collection.create_index(
                index["key"],
                name=index["name"],
                unique=index["unique"],
            )

    async def create_document(self, document: Document):
        payload = document.model_dump(by_alias=True, exclude_none=True)
        result = await self.collection.insert_one(payload)
        document.id = result.inserted_id
        return document

    async def get_by_file_id(self, project_id: ObjectId, file_id: str):
        record = await self.collection.find_one(
            {"project_id": project_id, "file_id": file_id}
        )
        return Document.model_validate(record) if record else None

    async def claim_status(
        self,
        project_id: ObjectId,
        file_id: str,
        new_status: str,
        *,
        blocked_statuses: list[str],
    ) -> bool:
        """Atomically claim a lifecycle transition unless a conflicting state is active."""
        result = await self.collection.update_one(
            {
                "project_id": project_id,
                "file_id": file_id,
                "status": {"$nin": blocked_statuses},
            },
            {
                "$set": {
                    "status": new_status,
                    "updated_at": datetime.now(timezone.utc),
                    "last_error": None,
                }
            },
        )
        return result.modified_count == 1

    async def update_status(
        self,
        project_id: ObjectId,
        file_id: str,
        status: str,
        *,
        chunk_count: int | None = None,
        last_error: str | None = None,
    ) -> bool:
        updates = {
            "status": status,
            "updated_at": datetime.now(timezone.utc),
            "last_error": last_error,
        }
        if chunk_count is not None:
            updates["chunk_count"] = chunk_count

        result = await self.collection.update_one(
            {"project_id": project_id, "file_id": file_id},
            {"$set": updates},
        )
        return result.matched_count == 1

    async def mark_processed_with_vectors(
        self,
        project_id: ObjectId,
        file_id: str,
        *,
        chunk_count: int,
        generation_id: str,
        embedding_model: str,
        vector_count: int,
    ) -> bool:
        if chunk_count < 0 or vector_count < 0:
            raise ValueError("chunk_count and vector_count must be non-negative")
        if not generation_id or not embedding_model:
            raise ValueError("generation_id and embedding_model are required")

        result = await self.collection.update_one(
            {"project_id": project_id, "file_id": file_id},
            {
                "$set": {
                    "status": "processed",
                    "chunk_count": chunk_count,
                    "active_generation_id": generation_id,
                    "embedding_model": embedding_model,
                    "vector_count": vector_count,
                    "last_error": None,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )
        return result.matched_count == 1

    async def get_active_generation_ids(self, project_id: ObjectId) -> list[str]:
        cursor = self.collection.find(
            {
                "project_id": project_id,
                "status": "processed",
                "active_generation_id": {"$type": "string"},
            },
            {"active_generation_id": 1, "_id": 0},
        )
        return [
            record["active_generation_id"]
            async for record in cursor
            if record.get("active_generation_id")
        ]

    async def get_by_file_ids(self, project_id: ObjectId, file_ids: list[str]):
        if not file_ids:
            return []
        cursor = self.collection.find(
            {
                "project_id": project_id,
                "file_id": {"$in": list(set(file_ids))},
                "status": "processed",
            }
        )
        return [
            Document.model_validate(record)
            async for record in cursor
        ]

    async def list_by_project(
        self,
        project_id: ObjectId,
        *,
        page: int = 1,
        page_size: int = 20,
    ):
        if page < 1 or page_size < 1 or page_size > 100:
            raise ValueError("page must be positive and page_size must be between 1 and 100")

        total = await self.collection.count_documents({"project_id": project_id})
        cursor = (
            self.collection.find({"project_id": project_id})
            .sort("created_at", -1)
            .skip((page - 1) * page_size)
            .limit(page_size)
        )
        documents = [
            Document.model_validate(record)
            async for record in cursor
        ]
        return documents, total

    async def delete_by_file_id(self, project_id: ObjectId, file_id: str):
        result = await self.collection.delete_one(
            {"project_id": project_id, "file_id": file_id}
        )
        return result.deleted_count == 1
