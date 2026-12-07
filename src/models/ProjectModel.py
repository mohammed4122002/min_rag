from datetime import datetime, timezone

from .BaseDataModel import BaseDateModel
from .db_schemes import Project
from .enums.DataBaseEnum import DataBaseEnum


class ProjectModel(BaseDateModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_PROJECT_NAME.value]

    async def init_collection(self):
        for index in Project.get_indexes():
            await self.collection.create_index(
                index["key"],
                name=index["name"],
                unique=index["unique"],
            )

    async def create_project(self, project: Project):
        document = project.model_dump(by_alias=True, exclude_none=True)
        result = await self.collection.insert_one(document)
        project.id = result.inserted_id
        return project

    async def get_by_project_id(self, project_id: str):
        record = await self.collection.find_one({"project_id": project_id})
        return Project.model_validate(record) if record else None

    async def update_api_key(
        self,
        project_id: str,
        api_key_hash: str,
        api_key_prefix: str,
        *,
        expected_hash: str | None = None,
    ) -> bool:
        query = {"project_id": project_id}
        if expected_hash is None:
            query["api_key_hash"] = {"$in": [None]}
        else:
            query["api_key_hash"] = expected_hash

        result = await self.collection.update_one(
            query,
            {
                "$set": {
                    "api_key_hash": api_key_hash,
                    "api_key_prefix": api_key_prefix,
                    "api_key_updated_at": datetime.now(timezone.utc),
                }
            },
        )
        return result.matched_count == 1

    async def get_project_or_create_one(self, project_id: str):
        record = await self.collection.find_one({"project_id": project_id})
        if record is None:
            project = await self.create_project(Project(project_id=project_id))
            return project
        return Project.model_validate(record)

    async def get_all_projects(self, page: int = 1, page_size: int = 10):
        if page < 1 or page_size < 1:
            raise ValueError("page and page_size must be positive integers")

        total_documents = await self.collection.count_documents({})
        total_pages = (total_documents + page_size - 1) // page_size

        cursor = (
            self.collection.find()
            .skip((page - 1) * page_size)
            .limit(page_size)
        )
        projects = [
            Project.model_validate(document)
            async for document in cursor
        ]
        return projects, total_pages
