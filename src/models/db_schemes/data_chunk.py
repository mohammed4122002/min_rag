from typing import Any, Optional

from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field


class DataChunk(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
    )

    id: Optional[ObjectId] = Field(default=None, alias="_id")
    chunk_text: str = Field(..., min_length=1)
    chunk_metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_order: int = Field(..., gt=0)
    chunk_project_id: ObjectId

    @classmethod
    def get_indexes(cls):
        return [
            {
                "key": [("chunk_project_id", 1), ("chunk_order", 1)],
                "name": "project_chunk_order_index",
                "unique": False,
            }
        ]
