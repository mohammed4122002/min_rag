from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"
    DELETING = "deleting"


class Document(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
    )

    id: Optional[ObjectId] = Field(default=None, alias="_id")
    file_id: str = Field(..., min_length=1, max_length=255)
    project_id: ObjectId
    project_key: str = Field(..., min_length=1, max_length=64)
    original_filename: str = Field(..., min_length=1, max_length=255)
    stored_filename: str = Field(..., min_length=1, max_length=255)
    content_type: str = Field(..., min_length=1, max_length=128)
    file_extension: str = Field(..., min_length=1, max_length=16)
    size_bytes: int = Field(..., ge=0)
    sha256: str = Field(..., min_length=64, max_length=64)
    status: DocumentStatus = DocumentStatus.UPLOADED
    chunk_count: int = Field(default=0, ge=0)
    active_generation_id: Optional[str] = None
    embedding_model: Optional[str] = None
    vector_count: int = Field(default=0, ge=0)
    last_error: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def get_indexes(cls):
        return [
            {
                "key": [("project_id", 1), ("file_id", 1)],
                "name": "project_file_unique_index",
                "unique": True,
            },
            {
                "key": [("project_id", 1), ("status", 1), ("created_at", -1)],
                "name": "project_document_status_created_index",
                "unique": False,
            },
        ]
