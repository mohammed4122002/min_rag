from enum import Enum


class DataBaseEnum(Enum):
    COLLECTION_PROJECT_NAME = "projects"
    COLLECTION_CHUNK_NAME = "chunks"
    COLLECTION_DOCUMENT_NAME = "documents"
    COLLECTION_RATE_LIMIT_NAME = "api_rate_limits"
