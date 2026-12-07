"""Coordinate document embeddings and generation-scoped Qdrant upserts."""

import asyncio
import logging
from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from models.db_schemes import DataChunk
from services.embedding_provider import EmbeddingProvider


logger = logging.getLogger(__name__)


class DocumentIndexingError(RuntimeError):
    """Raised when a complete document generation cannot be indexed."""


class DocumentIndexer:
    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        vector_store,
        model_name: str,
        batch_size: int = 64,
    ):
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.model_name = model_name
        self.batch_size = batch_size

    async def index_chunks(
        self,
        *,
        project_id: str,
        file_id: str,
        generation_id: str,
        chunks: Sequence[DataChunk],
    ) -> int:
        if not project_id or not file_id or not generation_id:
            raise ValueError("project_id, file_id, and generation_id are required")
        if not chunks:
            raise ValueError("Cannot index an empty chunk list")
        if any(chunk.id is None for chunk in chunks):
            raise ValueError("Every chunk must be persisted before indexing")
        if any(
            chunk.chunk_metadata.get("file_id") != file_id
            or str(chunk.chunk_project_id) != project_id
            for chunk in chunks
        ):
            raise ValueError("All chunks must belong to the supplied file and project")

        try:
            texts = [chunk.chunk_text for chunk in chunks]
            vectors = await asyncio.to_thread(
                self.embedding_provider.embed_documents,
                texts,
            )
            if len(vectors) != len(chunks):
                raise DocumentIndexingError(
                    f"Embedding count mismatch: expected {len(chunks)}, received {len(vectors)}"
                )

            points = []
            for chunk, vector in zip(chunks, vectors):
                metadata = chunk.chunk_metadata
                point_payload = {
                    "project_id": project_id,
                    "file_id": file_id,
                    "mongo_chunk_id": str(chunk.id),
                    "generation_id": generation_id,
                    "chunk_order": chunk.chunk_order,
                    "embedding_model": self.model_name,
                    "chunk_text": chunk.chunk_text,
                }
                for key in ("source_name", "page_number", "char_start", "char_end"):
                    if metadata.get(key) is not None:
                        point_payload[key] = metadata[key]

                points.append(
                    {
                        "id": str(uuid5(NAMESPACE_URL, f"mini-rag:{chunk.id}:{generation_id}")),
                        "vector": vector,
                        "payload": point_payload,
                    }
                )

            for start in range(0, len(points), self.batch_size):
                await self.vector_store.upsert(points[start : start + self.batch_size])
            return len(points)
        except Exception as exc:
            try:
                await self.vector_store.delete_generation(
                    project_id=project_id,
                    file_id=file_id,
                    generation_id=generation_id,
                )
            except Exception:
                logger.exception(
                    "Could not clean up incomplete vector generation %s",
                    generation_id,
                )
            if isinstance(exc, DocumentIndexingError):
                raise
            raise DocumentIndexingError("Document vector indexing failed") from exc
