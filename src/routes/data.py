import hashlib
import logging
import os
import re
from pathlib import Path as FilePath
from uuid import uuid4

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, Path, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse
from bson import ObjectId
from starlette.concurrency import run_in_threadpool

from controllers.DataController import DataController
from controllers.ProcessController import ProcessController
from controllers.ProjectController import ProjectController
from services.document_extractor import DocumentExtractionError
from services.document_indexer import DocumentIndexer
from services.embedding_provider import EmbeddingError, EmbeddingInputTooLong
from services.llm_provider import LLMGenerationError
from services.vector_store import VectorStoreError
from services.project_security import require_project_access
from helpers.config import Settings, get_settings
from models import ResponseSignal
from models.ChunkModel import ChunkModel
from models.DocumentModel import DocumentModel
from models.ProjectModel import ProjectModel
from models.db_schemes import DataChunk, Document, DocumentStatus
from .schemes.data import ProcessRequest, SearchRequest

logger = logging.getLogger("uvicorn.error")

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
    dependencies=[Depends(require_project_access)],
)


@data_router.post("/upload/{project_id}")
async def upload_data(
    request: Request,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
    file: UploadFile = File(...),
    app_settings: Settings = Depends(get_settings),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="A file is required")

    data_controller = DataController()
    is_valid, result_signal = data_controller.validate_uploaded_file(file=file)
    if not is_valid:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": result_signal},
        )

    project = await ProjectModel(request.app.state.db_client).get_project_or_create_one(project_id)
    file_path, file_id = data_controller.generate_unique_filepath(
        orig_file_name=file.filename,
        project_id=project_id,
    )

    total_bytes = 0
    digest = hashlib.sha256()
    try:
        async with aiofiles.open(file_path, "wb") as output_file:
            while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > app_settings.FILE_MAX_SIZE * 1024 * 1024:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="File size limit exceeded",
                    )
                digest.update(chunk)
                await output_file.write(chunk)
    except HTTPException:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise
    except Exception:
        logger.exception("Error while uploading file")
        if os.path.exists(file_path):
            os.remove(file_path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value},
        )
    finally:
        await file.close()

    document_model = DocumentModel(request.app.state.db_client)
    try:
        await document_model.create_document(
            Document(
                file_id=file_id,
                project_id=project.id,
                project_key=project_id,
                original_filename=file.filename,
                stored_filename=file_id,
                content_type=file.content_type,
                file_extension=os.path.splitext(file_id)[1].lower(),
                size_bytes=total_bytes,
                sha256=digest.hexdigest(),
            )
        )
    except Exception:
        logger.exception("Could not persist uploaded document metadata")
        if os.path.exists(file_path):
            os.remove(file_path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value},
        )

    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
            "file_id": file_id,
            "project_id": str(project.id),
            "document_id": str((await document_model.get_by_file_id(project.id, file_id)).id),
            "size_bytes": total_bytes,
            "status": DocumentStatus.UPLOADED.value,
        }
    )


@data_router.get("/list/{project_id}")
async def list_project_documents(
    request: Request,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    project = await ProjectModel(request.app.state.db_client).get_project_or_create_one(project_id)
    documents, total = await DocumentModel(request.app.state.db_client).list_by_project(
        project.id,
        page=page,
        page_size=page_size,
    )
    return {
        "project_id": project_id,
        "page": page,
        "page_size": page_size,
        "total": total,
        "documents": [
            {
                "document_id": str(document.id),
                "file_id": document.file_id,
                "filename": document.original_filename,
                "content_type": document.content_type,
                "size_bytes": document.size_bytes,
                "sha256": document.sha256,
                "status": document.status.value,
                "chunk_count": document.chunk_count,
                "created_at": document.created_at.isoformat(),
                "updated_at": document.updated_at.isoformat(),
                "last_error": document.last_error,
                "active_generation_id": document.active_generation_id,
                "embedding_model": document.embedding_model,
                "vector_count": document.vector_count,
            }
            for document in documents
        ],
    }


@data_router.post("/process/{project_id}")
async def process_endpoint(
    request: Request,
    process_request: ProcessRequest,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
):
    if (
        not process_request.file_id
        or os.path.basename(process_request.file_id) != process_request.file_id
        or ".." in process_request.file_id
    ):
        raise HTTPException(status_code=400, detail="Invalid file_id")

    if process_request.chunk_size < 1:
        raise HTTPException(status_code=400, detail="chunk_size must be positive")
    if process_request.overlap_size < 0 or process_request.overlap_size >= process_request.chunk_size:
        raise HTTPException(
            status_code=400,
            detail="overlap_size must be non-negative and smaller than chunk_size",
        )

    project_model = ProjectModel(request.app.state.db_client)
    project = await project_model.get_project_or_create_one(project_id)
    document_model = DocumentModel(request.app.state.db_client)
    document = await document_model.get_by_file_id(project.id, process_request.file_id)

    # Files uploaded before the registry was introduced remain processable.
    # New uploads always have a registry record and receive lifecycle updates.
    if document:
        claimed = await document_model.claim_status(
            project.id,
            process_request.file_id,
            DocumentStatus.PROCESSING.value,
            blocked_statuses=[DocumentStatus.PROCESSING.value, DocumentStatus.DELETING.value],
        )
        if not claimed:
            raise HTTPException(status_code=409, detail="Document is already being processed or deleted")

    previous_generation_id = document.active_generation_id if document else None
    process_controller = ProcessController(project_id=project_id)
    try:
        file_content = process_controller.get_file_content(process_request.file_id)
    except (FileNotFoundError, ValueError) as exc:
        if document:
            await document_model.update_status(
                project.id, process_request.file_id, DocumentStatus.FAILED.value, last_error=str(exc)
            )
        raise HTTPException(status_code=404, detail="File not found or unsupported") from exc
    except DocumentExtractionError as exc:
        if document:
            await document_model.update_status(
                project.id, process_request.file_id, DocumentStatus.FAILED.value, last_error=str(exc)
            )
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        file_chunks = process_controller.process_file_content(
            file_content=file_content,
            file_id=process_request.file_id,
            chunk_size=process_request.chunk_size,
            overlap_size=process_request.overlap_size,
        )
    except Exception as exc:
        if document:
            await document_model.update_status(
                project.id, process_request.file_id, DocumentStatus.FAILED.value, last_error=str(exc)
            )
        raise
    if not file_chunks:
        if document:
            await document_model.update_status(
                project.id,
                process_request.file_id,
                DocumentStatus.FAILED.value,
                last_error="Document produced no chunks",
            )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.PROCESSING_FAILED.value},
        )

    chunk_records = [
        DataChunk(
            chunk_text=chunk.page_content,
            chunk_metadata={**chunk.metadata, "file_id": process_request.file_id},
            chunk_order=index + 1,
            chunk_project_id=project.id,
        )
        for index, chunk in enumerate(file_chunks)
    ]

    chunk_model = ChunkModel(request.app.state.db_client)
    try:
        if process_request.do_reset:
            inserted_count = await chunk_model.replace_chunks_for_file(
                project_id=project.id,
                file_id=process_request.file_id,
                chunks=chunk_records,
            )
        else:
            inserted_count = await chunk_model.insert_many_chunks(chunks=chunk_records)
    except Exception as exc:
        if document:
            await document_model.update_status(
                project.id, process_request.file_id, DocumentStatus.FAILED.value, last_error=str(exc)
            )
        raise

    indexed_vectors = None
    active_generation_id = None
    if document:
        generation_id = uuid4().hex
        chunks_to_index = []
        try:
            chunks_to_index = await chunk_model.get_chunks_by_file_id(
                project.id,
                process_request.file_id,
            )
            indexer = DocumentIndexer(
                embedding_provider=request.app.state.embedding_provider,
                vector_store=request.app.state.vector_store,
                model_name=request.app.state.embedding_model,
                batch_size=request.app.state.embedding_batch_size,
            )
            indexed_vectors = await indexer.index_chunks(
                project_id=str(project.id),
                file_id=process_request.file_id,
                generation_id=generation_id,
                chunks=chunks_to_index,
            )
            updated = await document_model.mark_processed_with_vectors(
                project.id,
                process_request.file_id,
                chunk_count=len(chunks_to_index),
                generation_id=generation_id,
                embedding_model=request.app.state.embedding_model,
                vector_count=indexed_vectors,
            )
            if not updated:
                raise RuntimeError("Document registry record disappeared after vector indexing")
            active_generation_id = generation_id
        except Exception as exc:
            try:
                await request.app.state.vector_store.delete_generation(
                    project_id=str(project.id),
                    file_id=process_request.file_id,
                    generation_id=generation_id,
                )
            except Exception:
                logger.exception("Could not clean up failed vector generation %s", generation_id)
            await document_model.update_status(
                project.id,
                process_request.file_id,
                DocumentStatus.FAILED.value,
                chunk_count=len(chunks_to_index),
                last_error=str(exc),
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "Document chunks were stored, but vector indexing failed. "
                    "Retry processing after resolving the indexing error."
                ),
            ) from exc

        if previous_generation_id and previous_generation_id != generation_id:
            try:
                await request.app.state.vector_store.delete_generation(
                    project_id=str(project.id),
                    file_id=process_request.file_id,
                    generation_id=previous_generation_id,
                )
            except Exception:
                logger.exception(
                    "Could not clean up previous vector generation %s",
                    previous_generation_id,
                )

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": inserted_count,
            "replaced_file_chunks": process_request.do_reset,
            "indexed_vectors": indexed_vectors,
            "active_generation_id": active_generation_id,
            "status": DocumentStatus.PROCESSED.value if document else None,
        }
    )





@data_router.post("/search/{project_id}")
async def search_project_documents(
    request: Request,
    search_request: SearchRequest,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
):
    project = await ProjectModel(request.app.state.db_client).get_project_or_create_one(project_id)
    document_model = DocumentModel(request.app.state.db_client)
    active_generation_ids = await document_model.get_active_generation_ids(project.id)
    if not active_generation_ids:
        return {
            "project_id": project_id,
            "query": search_request.query,
            "top_k": search_request.top_k,
            "results": [],
        }

    try:
        query_vector = await run_in_threadpool(
            request.app.state.embedding_provider.embed_query,
            search_request.query,
        )
    except EmbeddingInputTooLong as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except EmbeddingError as exc:
        logger.exception("Query embedding failed")
        raise HTTPException(status_code=503, detail="Query embedding is unavailable") from exc

    try:
        points = await request.app.state.vector_store.search(
            query_vector=query_vector,
            query_text=search_request.query,
            project_id=str(project.id),
            generation_ids=active_generation_ids,
            limit=search_request.top_k,
        )
    except VectorStoreError as exc:
        logger.exception("Vector search failed")
        raise HTTPException(status_code=503, detail="Vector search is unavailable") from exc

    valid_points = []
    file_ids = set()
    chunk_ids = []
    for point in points:
        payload = point.payload or {}
        if payload.get("project_id") != str(project.id):
            continue
        mongo_chunk_id = payload.get("mongo_chunk_id")
        file_id = payload.get("file_id")
        if not ObjectId.is_valid(mongo_chunk_id) or not file_id:
            continue
        valid_points.append(point)
        file_ids.add(file_id)
        chunk_ids.append(ObjectId(mongo_chunk_id))

    chunks_by_id = await ChunkModel(request.app.state.db_client).get_chunks_by_ids(
        project.id,
        chunk_ids,
    )
    documents = await document_model.get_by_file_ids(project.id, list(file_ids))
    documents_by_file_id = {document.file_id: document for document in documents}

    results = []
    for point in valid_points:
        payload = point.payload or {}
        file_id = payload["file_id"]
        document = documents_by_file_id.get(file_id)
        if (
            document is None
            or document.status != DocumentStatus.PROCESSED
            or document.active_generation_id != payload.get("generation_id")
        ):
            continue

        chunk = chunks_by_id.get(payload["mongo_chunk_id"])
        if chunk is None or chunk.chunk_metadata.get("file_id") != file_id:
            continue

        results.append(
            {
                "rank": len(results) + 1,
                "score": float(point.score),
                "file_id": file_id,
                "filename": document.original_filename,
                "chunk_id": str(chunk.id),
                "chunk_order": chunk.chunk_order,
                "page_number": chunk.chunk_metadata.get("page_number"),
                "text": chunk.chunk_text,
            }
        )
        if len(results) >= search_request.top_k:
            break

    return {
        "project_id": project_id,
        "query": search_request.query,
        "top_k": search_request.top_k,
        "results": results,
    }




@data_router.post("/answer/{project_id}")
async def answer_project_documents(
    request: Request,
    answer_request: SearchRequest,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
):
    retrieval = await search_project_documents(request, answer_request, project_id)
    retrieved_chunks = retrieval["results"]
    if not retrieved_chunks:
        return {
            "answer": None,
            "message": "No relevant indexed passages were found for this question.",
            "citations": [],
            "retrieved_count": 0,
        }

    llm_provider = getattr(request.app.state, "llm_provider", None)
    if llm_provider is None:
        raise HTTPException(
            status_code=503,
            detail="Answer generation is not configured. Set OPENAI_API_KEY to enable it.",
        )

    sources = [
        {
            "id": f"S{index}",
            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "text": chunk["text"],
        }
        for index, chunk in enumerate(retrieved_chunks, start=1)
    ]
    try:
        answer = await llm_provider.generate_answer(
            question=answer_request.query,
            sources=sources,
        )
        allowed_citations = {f"[S{index}]" for index in range(1, len(sources) + 1)}
        cited_markers = set(re.findall(r"\[S\d+\]", answer))
        if cited_markers - allowed_citations:
            raise LLMGenerationError("The model returned a citation that was not retrieved")
    except LLMGenerationError as exc:
        logger.exception("Grounded answer generation failed")
        raise HTTPException(status_code=503, detail="Answer generation is unavailable") from exc

    citations = [
        {
            "id": source["id"],
            "file_id": chunk["file_id"],
            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "chunk_id": chunk["chunk_id"],
            "score": chunk["score"],
        }
        for source, chunk in zip(sources, retrieved_chunks)
    ]
    return {
        "answer": answer,
        "citations": citations,
        "retrieved_count": len(retrieved_chunks),
    }


@data_router.delete("/{project_id}/{file_id}")
async def delete_project_document(
    request: Request,
    project_id: str = Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$"),
    file_id: str = Path(..., min_length=1, max_length=255),
):
    if (
        os.path.basename(file_id) != file_id
        or ".." in file_id
        or "/" in file_id
        or chr(92) in file_id
    ):
        raise HTTPException(status_code=400, detail="Invalid file_id")

    project = await ProjectModel(request.app.state.db_client).get_project_or_create_one(project_id)
    document_model = DocumentModel(request.app.state.db_client)
    document = await document_model.get_by_file_id(project.id, file_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    claimed = await document_model.claim_status(
        project.id,
        file_id,
        DocumentStatus.DELETING.value,
        blocked_statuses=[DocumentStatus.PROCESSING.value, DocumentStatus.DELETING.value],
    )
    if not claimed:
        raise HTTPException(status_code=409, detail="Document is already being processed or deleted")

    project_path = FilePath(ProjectController().get_project_path(project_id)).resolve()
    stored_name = document.stored_filename
    if (
        not stored_name
        or os.path.basename(stored_name) != stored_name
        or ".." in stored_name
    ):
        await document_model.update_status(
            project.id, file_id, DocumentStatus.FAILED.value,
            last_error="Unsafe stored filename; deletion was stopped",
        )
        raise HTTPException(status_code=400, detail="Unsafe stored filename")

    file_path = (project_path / stored_name).resolve()
    if file_path.parent != project_path:
        await document_model.update_status(
            project.id, file_id, DocumentStatus.FAILED.value,
            last_error="Resolved file path escaped the project directory",
        )
        raise HTTPException(status_code=400, detail="Invalid stored file path")

    try:
        await request.app.state.vector_store.delete_file(
            project_id=str(project.id),
            file_id=file_id,
        )
        deleted_chunks = await ChunkModel(request.app.state.db_client).delete_chunks_by_file_id(
            project.id, file_id
        )
        # Missing files are acceptable on retry; chunk deletion is also idempotent.
        if file_path.exists():
            if not file_path.is_file():
                raise OSError("Stored path is not a regular file")
            file_path.unlink()

        deleted = await document_model.delete_by_file_id(project.id, file_id)
        if not deleted:
            raise RuntimeError("Document registry record disappeared during deletion")
    except Exception as exc:
        logger.exception("Document deletion failed for project=%s file_id=%s", project_id, file_id)
        await document_model.update_status(
            project.id,
            file_id,
            DocumentStatus.FAILED.value,
            last_error=f"Deletion incomplete: {exc}"[:2000],
        )
        raise HTTPException(
            status_code=500,
            detail="Document deletion was incomplete. The record was retained for retry.",
        ) from exc

    return {
        "project_id": project_id,
        "file_id": file_id,
        "deleted_chunks": deleted_chunks,
        "deleted_file": True,
        "deleted_document_record": True,
    }
