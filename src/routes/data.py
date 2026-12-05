import logging
import os

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, Path, Request, UploadFile, status
from fastapi.responses import JSONResponse

from controllers.DataController import DataController
from controllers.ProcessController import ProcessController
from services.document_extractor import DocumentExtractionError
from helpers.config import Settings, get_settings
from models import ResponseSignal
from models.ChunkModel import ChunkModel
from models.ProjectModel import ProjectModel
from models.db_schemes import DataChunk
from .schemes.data import ProcessRequest

logger = logging.getLogger("uvicorn.error")

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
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
    try:
        async with aiofiles.open(file_path, "wb") as output_file:
            while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > app_settings.FILE_MAX_SIZE * 1024 * 1024:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="File size limit exceeded",
                    )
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

    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
            "file_id": file_id,
            "project_id": str(project.id),
            "size_bytes": total_bytes,
        }
    )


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

    process_controller = ProcessController(project_id=project_id)
    try:
        file_content = process_controller.get_file_content(process_request.file_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="File not found or unsupported")
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    file_chunks = process_controller.process_file_content(
        file_content=file_content,
        file_id=process_request.file_id,
        chunk_size=process_request.chunk_size,
        overlap_size=process_request.overlap_size,
    )
    if not file_chunks:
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
    if process_request.do_reset:
        inserted_count = await chunk_model.replace_chunks_for_file(
            project_id=project.id,
            file_id=process_request.file_id,
            chunks=chunk_records,
        )
    else:
        inserted_count = await chunk_model.insert_many_chunks(chunks=chunk_records)

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": inserted_count,
            "replaced_file_chunks": process_request.do_reset,
        }
    )
