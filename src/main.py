import logging
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient

from helpers.config import get_settings
from models.ChunkModel import ChunkModel
from models.DocumentModel import DocumentModel
from models.ProjectModel import ProjectModel
from services.embedding_provider import FastEmbedProvider
from services.llm_provider import OpenAIResponsesProvider
from services.rate_limiter import MongoRateLimiter
from services.vector_store import QdrantVectorStore
from routes import base, data, health, projects


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    mongo_conn = AsyncIOMotorClient(settings.MONGODB_URL)
    try:
        await mongo_conn.admin.command("ping")
        app.state.settings = settings
        app.state.mongo_conn = mongo_conn
        app.state.db_client = mongo_conn[settings.MONGODB_DATABASE]

        # Index creation is idempotent and does not rewrite existing records.
        await ProjectModel(app.state.db_client).init_collection()
        await ChunkModel(app.state.db_client).init_collection()
        await DocumentModel(app.state.db_client).init_collection()
        app.state.rate_limiter = MongoRateLimiter(app.state.db_client)
        await app.state.rate_limiter.init_collection()

        vector_store = QdrantVectorStore(
            url=settings.QDRANT_URL,
            collection_name=settings.QDRANT_COLLECTION_NAME,
            vector_size=settings.EMBEDDING_DIMENSIONS,
            api_key=settings.QDRANT_API_KEY,
        )
        app.state.vector_store = vector_store
        await vector_store.ensure_collection()
        app.state.embedding_provider = FastEmbedProvider(
            model_name=settings.EMBEDDING_MODEL,
            expected_dimensions=settings.EMBEDDING_DIMENSIONS,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            max_input_tokens=settings.EMBEDDING_MAX_TOKENS,
        )
        app.state.embedding_model = settings.EMBEDDING_MODEL
        app.state.embedding_batch_size = settings.EMBEDDING_BATCH_SIZE
        app.state.llm_provider = None
        if settings.OPENAI_API_KEY:
            app.state.llm_provider = OpenAIResponsesProvider(
                api_key=settings.OPENAI_API_KEY,
                model=settings.OPENAI_MODEL,
                max_output_tokens=settings.OPENAI_MAX_OUTPUT_TOKENS,
            )
        yield
    finally:
        try:
            if getattr(app.state, "llm_provider", None) is not None:
                await app.state.llm_provider.close()
        finally:
            try:
                if hasattr(app.state, "vector_store"):
                    await app.state.vector_store.close()
            finally:
                mongo_conn.close()


app = FastAPI(
    title=get_settings().APP_NAME,
    version=get_settings().APP_VERSION,
    lifespan=lifespan,
)

app.include_router(base.base_router)
app.include_router(data.data_router)
app.include_router(projects.project_router)
app.include_router(health.health_router)


logger = logging.getLogger("uvicorn.access")


@app.middleware("http")
async def request_observability(request, call_next):
    request_id = uuid4().hex
    request.state.request_id = request_id
    started_at = perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "request_failed request_id=%s method=%s path=%s",
            request_id,
            request.method,
            request.url.path,
        )
        raise

    duration_ms = (perf_counter() - started_at) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_completed request_id=%s method=%s path=%s status_code=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response
