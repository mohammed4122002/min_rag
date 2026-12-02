from contextlib import asynccontextmanager

from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient

from helpers.config import get_settings
from models.ChunkModel import ChunkModel
from models.ProjectModel import ProjectModel
from routes import base, data


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    mongo_conn = AsyncIOMotorClient(settings.MONGODB_URL)
    try:
        await mongo_conn.admin.command("ping")
        app.state.mongo_conn = mongo_conn
        app.state.db_client = mongo_conn[settings.MONGODB_DATABASE]

        # Create required indexes on every startup (create_index is idempotent).
        await ProjectModel(app.state.db_client).init_collection()
        await ChunkModel(app.state.db_client).init_collection()
        yield
    finally:
        mongo_conn.close()


app = FastAPI(
    title=get_settings().APP_NAME,
    version=get_settings().APP_VERSION,
    lifespan=lifespan,
)

app.include_router(base.base_router)
app.include_router(data.data_router)
