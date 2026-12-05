from contextlib import asynccontextmanager

from fastapi import FastAPI

from nexus_ai.api.routes.health import router as health_router
from nexus_ai.core.config import get_settings
from nexus_ai.core.logging import setup_logging
from nexus_ai.api.routes.documents import router as documents_router

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Enterprise-Grade Agentic Knowledge "
        "Intelligence Platform"
    ),
    debug=settings.DEBUG,
    lifespan=lifespan,
)

app.include_router(
    health_router,
    prefix=settings.API_V1_PREFIX,
)


@app.get("/")
async def root():
    return {
        "message": "Welcome to NEXUS AI",
        "status": "running",
    }

app.include_router(
    documents_router,
    prefix=settings.API_V1_PREFIX,
)