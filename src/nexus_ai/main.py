"""FastAPI application factory."""

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from nexus_ai.api.routes import admin, auth, documents, health, query, users
from nexus_ai.container import Container, build_container
from nexus_ai.core.config import Settings, get_settings
from nexus_ai.core.errors import NexusError, RateLimited
from nexus_ai.core.logging import request_id_var, setup_logging
from nexus_ai.observability.metrics import HTTP_LATENCY, HTTP_REQUESTS

logger = logging.getLogger(__name__)
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())
    setup_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container or build_container(settings)
        if settings.INLINE_WORKER:
            app.state.container.worker.start_thread()
        yield
        app.state.container.close()

    app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION, lifespan=lifespan,
                  description="Enterprise agentic knowledge intelligence platform",
                  docs_url="/docs" if settings.APP_ENV != "production" else None, redoc_url=None)
    if container:  # tests construct the app without entering the lifespan
        app.state.container = container
    app.add_middleware(CORSMiddleware, allow_origins=[o for o in settings.CORS_ORIGINS.split(",") if o],
                       allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def observe(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _SAFE_ID.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            HTTP_LATENCY.labels(request.method, path).observe(time.perf_counter() - started)
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(NexusError)
    async def domain_error(request: Request, exc: NexusError):
        headers = {"Retry-After": str(exc.retry_after)} if isinstance(exc, RateLimited) else None
        return JSONResponse(
            {"error": {"code": exc.code, "message": exc.message,
                       "request_id": request_id_var.get()}},
            status_code=exc.status_code, headers=headers)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        logger.exception("unhandled error")
        return JSONResponse({"error": {"code": "internal", "message": "Internal server error",
                                       "request_id": request_id_var.get()}}, status_code=500)

    prefix = settings.API_V1_PREFIX
    for module in (auth, users, documents, query, admin):
        app.include_router(module.router, prefix=prefix)
    app.include_router(health.router)

    dist = Path(settings.WEB_DIST)
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    else:
        @app.get("/", include_in_schema=False)
        def root():
            return {"name": settings.APP_NAME, "docs": "/docs", "health": "/health/ready"}

    return app


def app_factory() -> FastAPI:
    return create_app()
