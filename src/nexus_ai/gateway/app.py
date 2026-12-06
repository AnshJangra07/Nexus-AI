"""The gateway as an independently deployable FastAPI service."""

import secrets

from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nexus_ai.core.errors import NexusError
from nexus_ai.gateway.service import LLMGateway
from nexus_ai.gateway.types import LLMRequest, LLMResponse


def create_gateway_app(gateway: LLMGateway, api_key: str) -> FastAPI:
    app = FastAPI(title="NEXUS LLM Gateway", docs_url=None, redoc_url=None)

    @app.post("/v1/complete", response_model=LLMResponse)
    def complete(request: LLMRequest, x_api_key: str = Header(default="")):
        if not api_key or not secrets.compare_digest(x_api_key, api_key):
            raise HTTPException(401, "Invalid gateway key")
        try:
            return gateway.complete(request)
        except NexusError as exc:
            raise HTTPException(exc.status_code, exc.message) from exc

    @app.get("/health")
    def health():
        return {"status": "ok", "providers": gateway.status()}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
