import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nexus_ai.api.deps import get_container
from nexus_ai.container import Container

router = APIRouter(tags=["Health"])


@router.get("/health/live")
def live():
    return {"status": "alive"}


@router.get("/health/ready")
def ready(response: Response, container: Container = Depends(get_container)):
    checks: dict[str, str] = {}
    for name, probe in {"database": container.db.ping, "vector_store": container.vectors.ping,
                        "cache": container.backend.ping}.items():
        try:
            checks[name] = "ok" if probe() else "down"
        except Exception:
            checks[name] = "down"
    checks["llm"] = ("ok" if container.gateway.available else "no providers (extractive mode)")
    checks["embedder"] = container.embedder.model_name
    # Cache and LLM are optional by design; storage engines are not.
    healthy = checks["database"] == "ok" and checks["vector_store"] == "ok"
    response.status_code = 200 if healthy else 503
    return {"status": "ready" if healthy else "unavailable", "checks": checks,
            "llm_providers": container.gateway.status()}


@router.get("/metrics", include_in_schema=False)
def metrics(authorization: str = Header(default=""), container: Container = Depends(get_container)):
    token = container.settings.METRICS_TOKEN
    if token and not secrets.compare_digest(authorization, f"Bearer {token}"):
        raise HTTPException(401, "Unauthorized")
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
