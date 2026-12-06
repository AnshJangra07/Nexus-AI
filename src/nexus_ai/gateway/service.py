"""The LLM gateway: every model call in NEXUS goes through here.

Responsibilities: provider abstraction, task-based routing, per-tenant rate limit and
daily token budget, retries with backoff, circuit breakers, fallback across providers,
structured-output validation with a controlled retry, cost accounting and call logging.
"""

import json
import logging
import time
from datetime import timedelta

import httpx
from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select

from nexus_ai.cache.backend import CacheBackend
from nexus_ai.cache.layers import Cache, digest
from nexus_ai.core.config import Settings
from nexus_ai.core.errors import RateLimited
from nexus_ai.db.models import LLMCall, utcnow
from nexus_ai.db.session import Database
from nexus_ai.gateway.breaker import CircuitBreaker
from nexus_ai.gateway.errors import LLMUnavailable, ProviderError, StructuredOutputError
from nexus_ai.gateway.providers import Provider
from nexus_ai.gateway.types import TASK_TIER, LLMRequest, LLMResponse, Message
from nexus_ai.observability.metrics import LLM_CALLS, LLM_COST, LLM_TOKENS
from nexus_ai.observability.tracing import span
from nexus_ai.security import ratelimit

logger = logging.getLogger(__name__)


def extract_json(text: str) -> dict:
    """Find the first JSON object in model output (tolerates code fences and chatter)."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in output")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("JSON output is not an object")
    return value


class StructuredMixin:
    """`complete_json` on top of any object that implements `complete`."""

    cache: Cache | None = None

    def complete_json(self, request: LLMRequest, model_cls: type[BaseModel]
                      ) -> tuple[BaseModel, LLMResponse]:
        schema = json.dumps(model_cls.model_json_schema())
        messages = [*request.messages,
                    Message(role="user",
                            content=f"Reply with ONE JSON object only, matching this schema: {schema}")]
        key = (request.org_id, request.task, [m.model_dump() for m in messages],
               request.max_tokens, model_cls.__name__)
        if self.cache and (hit := self.cache.get("llm", *key)) is not None:
            return model_cls.model_validate(hit["parsed"]), LLMResponse(**hit["response"], cached=True)

        error = ""
        for _ in range(2):  # one controlled retry that tells the model what was wrong
            response = self.complete(request.model_copy(update={"messages": messages,
                                                                 "json_mode": True}))
            try:
                parsed = model_cls.model_validate(extract_json(response.text))
            except (ValueError, ValidationError) as exc:
                error = str(exc)[:300]
                messages = [*messages, Message(role="assistant", content=response.text[:2000]),
                            Message(role="user",
                                    content=f"That was invalid ({error}). Reply with valid JSON only.")]
                continue
            if self.cache:
                payload = {"parsed": parsed.model_dump(mode="json"),
                           "response": response.model_dump(exclude={"cached"})}
                self.cache.set("llm", payload, *key)
            return parsed, response
        raise StructuredOutputError(f"Model returned invalid structured output: {error}")


class LLMGateway(StructuredMixin):
    def __init__(self, settings: Settings, providers: list[Provider], cache: Cache,
                 backend: CacheBackend, db: Database | None = None, sleep=time.sleep):
        self.settings = settings
        self.providers = providers
        self.cache = cache
        self.backend = backend
        self.db = db
        self.sleep = sleep
        self.breakers = {
            p.name: CircuitBreaker(settings.LLM_CIRCUIT_FAILURES, settings.LLM_CIRCUIT_RESET_SECONDS)
            for p in providers
        }
        self.pricing: dict[str, list[float]] = json.loads(settings.LLM_PRICING_JSON or "{}")

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def status(self) -> dict:
        return {p.name: self.breakers[p.name].state for p in self.providers}

    def _cost(self, model: str, prompt: int, completion: int) -> float:
        # Unknown models cost 0 here: set LLM_PRICING_JSON={"model": [usd_per_1M_in, usd_per_1M_out]}
        rate_in, rate_out = self.pricing.get(model, [0.0, 0.0])
        return (prompt * rate_in + completion * rate_out) / 1_000_000

    def _admit(self, request: LLMRequest) -> None:
        ratelimit.enforce(self.backend, f"llm:{request.org_id}",
                          self.settings.TENANT_LLM_REQUESTS_PER_MINUTE)
        budget = self.settings.TENANT_DAILY_TOKEN_BUDGET
        if self.db and budget > 0 and request.org_id != "-":
            since = utcnow() - timedelta(days=1)
            with self.db.session() as session:
                used = session.scalar(
                    select(func.coalesce(func.sum(LLMCall.prompt_tokens + LLMCall.completion_tokens), 0))
                    .where(LLMCall.org_id == request.org_id, LLMCall.created_at >= since,
                           LLMCall.status == "ok")
                )
            if used >= budget:
                raise RateLimited("Daily LLM token budget exhausted for this organization",
                                  retry_after=3600)

    def _log(self, request: LLMRequest, provider: str, model: str, status: str, *,
             prompt: int = 0, completion: int = 0, cost: float = 0.0, ms: int = 0,
             error: str | None = None) -> None:
        LLM_CALLS.labels(provider, request.task, status).inc()
        if status == "ok":
            LLM_TOKENS.labels(provider, "prompt").inc(prompt)
            LLM_TOKENS.labels(provider, "completion").inc(completion)
            LLM_COST.labels(provider).inc(cost)
        if self.db:
            try:
                with self.db.session() as session:
                    session.add(LLMCall(
                        org_id=request.org_id, request_id=request.request_id, task=request.task,
                        provider=provider, model=model, status=status, prompt_tokens=prompt,
                        completion_tokens=completion, cost_usd=cost, latency_ms=ms,
                        error=(error or "")[:300] or None))
            except Exception:
                logger.exception("failed to record llm call")

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.providers:
            raise LLMUnavailable("No LLM provider is configured")
        self._admit(request)
        tier = TASK_TIER[request.task]
        failures: list[str] = []
        with span("llm.complete", task=request.task):
            for provider in self.providers:
                breaker = self.breakers[provider.name]
                model = provider.models.get(tier) or next(iter(provider.models.values()))
                if not breaker.allow():
                    failures.append(f"{provider.name}: circuit open")
                    continue
                for attempt in range(self.settings.LLM_MAX_RETRIES + 1):
                    started = time.perf_counter()
                    try:
                        result = provider.complete(
                            model, request.messages, request.max_tokens, request.temperature,
                            request.json_mode, self.settings.LLM_TIMEOUT_SECONDS)
                    except ProviderError as exc:
                        ms = int((time.perf_counter() - started) * 1000)
                        self._log(request, provider.name, model, "error", ms=ms, error=str(exc))
                        failures.append(f"{provider.name}: {exc}")
                        if exc.retryable and attempt < self.settings.LLM_MAX_RETRIES:
                            delay = exc.retry_after if exc.retry_after is not None else 0.5 * 2 ** attempt
                            self.sleep(min(delay, 8.0))
                            continue
                        if exc.status not in (400, 422):  # our bad request is not provider ill-health
                            breaker.failure()
                        else:
                            breaker.success()
                        break
                    ms = int((time.perf_counter() - started) * 1000)
                    breaker.success()
                    cost = self._cost(model, result.prompt_tokens, result.completion_tokens)
                    self._log(request, provider.name, model, "ok", prompt=result.prompt_tokens,
                              completion=result.completion_tokens, cost=cost, ms=ms)
                    return LLMResponse(
                        text=result.text, provider=provider.name, model=model,
                        prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                        cost_usd=cost, latency_ms=ms, attempts=attempt + 1)
        raise LLMUnavailable("All LLM providers failed: " + "; ".join(failures[-4:]))


class RemoteGateway(StructuredMixin):
    """Client for the standalone gateway service (LLM_GATEWAY_URL)."""

    def __init__(self, url: str, api_key: str, cache: Cache | None = None,
                 client: httpx.Client | None = None, timeout: float = 90.0):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.cache = cache
        self.client = client or httpx.Client()
        self.timeout = timeout
        self.available = True

    def status(self) -> dict:
        try:
            return self.client.get(f"{self.url}/health", timeout=3).json().get("providers", {})
        except Exception:
            return {"gateway": "unreachable"}

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            response = self.client.post(f"{self.url}/v1/complete", json=request.model_dump(),
                                        headers={"X-API-Key": self.api_key}, timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Gateway unreachable: {type(exc).__name__}") from exc
        if response.status_code == 429:
            raise RateLimited("LLM rate limit exceeded")
        if response.status_code >= 400:
            raise LLMUnavailable(f"Gateway error {response.status_code}")
        return LLMResponse.model_validate(response.json())


def digest_key(*parts) -> str:  # re-exported for tests
    return digest(*parts)
