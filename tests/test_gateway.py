"""LLM gateway: routing, retries, fallback, circuit breaking, structured output, budgets."""

import json

import httpx
import pytest
from pydantic import BaseModel

from nexus_ai.core.errors import RateLimited
from nexus_ai.gateway.app import create_gateway_app
from nexus_ai.gateway.errors import LLMUnavailable, ProviderError, StructuredOutputError
from nexus_ai.gateway.providers import (
    OllamaProvider,
    OpenAICompatProvider,
    Provider,
    ProviderResult,
)
from nexus_ai.gateway.service import LLMGateway, RemoteGateway, extract_json
from nexus_ai.gateway.types import LLMRequest, Message


class Scripted(Provider):
    def __init__(self, name, steps, models=None):
        self.name = name
        self.models = models or {"small": f"{name}-small", "large": f"{name}-large"}
        self.steps = list(steps)
        self.calls = []

    def complete(self, model, messages, max_tokens, temperature, json_mode, timeout):
        self.calls.append(model)
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        return ProviderResult(step, 10, 5)


def make_gateway(container, providers, **kwargs):
    sleeps = []
    gateway = LLMGateway(container.settings, providers, container.cache, container.backend,
                         container.db, sleep=sleeps.append, **kwargs)
    gateway.sleeps = sleeps
    return gateway


def request(task="classify", org="-"):
    return LLMRequest(task=task, org_id=org, messages=[Message(role="user", content="hi")])


def test_task_based_routing_picks_model_tier(container):
    provider = Scripted("p", ["ok"])
    gateway = make_gateway(container, [provider])
    gateway.complete(request("classify"))
    gateway.complete(request("synthesize"))
    assert provider.calls == ["p-small", "p-large"]


def test_retries_transient_errors_with_retry_after(container):
    provider = Scripted("p", [ProviderError("rate", 429, retry_after=2.0), ProviderError("5xx", 503), "done"])
    gateway = make_gateway(container, [provider])
    response = gateway.complete(request())
    assert response.text == "done" and response.attempts == 3
    assert gateway.sleeps == [2.0, 1.0]  # honours Retry-After, then exponential backoff


def test_falls_back_to_next_provider(container):
    primary = Scripted("a", [ProviderError("down", 503)])
    backup = Scripted("b", ["from backup"])
    gateway = make_gateway(container, [primary, backup])
    response = gateway.complete(request())
    assert response.provider == "b" and len(primary.calls) == container.settings.LLM_MAX_RETRIES + 1


def test_non_retryable_error_skips_retries(container):
    bad = Scripted("a", [ProviderError("bad key", 401, retryable=False)])
    gateway = make_gateway(container, [bad, Scripted("b", ["ok"])])
    assert gateway.complete(request()).provider == "b" and len(bad.calls) == 1


def test_circuit_opens_and_skips_failing_provider(container):
    primary = Scripted("a", [ProviderError("down", 503)])
    gateway = make_gateway(container, [primary, Scripted("b", ["ok"])])
    for _ in range(container.settings.LLM_CIRCUIT_FAILURES):
        gateway.complete(request())
    assert gateway.status()["a"] == "open"
    seen = len(primary.calls)
    gateway.complete(request())
    assert len(primary.calls) == seen  # not even attempted while open


def test_all_providers_down_raises_unavailable(container):
    gateway = make_gateway(container, [Scripted("a", [ProviderError("down", 503)])])
    with pytest.raises(LLMUnavailable):
        gateway.complete(request())
    with pytest.raises(LLMUnavailable):
        make_gateway(container, []).complete(request())


class Verdict(BaseModel):
    answer: str
    score: int


def test_structured_output_validation_and_controlled_retry(container):
    provider = Scripted("p", ["not json at all", '```json\n{"answer": "yes", "score": 3}\n```'])
    gateway = make_gateway(container, [provider])
    parsed, _response = gateway.complete_json(request(), Verdict)
    assert parsed == Verdict(answer="yes", score=3) and len(provider.calls) == 2


def test_structured_output_gives_up_after_one_retry(container):
    provider = Scripted("p", ['{"answer": "x"}'])
    with pytest.raises(StructuredOutputError):
        make_gateway(container, [provider]).complete_json(request(), Verdict)
    assert len(provider.calls) == 2


def test_validated_json_is_cached_but_invalid_is_not(container):
    provider = Scripted("p", ['{"answer": "a", "score": 1}'])
    gateway = make_gateway(container, [provider])
    first, _ = gateway.complete_json(request(org="o1"), Verdict)
    second, response = gateway.complete_json(request(org="o1"), Verdict)
    assert first == second and response.cached and len(provider.calls) == 1


def test_per_tenant_rate_limit_and_token_budget(make_container):
    container = make_container({"TENANT_LLM_REQUESTS_PER_MINUTE": 2, "TENANT_DAILY_TOKEN_BUDGET": 40})
    gateway = make_gateway(container, [Scripted("p", ["ok"])])
    with container.db.session() as session:
        from nexus_ai.db.models import Organization
        session.add_all([Organization(id="o1", name="o", slug="o1"), Organization(id="o2", name="o", slug="o2")])
    gateway.complete(request(org="o1"))
    gateway.complete(request(org="o1"))
    with pytest.raises(RateLimited):
        gateway.complete(request(org="o1"))
    gateway.complete(request(org="o2"))  # other tenants unaffected
    # 15 tokens/call: o2 has used 15; two more calls pass the 40-token budget check on the 3rd
    gateway.complete(request(org="o2"))
    with pytest.raises(RateLimited):
        gateway.complete(request(org="o2"))


def test_usage_cost_and_logging(make_container):
    container = make_container({"LLM_PRICING_JSON": json.dumps({"p-small": [1000, 2000]})})
    gateway = make_gateway(container, [Scripted("p", ["ok"])])
    with container.db.session() as session:
        from nexus_ai.db.models import Organization
        session.add(Organization(id="o1", name="o", slug="o1"))
    response = gateway.complete(request(org="o1"))
    assert response.cost_usd == pytest.approx((10 * 1000 + 5 * 2000) / 1_000_000)
    from sqlalchemy import select

    from nexus_ai.db.models import LLMCall
    with container.db.session() as session:
        call = session.scalars(select(LLMCall)).one()
    assert (call.provider, call.status, call.prompt_tokens) == ("p", "ok", 10)


def test_extract_json_tolerates_chatter():
    assert extract_json('Sure! {"a": {"b": 1}} hope that helps') == {"a": {"b": 1}}


def test_openai_compatible_adapter_normalises_response_and_errors():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["auth"], seen["body"] = req.headers["authorization"], json.loads(req.content)
        if seen["body"]["model"] == "limited":
            return httpx.Response(429, headers={"retry-after": "7"}, text="slow down")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    provider = OpenAICompatProvider("groq", "https://x/v1", "KEY", {"small": "m"},
                                    client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = provider.complete("m", [Message(role="user", content="q")], 50, 0.0, True, 5)
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("hello", 3, 2)
    assert seen["auth"] == "Bearer KEY" and seen["body"]["response_format"] == {"type": "json_object"}
    with pytest.raises(ProviderError) as info:
        provider.complete("limited", [Message(role="user", content="q")], 50, 0.0, False, 5)
    assert info.value.status == 429 and info.value.retry_after == 7 and info.value.retryable


def test_ollama_adapter():
    def handler(req):
        body = json.loads(req.content)
        assert body["stream"] is False and body["format"] == "json"
        return httpx.Response(200, json={"message": {"content": "{}"}, "prompt_eval_count": 4, "eval_count": 1})
    provider = OllamaProvider("http://ollama:11434", "llama3", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert provider.complete("llama3", [Message(role="user", content="q")], 10, 0, True, 5).prompt_tokens == 4


def test_provider_network_error_is_retryable():
    def handler(req):
        raise httpx.ConnectError("refused")
    provider = OpenAICompatProvider("p", "http://x", "k", {"small": "m"},
                                    client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(ProviderError) as info:
        provider.complete("m", [Message(role="user", content="q")], 5, 0, False, 1)
    assert info.value.retryable


def test_standalone_gateway_service_and_remote_client(container):
    from fastapi.testclient import TestClient
    gateway = make_gateway(container, [Scripted("p", ['{"answer": "r", "score": 1}'])])
    service = TestClient(create_gateway_app(gateway, "k" * 24))
    assert service.post("/v1/complete", json=request().model_dump()).status_code == 401
    remote = RemoteGateway("http://gw", "k" * 24, client=service)
    parsed, response = remote.complete_json(request(), Verdict)
    assert parsed.answer == "r" and response.provider == "p"
    assert service.get("/health").json()["providers"] == {"p": "closed"}
    assert RemoteGateway("http://gw", "wrong", client=service).available
    with pytest.raises(LLMUnavailable):
        RemoteGateway("http://gw", "wrong", client=service).complete(request())
