"""Provider adapters. Each normalises a vendor API into `ProviderResult`."""

from dataclasses import dataclass

import httpx

from nexus_ai.core.config import Settings
from nexus_ai.gateway.errors import ProviderError
from nexus_ai.gateway.types import Message
from nexus_ai.ingestion.chunking import count_tokens


@dataclass
class ProviderResult:
    text: str
    prompt_tokens: int
    completion_tokens: int


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers.get("retry-after", ""))
    except ValueError:
        return None


def _raise_for_status(response: httpx.Response) -> None:
    status = response.status_code
    if status < 400:
        return
    detail = response.text[:200]
    # 429 and 5xx are transient; 4xx means our request is wrong, so retrying cannot help.
    retryable = status == 429 or status >= 500
    raise ProviderError(f"HTTP {status}: {detail}", status, _retry_after(response), retryable)


class Provider:
    name: str
    models: dict[str, str]

    def complete(self, model: str, messages: list[Message], max_tokens: int,
                 temperature: float, json_mode: bool, timeout: float) -> ProviderResult:
        raise NotImplementedError


class OpenAICompatProvider(Provider):
    """Groq, Hugging Face router and any OpenAI-compatible endpoint."""

    def __init__(self, name: str, base_url: str, api_key: str, models: dict[str, str],
                 client: httpx.Client | None = None):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.models = models
        self.client = client or httpx.Client()

    def complete(self, model, messages, max_tokens, temperature, json_mode, timeout):
        body = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            response = self.client.post(
                f"{self.base_url}/chat/completions", json=body, timeout=timeout,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
        _raise_for_status(response)
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Malformed provider response") from exc
        usage = data.get("usage") or {}
        return ProviderResult(
            text,
            int(usage.get("prompt_tokens") or sum(count_tokens(m.content) for m in messages)),
            int(usage.get("completion_tokens") or count_tokens(text)),
        )


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, base_url: str, model: str, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.models = {"small": model, "large": model}
        self.client = client or httpx.Client()

    def complete(self, model, messages, max_tokens, temperature, json_mode, timeout):
        body = {
            "model": model, "stream": False,
            "messages": [m.model_dump() for m in messages],
            "options": {"num_predict": max_tokens, "temperature": temperature},
        }
        if json_mode:
            body["format"] = "json"
        try:
            response = self.client.post(f"{self.base_url}/api/chat", json=body, timeout=timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
        _raise_for_status(response)
        try:
            data = response.json()
            text = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError("Malformed provider response") from exc
        return ProviderResult(text, int(data.get("prompt_eval_count") or 0),
                              int(data.get("eval_count") or count_tokens(text)))


def build_providers(settings: Settings) -> list[Provider]:
    """Configured providers in priority order. Unconfigured ones are simply absent."""
    available: dict[str, Provider] = {}
    if settings.GROQ_API_KEY:
        available["groq"] = OpenAICompatProvider(
            "groq", settings.GROQ_BASE_URL, settings.GROQ_API_KEY,
            {"small": settings.GROQ_SMALL_MODEL, "large": settings.GROQ_LARGE_MODEL})
    if settings.OLLAMA_BASE_URL:
        available["ollama"] = OllamaProvider(settings.OLLAMA_BASE_URL, settings.OLLAMA_MODEL)
    if settings.HF_API_KEY:
        available["huggingface"] = OpenAICompatProvider(
            "huggingface", settings.HF_BASE_URL, settings.HF_API_KEY,
            {"small": settings.HF_MODEL, "large": settings.HF_MODEL})
    order = [n.strip() for n in settings.LLM_PROVIDERS.split(",") if n.strip()]
    return [available[n] for n in order if n in available]
