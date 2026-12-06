from nexus_ai.core.errors import NexusError, ServiceUnavailable


class ProviderError(Exception):
    def __init__(self, message: str, status: int | None = None,
                 retry_after: float | None = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.retryable = retryable


class LLMUnavailable(ServiceUnavailable):
    code = "llm_unavailable"


class StructuredOutputError(NexusError):
    status_code = 502
    code = "invalid_model_output"
