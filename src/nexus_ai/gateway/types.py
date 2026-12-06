from typing import Literal

from pydantic import BaseModel, Field

Task = Literal["classify", "rewrite", "grade", "plan", "synthesize", "evaluate"]
# Routing tier per task: cheap and fast for routine steps, capable for reasoning.
TASK_TIER: dict[str, str] = {
    "classify": "small", "rewrite": "small", "grade": "small", "plan": "small",
    "synthesize": "large", "evaluate": "large",
}


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    task: Task
    messages: list[Message]
    max_tokens: int = Field(default=800, ge=1, le=4000)
    temperature: float = Field(default=0.0, ge=0, le=1)
    json_mode: bool = False
    org_id: str = "-"
    request_id: str = "-"


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    cached: bool = False
    attempts: int = 1
