from dataclasses import dataclass
from typing import Protocol


class ModelUnavailable(Exception):
    """Raised when a model provider fails with a recoverable availability error."""


@dataclass(frozen=True)
class ModelResponse:
    """Immutable normalized response returned by any LLMModel adapter."""

    text: str
    input_tokens: int
    output_tokens: int
    model_name: str
    provider: str
    latency_ms: float


class LLMModel(Protocol):
    """Common provider-agnostic interface for text generation adapters."""

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Generate a normalized text response for the given prompts."""
        ...
