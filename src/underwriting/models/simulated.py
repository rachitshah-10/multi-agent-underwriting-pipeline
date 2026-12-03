import time
from collections.abc import Callable

from underwriting.models.base import ModelResponse


class SimulatedLatencyModel:
    """Deterministic LLMModel adapter with configurable latency for unit and load tests."""

    def __init__(
        self,
        responder: Callable[[str, str], str],
        latency_ms: float = 0.0,
        model_name: str = "simulated-model",
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        """Configure deterministic responder, simulated latency, and sleeper hook."""
        if latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")
        self._responder = responder
        self._latency_ms = latency_ms
        self._model_name = model_name
        self._sleeper = sleeper

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Simulate latency, invoke responder, and estimate token counts."""
        if self._latency_ms > 0:
            self._sleeper(self._latency_ms / 1000.0)
        text = self._responder(system_prompt, user_prompt)
        # Lightweight word-based token estimate for deterministic tracing
        input_tokens = max(1, len((system_prompt + " " + user_prompt).split()))
        output_tokens = max(1, len(text.split()))
        return ModelResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_name=self._model_name,
            provider="simulated",
            latency_ms=self._latency_ms,
        )
