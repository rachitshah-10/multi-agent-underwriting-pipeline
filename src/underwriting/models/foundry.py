import os
import time
from collections.abc import Callable
from typing import Any, Literal

from anthropic import AnthropicFoundry
from dotenv import load_dotenv

from underwriting.models.base import ModelResponse, ModelUnavailable

DEFAULT_FOUNDRY_ENDPOINT = "https://foundry-apps-01.services.ai.azure.com/anthropic"
DEFAULT_FOUNDRY_DEPLOYMENT = "claude-sonnet-5-5"
EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]


class AnthropicFoundryModel:
    """Adapter wrapping Azure AI Foundry's AnthropicFoundry SDK behind LLMModel."""

    def __init__(
        self,
        client: Any,
        deployment_name: str = DEFAULT_FOUNDRY_DEPLOYMENT,
        max_tokens: int = 1024,
        effort: EffortLevel = "low",
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Initialize the adapter with an injected Foundry client and clock."""
        self._client = client
        self._deployment_name = deployment_name
        self._max_tokens = max_tokens
        self._effort = effort
        self._clock = clock

    @classmethod
    def from_env(
        cls,
        effort: EffortLevel = "low",
        max_tokens: int = 1024,
        timeout: float = 15.0,
    ) -> "AnthropicFoundryModel":
        """Build an AnthropicFoundryModel configured from environment variables."""
        load_dotenv()
        # Support both standard CI secret naming and local .env key alias
        api_key = os.environ.get("AZURE_FOUNDRY_API_KEY") or os.environ.get(
            "FOUNDRY_API_KEY_SONNET_5.5"
        )
        if not api_key:
            raise ValueError(
                "Missing Azure Foundry API key: set AZURE_FOUNDRY_API_KEY or "
                "FOUNDRY_API_KEY_SONNET_5.5"
            )
        endpoint = os.environ.get("AZURE_FOUNDRY_ENDPOINT", DEFAULT_FOUNDRY_ENDPOINT)
        deployment = os.environ.get("AZURE_FOUNDRY_DEPLOYMENT", DEFAULT_FOUNDRY_DEPLOYMENT)
        client = AnthropicFoundry(
            api_key=api_key,
            base_url=endpoint,
            timeout=timeout,
            max_retries=0,
        )
        return cls(
            client=client,
            deployment_name=deployment,
            max_tokens=max_tokens,
            effort=effort,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Call Azure Foundry messages API and return a normalized ModelResponse."""
        start = self._clock()
        try:
            message = self._client.messages.create(
                model=self._deployment_name,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                max_tokens=self._max_tokens,
                output_config={"effort": self._effort},
            )
        except TimeoutError:
            # Preserve TimeoutError so orchestrator retry-then-escalate handles it explicitly
            raise
        except Exception as exc:
            raise ModelUnavailable(f"Azure Foundry call failed: {exc}") from exc

        elapsed_ms = (self._clock() - start) * 1000.0
        text = "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        )
        usage = getattr(message, "usage", None)
        return ModelResponse(
            text=text,
            input_tokens=int(getattr(usage, "input_tokens", 0)),
            output_tokens=int(getattr(usage, "output_tokens", 0)),
            model_name=self._deployment_name,
            provider="azure_foundry",
            latency_ms=elapsed_ms,
        )
