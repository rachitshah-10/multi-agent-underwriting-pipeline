from underwriting.models.base import LLMModel, ModelResponse, ModelUnavailable


class FallbackModel:
    """Adapter decorator that falls back to a backup LLMModel on ModelUnavailable."""

    def __init__(self, primary: LLMModel, backup: LLMModel) -> None:
        """Store primary and backup model adapters."""
        self._primary = primary
        self._backup = backup

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Invoke primary model and delegate to backup if primary is unavailable."""
        try:
            return self._primary.generate(system_prompt, user_prompt)
        except ModelUnavailable:
            return self._backup.generate(system_prompt, user_prompt)
