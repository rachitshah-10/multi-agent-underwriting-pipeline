import os
from dataclasses import dataclass

import pytest

from underwriting.models import (
    AnthropicFoundryModel,
    FallbackModel,
    ModelResponse,
    ModelUnavailable,
    SimulatedLatencyModel,
    calculate_cost_usd,
)

DEFAULT_SYSTEM = "You are a concise underwriting assistant."
DEFAULT_USER = "Respond with OK."
FIXED_CLOCK_STEPS = [10.0, 10.25]


@dataclass
class _FakeTextBlock:
    type: str
    text: str


@dataclass
class _FakeUsage:
    input_tokens: int
    output_tokens: int


@dataclass
class _FakeMessage:
    content: list[_FakeTextBlock]
    usage: _FakeUsage


class _FakeMessagesAPI:
    def __init__(self, response: _FakeMessage | None = None, error: Exception | None = None):
        """Store canned response or error and capture kwargs from create calls."""
        self.response = response
        self.error = error
        self.last_kwargs: dict[str, object] = {}

    def create(self, **kwargs: object) -> _FakeMessage:
        """Record call arguments and return the canned message or raise."""
        self.last_kwargs = dict(kwargs)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


class _FakeFoundryClient:
    def __init__(self, response: _FakeMessage | None = None, error: Exception | None = None):
        """Expose a messages namespace matching AnthropicFoundry."""
        self.messages = _FakeMessagesAPI(response=response, error=error)


def _step_clock(steps: list[float]):
    """Return a deterministic clock callable yielding values from steps."""
    iterator = iter(steps)
    return lambda: next(iterator)


class _StubModel:
    def __init__(self, response: ModelResponse | None = None, error: Exception | None = None):
        """Return a fixed ModelResponse or raise a configured exception."""
        self.response = response
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Record prompt pair and return response or raise error."""
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


class _ExplodingModel:
    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Fail immediately if called when backup should not be invoked."""
        raise AssertionError("Backup model should not be called when primary succeeds")


# ---------- calculate_cost_usd ----------


def test_calculate_cost_usd_zero_tokens_returns_zero():
    assert calculate_cost_usd("claude-sonnet-5-5", 0, 0) == pytest.approx(0.0)


def test_calculate_cost_usd_one_million_input_tokens_matches_sonnet_rate():
    assert calculate_cost_usd("claude-sonnet-5-5", 1_000_000, 0) == pytest.approx(3.0)


def test_calculate_cost_usd_one_million_output_tokens_matches_sonnet_rate():
    assert calculate_cost_usd("claude-sonnet-5-5", 0, 1_000_000) == pytest.approx(15.0)


def test_calculate_cost_usd_unknown_model_uses_default_rate():
    assert calculate_cost_usd("custom-model", 1_000_000, 0) == pytest.approx(3.0)


def test_calculate_cost_usd_negative_input_tokens_raises_value_error():
    with pytest.raises(ValueError):
        calculate_cost_usd("claude-sonnet-5-5", -1, 10)


def test_calculate_cost_usd_negative_output_tokens_raises_value_error():
    with pytest.raises(ValueError):
        calculate_cost_usd("claude-sonnet-5-5", 10, -1)


# ---------- AnthropicFoundryModel ----------


def test_foundry_model_returns_concatenated_text_blocks():
    fake_msg = _FakeMessage(
        content=[
            _FakeTextBlock(type="thinking", text="hidden"),
            _FakeTextBlock(type="text", text="Hello "),
            _FakeTextBlock(type="text", text="world"),
        ],
        usage=_FakeUsage(input_tokens=12, output_tokens=5),
    )
    model = AnthropicFoundryModel(
        client=_FakeFoundryClient(response=fake_msg),
        deployment_name="claude-sonnet-5-5",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    result = model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert result.text == "Hello world"


def test_foundry_model_records_input_tokens():
    fake_msg = _FakeMessage(
        content=[_FakeTextBlock(type="text", text="OK")],
        usage=_FakeUsage(input_tokens=42, output_tokens=7),
    )
    model = AnthropicFoundryModel(
        client=_FakeFoundryClient(response=fake_msg),
        deployment_name="claude-sonnet-5-5",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    result = model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert result.input_tokens == 42


def test_foundry_model_records_output_tokens():
    fake_msg = _FakeMessage(
        content=[_FakeTextBlock(type="text", text="OK")],
        usage=_FakeUsage(input_tokens=42, output_tokens=7),
    )
    model = AnthropicFoundryModel(
        client=_FakeFoundryClient(response=fake_msg),
        deployment_name="claude-sonnet-5-5",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    result = model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert result.output_tokens == 7


def test_foundry_model_records_latency_ms_from_injected_clock():
    fake_msg = _FakeMessage(
        content=[_FakeTextBlock(type="text", text="OK")],
        usage=_FakeUsage(input_tokens=10, output_tokens=2),
    )
    model = AnthropicFoundryModel(
        client=_FakeFoundryClient(response=fake_msg),
        deployment_name="claude-sonnet-5-5",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    result = model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert result.latency_ms == pytest.approx(250.0)


def test_foundry_model_sends_low_reasoning_effort_config():
    client = _FakeFoundryClient(
        response=_FakeMessage(
            content=[_FakeTextBlock(type="text", text="OK")],
            usage=_FakeUsage(input_tokens=10, output_tokens=2),
        )
    )
    model = AnthropicFoundryModel(
        client=client,
        deployment_name="claude-sonnet-5-5",
        effort="low",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert client.messages.last_kwargs["output_config"] == {"effort": "low"}


def test_foundry_model_passes_system_prompt_to_client():
    client = _FakeFoundryClient(
        response=_FakeMessage(
            content=[_FakeTextBlock(type="text", text="OK")],
            usage=_FakeUsage(input_tokens=10, output_tokens=2),
        )
    )
    model = AnthropicFoundryModel(
        client=client,
        deployment_name="claude-sonnet-5-5",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert client.messages.last_kwargs["system"] == DEFAULT_SYSTEM


def test_foundry_model_wraps_provider_exception_as_model_unavailable():
    client = _FakeFoundryClient(error=RuntimeError("503 service unavailable"))
    model = AnthropicFoundryModel(
        client=client,
        deployment_name="claude-sonnet-5-5",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    with pytest.raises(ModelUnavailable):
        model.generate(DEFAULT_SYSTEM, DEFAULT_USER)


def test_foundry_model_preserves_timeout_error_for_retry_handling():
    client = _FakeFoundryClient(error=TimeoutError("request timed out"))
    model = AnthropicFoundryModel(
        client=client,
        deployment_name="claude-sonnet-5-5",
        clock=_step_clock(FIXED_CLOCK_STEPS),
    )

    with pytest.raises(TimeoutError):
        model.generate(DEFAULT_SYSTEM, DEFAULT_USER)


# ---------- FallbackModel ----------


def test_fallback_model_returns_primary_response_when_primary_succeeds():
    primary_resp = ModelResponse(
        text="primary",
        input_tokens=10,
        output_tokens=5,
        model_name="claude-sonnet-5-5",
        provider="azure_foundry",
        latency_ms=100.0,
    )
    model = FallbackModel(primary=_StubModel(response=primary_resp), backup=_ExplodingModel())

    result = model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert result.text == "primary"


def test_fallback_model_calls_backup_when_primary_raises_model_unavailable():
    backup_resp = ModelResponse(
        text="backup",
        input_tokens=12,
        output_tokens=6,
        model_name="backup-model",
        provider="backup",
        latency_ms=80.0,
    )
    primary = _StubModel(error=ModelUnavailable("primary down"))
    backup = _StubModel(response=backup_resp)
    model = FallbackModel(primary=primary, backup=backup)

    result = model.generate(DEFAULT_SYSTEM, DEFAULT_USER)

    assert result.text == "backup"


def test_fallback_model_does_not_swallow_unexpected_value_error():
    primary = _StubModel(error=ValueError("invalid prompt"))
    model = FallbackModel(primary=primary, backup=_ExplodingModel())

    with pytest.raises(ValueError):
        model.generate(DEFAULT_SYSTEM, DEFAULT_USER)


# ---------- SimulatedLatencyModel ----------


def test_simulated_latency_model_returns_responder_text():
    model = SimulatedLatencyModel(
        responder=lambda sys_p, usr_p: f"echo:{usr_p}",
        latency_ms=0.0,
        sleeper=lambda _: None,
    )

    result = model.generate(DEFAULT_SYSTEM, "ping")

    assert result.text == "echo:ping"


def test_simulated_latency_model_invokes_sleeper_with_configured_seconds():
    slept: list[float] = []
    model = SimulatedLatencyModel(
        responder=lambda sys_p, usr_p: "ok",
        latency_ms=25.0,
        sleeper=slept.append,
    )

    model.generate(DEFAULT_SYSTEM, "ping")

    assert slept == [pytest.approx(0.025)]


def test_simulated_latency_model_rejects_negative_latency():
    with pytest.raises(ValueError):
        SimulatedLatencyModel(responder=lambda s, u: "ok", latency_ms=-1.0)


# ---------- real dependency (slow) ----------


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.skipif(
    not (os.environ.get("AZURE_FOUNDRY_API_KEY") or os.environ.get("FOUNDRY_API_KEY_SONNET_5.5")),
    reason="Azure Foundry API key not set",
)
def test_real_anthropic_foundry_model_returns_non_empty_text():
    model = AnthropicFoundryModel.from_env()

    result = model.generate("Reply in one word.", "What is the capital of France?")

    assert "paris" in result.text.lower()
