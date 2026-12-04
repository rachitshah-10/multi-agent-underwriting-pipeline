import json

import pytest

from underwriting.bureau import MockBureauClient
from underwriting.models import ModelResponse
from underwriting.pipeline import UnderwritingPipeline
from underwriting.queue import SQLiteMessageQueue
from underwriting.resilience import RetryPolicy, StageExecutionError, execute_with_retry
from underwriting.sample_cases import SAMPLE_APPLICATIONS
from underwriting.tracing import SQLiteTraceStore


class _TimeoutOnRiskModel:
    def __init__(self, fail_risk_attempts: int) -> None:
        """Raise TimeoutError on risk_scoring prompts for fail_risk_attempts calls."""
        self._fail_remaining = fail_risk_attempts
        self.risk_attempts = 0
        self.recommendation_calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Route prompts deterministically and inject TimeoutError into risk scoring."""
        lower = system_prompt.lower()
        if "intake specialist" in lower:
            text = json.dumps(
                {
                    "intended_use": "commute",
                    "aftermarket_mods": False,
                    "unlisted_drivers_mentioned": False,
                    "missing_fields": [],
                    "intake_notes": "Clean intake.",
                }
            )
        elif "enrichment specialist" in lower:
            text = json.dumps(
                {
                    "material_discrepancy": False,
                    "discrepancy_details": [],
                    "enrichment_summary": "Clean bureau match.",
                }
            )
        elif "risk scoring actuary" in lower:
            self.risk_attempts += 1
            if self._fail_remaining > 0:
                self._fail_remaining -= 1
                raise TimeoutError("Risk scoring model call timed out")
            text = json.dumps(
                {
                    "risk_score": 20,
                    "risk_tier": "LOW",
                    "risk_factors": ["Clean record"],
                    "reasoning": "Low risk.",
                }
            )
        else:
            self.recommendation_calls += 1
            text = json.dumps(
                {
                    "decision": "APPROVE",
                    "confidence": 0.95,
                    "customer_message": "Approved!",
                    "underwriter_notes": "Clean.",
                }
            )

        return ModelResponse(
            text=text,
            input_tokens=50,
            output_tokens=25,
            model_name="simulated-model",
            provider="simulated",
            latency_ms=10.0,
        )


def _fast_retry_policy(sleeps: list[float] | None = None, max_retries: int = 2) -> RetryPolicy:
    """Create a deterministic RetryPolicy capturing sleep durations without real waiting."""
    recorded = sleeps if sleeps is not None else []
    return RetryPolicy(max_retries=max_retries, base_backoff_s=0.5, sleeper=recorded.append)


# ---------- execute_with_retry ----------


def test_execute_with_retry_first_attempt_success_reports_zero_retries():
    policy = _fast_retry_policy()

    _, retries = execute_with_retry("risk_scoring", "risk_scoring_agent", lambda: "ok", policy)

    assert retries == 0


def test_execute_with_retry_transient_timeout_recovers_on_second_attempt():
    attempts = {"count": 0}

    def _flaky():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("transient timeout")
        return "recovered"

    value, _ = execute_with_retry(
        "risk_scoring", "risk_scoring_agent", _flaky, _fast_retry_policy()
    )

    assert value == "recovered"


def test_execute_with_retry_succeeds_on_exact_last_allowed_retry():
    attempts = {"count": 0}

    def _flaky_twice():
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise TimeoutError("transient timeout")
        return "ok"

    _, retries = execute_with_retry(
        "risk_scoring", "risk_scoring_agent", _flaky_twice, _fast_retry_policy(max_retries=2)
    )

    assert retries == 2


def test_execute_with_retry_exhausted_retries_raises_stage_execution_error():
    policy = _fast_retry_policy(max_retries=2)

    def _always_timeout():
        raise TimeoutError("persistent timeout")

    with pytest.raises(StageExecutionError):
        execute_with_retry("risk_scoring", "risk_scoring_agent", _always_timeout, policy)


def test_execute_with_retry_applies_exponential_backoff_schedule():
    sleeps: list[float] = []
    policy = _fast_retry_policy(sleeps=sleeps, max_retries=2)

    def _always_timeout():
        raise TimeoutError("persistent timeout")

    try:
        execute_with_retry("risk_scoring", "risk_scoring_agent", _always_timeout, policy)
    except StageExecutionError:
        pass

    assert sleeps == [pytest.approx(0.5), pytest.approx(1.0)]


def test_execute_with_retry_does_not_retry_non_transient_value_error():
    attempts = {"count": 0}

    def _bad_input():
        attempts["count"] += 1
        raise ValueError("malformed payload")

    try:
        execute_with_retry("intake", "intake_agent", _bad_input, _fast_retry_policy())
    except ValueError:
        pass

    assert attempts["count"] == 1


def test_retry_policy_defaults_to_two_max_retries():
    assert RetryPolicy().max_retries == 2


def test_retry_policy_defaults_to_half_second_base_backoff():
    assert RetryPolicy().base_backoff_s == pytest.approx(0.5)


def test_retry_policy_rejects_negative_max_retries():
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1, base_backoff_s=0.5)


def test_retry_policy_rejects_negative_base_backoff():
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=2, base_backoff_s=-0.1)


# ---------- UnderwritingPipeline: retry-then-escalate ----------


def test_pipeline_persistent_risk_timeout_escalates_to_human_underwriter(tmp_path):
    model = _TimeoutOnRiskModel(fail_risk_attempts=5)
    pipeline = UnderwritingPipeline(
        model=model,
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=SQLiteTraceStore(tmp_path / "traces.db"),
        retry_policy=_fast_retry_policy(max_retries=2),
    )

    decision = pipeline.run(SAMPLE_APPLICATIONS[0])

    assert decision.decision == "REFER_TO_UNDERWRITER"


def test_pipeline_persistent_risk_timeout_attempts_initial_plus_two_retries(tmp_path):
    model = _TimeoutOnRiskModel(fail_risk_attempts=5)
    pipeline = UnderwritingPipeline(
        model=model,
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=SQLiteTraceStore(tmp_path / "traces.db"),
        retry_policy=_fast_retry_policy(max_retries=2),
    )

    pipeline.run(SAMPLE_APPLICATIONS[0])

    assert model.risk_attempts == 3


def test_pipeline_persistent_risk_timeout_never_calls_recommendation_agent(tmp_path):
    model = _TimeoutOnRiskModel(fail_risk_attempts=5)
    pipeline = UnderwritingPipeline(
        model=model,
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=SQLiteTraceStore(tmp_path / "traces.db"),
        retry_policy=_fast_retry_policy(max_retries=2),
    )

    pipeline.run(SAMPLE_APPLICATIONS[0])

    assert model.recommendation_calls == 0


def test_pipeline_persistent_risk_timeout_logs_error_and_retries_in_trace(tmp_path):
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    pipeline = UnderwritingPipeline(
        model=_TimeoutOnRiskModel(fail_risk_attempts=5),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=traces,
        retry_policy=_fast_retry_policy(max_retries=2),
    )
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    risk_trace = [t for t in traces.get_case_trace(app.case_id) if t.agent == "risk_scoring_agent"][
        0
    ]

    assert risk_trace.retries == 2


def test_pipeline_persistent_risk_timeout_records_error_message_in_trace(tmp_path):
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    pipeline = UnderwritingPipeline(
        model=_TimeoutOnRiskModel(fail_risk_attempts=5),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=traces,
        retry_policy=_fast_retry_policy(max_retries=2),
    )
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    risk_trace = [t for t in traces.get_case_trace(app.case_id) if t.agent == "risk_scoring_agent"][
        0
    ]

    assert "timed out" in (risk_trace.error or "").lower()


def test_pipeline_transient_risk_timeout_recovers_and_approves(tmp_path):
    model = _TimeoutOnRiskModel(fail_risk_attempts=1)
    pipeline = UnderwritingPipeline(
        model=model,
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=SQLiteTraceStore(tmp_path / "traces.db"),
        retry_policy=_fast_retry_policy(max_retries=2),
    )

    decision = pipeline.run(SAMPLE_APPLICATIONS[0])

    assert decision.decision == "APPROVE"


def test_pipeline_transient_risk_timeout_logs_retry_count_on_recovery(tmp_path):
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    pipeline = UnderwritingPipeline(
        model=_TimeoutOnRiskModel(fail_risk_attempts=1),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=traces,
        retry_policy=_fast_retry_policy(max_retries=2),
    )
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    risk_trace = [t for t in traces.get_case_trace(app.case_id) if t.agent == "risk_scoring_agent"][
        0
    ]

    assert risk_trace.retries == 1


# ---------- UnderwritingPipeline: malformed LLM responses & escalation tracing ----------


class _BadResponseModel:
    def __init__(self, target_stage: str, bad_text: str) -> None:
        """Return bad_text on target_stage prompts and valid JSON on all other stages."""
        self._target_stage = target_stage
        self._bad_text = bad_text
        self.target_attempts = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Route prompts and inject malformed output on the configured target stage."""
        lower = system_prompt.lower()
        if "intake specialist" in lower:
            stage = "intake"
            text = json.dumps(
                {
                    "intended_use": "commute",
                    "aftermarket_mods": False,
                    "unlisted_drivers_mentioned": False,
                    "missing_fields": [],
                    "intake_notes": "Clean intake.",
                }
            )
        elif "enrichment specialist" in lower:
            stage = "enrichment"
            text = json.dumps(
                {
                    "material_discrepancy": False,
                    "discrepancy_details": [],
                    "enrichment_summary": "Clean bureau match.",
                }
            )
        elif "risk scoring actuary" in lower:
            stage = "risk_scoring"
            text = json.dumps(
                {
                    "risk_score": 20,
                    "risk_tier": "LOW",
                    "risk_factors": ["Clean record"],
                    "reasoning": "Low risk.",
                }
            )
        else:
            stage = "recommendation"
            text = json.dumps(
                {
                    "decision": "APPROVE",
                    "confidence": 0.95,
                    "customer_message": "Approved!",
                    "underwriter_notes": "Clean.",
                }
            )

        if stage == self._target_stage:
            self.target_attempts += 1
            text = self._bad_text

        return ModelResponse(
            text=text,
            input_tokens=50,
            output_tokens=25,
            model_name="simulated-model",
            provider="simulated",
            latency_ms=10.0,
        )


@pytest.mark.parametrize(
    ("stage", "bad_text"),
    [
        ("risk_scoring", "Sorry, I can't help with that."),
        ("intake", "{}"),
        (
            "risk_scoring",
            '{"risk_score": 150, "risk_tier": "EXTREME", "risk_factors": [], "reasoning": "x"}',
        ),
        ("risk_scoring", '{"risk_score": null, "risk_tier": "LOW", "reasoning": "x"}'),
        ("enrichment", "not-json"),
        ("recommendation", "{}"),
    ],
    ids=[
        "risk_non_json",
        "intake_missing_key",
        "risk_validation_error",
        "risk_type_error",
        "enrichment_non_json",
        "recommendation_missing_key",
    ],
)
def test_pipeline_bad_llm_response_escalates_instead_of_crashing(tmp_path, stage, bad_text):
    pipeline = UnderwritingPipeline(
        model=_BadResponseModel(target_stage=stage, bad_text=bad_text),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=SQLiteTraceStore(tmp_path / "traces.db"),
        retry_policy=_fast_retry_policy(max_retries=2),
    )

    decision = pipeline.run(SAMPLE_APPLICATIONS[0])

    assert decision.decision == "REFER_TO_UNDERWRITER"


def test_pipeline_bad_llm_response_retries_before_escalating(tmp_path):
    model = _BadResponseModel(target_stage="risk_scoring", bad_text="Sorry, I can't help.")
    pipeline = UnderwritingPipeline(
        model=model,
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=SQLiteTraceStore(tmp_path / "traces.db"),
        retry_policy=_fast_retry_policy(max_retries=2),
    )

    pipeline.run(SAMPLE_APPLICATIONS[0])

    assert model.target_attempts == 3


def test_pipeline_bad_llm_response_logs_failed_stage_trace(tmp_path):
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    pipeline = UnderwritingPipeline(
        model=_BadResponseModel(target_stage="risk_scoring", bad_text="Sorry, I can't help."),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=traces,
        retry_policy=_fast_retry_policy(max_retries=2),
    )
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    risk_trace = [t for t in traces.get_case_trace(app.case_id) if t.agent == "risk_scoring_agent"][
        0
    ]

    assert risk_trace.error is not None


def test_pipeline_escalation_records_dedicated_escalation_trace_step(tmp_path):
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    pipeline = UnderwritingPipeline(
        model=_TimeoutOnRiskModel(fail_risk_attempts=5),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=traces,
        retry_policy=_fast_retry_policy(max_retries=2),
    )
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    steps = [t.step for t in traces.get_case_trace(app.case_id)]

    assert steps[-1] == "escalation"


def test_pipeline_escalation_trace_records_final_refer_decision(tmp_path):
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    pipeline = UnderwritingPipeline(
        model=_TimeoutOnRiskModel(fail_risk_attempts=5),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=traces,
        retry_policy=_fast_retry_policy(max_retries=2),
    )
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    escalation = [t for t in traces.get_case_trace(app.case_id) if t.step == "escalation"][0]

    assert (escalation.output_payload or {}).get("decision") == "REFER_TO_UNDERWRITER"
