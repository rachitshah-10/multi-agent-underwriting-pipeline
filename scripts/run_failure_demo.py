"""Demonstrate Part 5 failure simulation: retry with exponential backoff, then escalate."""

import json
import sys
import time
from pathlib import Path

from underwriting.bureau import MockBureauClient
from underwriting.models import ModelResponse
from underwriting.pipeline import UnderwritingPipeline
from underwriting.queue import SQLiteMessageQueue
from underwriting.resilience import RetryPolicy
from underwriting.sample_cases import SAMPLE_APPLICATIONS
from underwriting.tracing import SQLiteTraceStore


class _FaultInjectingModel:
    """Deterministic model wrapper that injects TimeoutError during risk scoring."""

    def __init__(self, fail_risk_attempts: int) -> None:
        """Configure how many risk_scoring calls raise TimeoutError."""
        self._fail_remaining = fail_risk_attempts
        self.risk_attempts = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        """Simulate stage responses and inject TimeoutError into risk_scoring_agent."""
        lower = system_prompt.lower()
        if "intake specialist" in lower:
            text = json.dumps(
                {
                    "intended_use": "commute",
                    "aftermarket_mods": False,
                    "unlisted_drivers_mentioned": False,
                    "missing_fields": [],
                    "intake_notes": "Clean commuter submission.",
                }
            )
        elif "enrichment specialist" in lower:
            text = json.dumps(
                {
                    "material_discrepancy": False,
                    "discrepancy_details": [],
                    "enrichment_summary": "Bureau records match intake.",
                }
            )
        elif "risk scoring actuary" in lower:
            self.risk_attempts += 1
            if self._fail_remaining > 0:
                self._fail_remaining -= 1
                print(
                    f"  [FAULT INJECTED] risk_scoring_agent attempt #{self.risk_attempts} "
                    "raised TimeoutError!"
                )
                raise TimeoutError("Simulated upstream risk scoring timeout (504)")
            text = json.dumps(
                {
                    "risk_score": 22,
                    "risk_tier": "LOW",
                    "risk_factors": ["Clean driving record"],
                    "reasoning": "Low risk commuter.",
                }
            )
        else:
            text = json.dumps(
                {
                    "decision": "APPROVE",
                    "confidence": 0.96,
                    "customer_message": "Your coverage is approved for instant checkout.",
                    "underwriter_notes": "Recovered after transient retry; clean risk profile.",
                }
            )
        return ModelResponse(
            text=text,
            input_tokens=60,
            output_tokens=30,
            model_name="simulated-model",
            provider="simulated",
            latency_ms=15.0,
        )


def _logging_sleeper(seconds: float) -> None:
    """Print backoff delay and sleep briefly so terminal output shows exponential backoff."""
    print(f"  [RETRY BACKOFF] Waiting {seconds:.2f}s before next retry...")
    time.sleep(seconds)


def main() -> None:
    """Run both persistent-timeout escalation and transient-timeout recovery demos."""
    db_dir = Path("traces")
    db_dir.mkdir(exist_ok=True)
    queue_db = db_dir / "failure_queue.db"
    trace_db = db_dir / "failure_traces.db"
    for path in (queue_db, trace_db):
        if path.exists():
            path.unlink()

    queue = SQLiteMessageQueue(queue_db)
    traces = SQLiteTraceStore(trace_db)
    retry_policy = RetryPolicy(max_retries=2, base_backoff_s=0.25, sleeper=_logging_sleeper)

    print("=== PART 5A: PERSISTENT TIMEOUT -> RETRY WITH BACKOFF -> ESCALATE ===")
    fail_app = SAMPLE_APPLICATIONS[0].model_copy(update={"case_id": "APP-FAIL-TIMEOUT-001"})
    pipeline_fail = UnderwritingPipeline(
        model=_FaultInjectingModel(fail_risk_attempts=5),
        bureau_client=MockBureauClient(),
        message_queue=queue,
        trace_store=traces,
        retry_policy=retry_policy,
    )
    decision_fail = pipeline_fail.run(fail_app)
    print(f"  FINAL DECISION: {decision_fail.decision}")
    print(f"  UNDERWRITER NOTES: {decision_fail.underwriter_notes}")
    for step in traces.get_case_trace(fail_app.case_id):
        print(
            f"  TRACE: {step.agent:<22} | retries={step.retries} | "
            f"error={step.error} | duration={step.duration_ms:.1f}ms"
        )

    print("\n=== PART 5B: TRANSIENT TIMEOUT -> RETRY -> RECOVER ===")
    recover_app = SAMPLE_APPLICATIONS[0].model_copy(update={"case_id": "APP-RECOVER-002"})
    pipeline_recover = UnderwritingPipeline(
        model=_FaultInjectingModel(fail_risk_attempts=1),
        bureau_client=MockBureauClient(),
        message_queue=queue,
        trace_store=traces,
        retry_policy=retry_policy,
    )
    decision_recover = pipeline_recover.run(recover_app)
    print(f"  FINAL DECISION: {decision_recover.decision}")
    for step in traces.get_case_trace(recover_app.case_id):
        print(
            f"  TRACE: {step.agent:<22} | retries={step.retries} | "
            f"error={step.error} | duration={step.duration_ms:.1f}ms"
        )


if __name__ == "__main__":
    sys.exit(main())
