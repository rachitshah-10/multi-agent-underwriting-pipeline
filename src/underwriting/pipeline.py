import json
import time
from collections.abc import Callable
from datetime import UTC, datetime

from underwriting.agents import (
    enrichment_agent,
    intake_agent,
    recommendation_agent,
    risk_scoring_agent,
)
from underwriting.bureau import BureauClient
from underwriting.models.base import LLMModel
from underwriting.models.pricing import calculate_cost_usd
from underwriting.queue import MessageQueue
from underwriting.resilience import (
    STAGE_RETRIABLE_ERRORS,
    RetryPolicy,
    StageExecutionError,
    execute_with_retry,
)
from underwriting.schemas import (
    EnrichmentRecord,
    IntakeRecord,
    RawApplication,
    RiskAssessment,
    UnderwritingDecision,
)
from underwriting.tracing import TraceEntry, TraceStore

TOPIC_INTAKE_DONE = "intake_done"
TOPIC_ENRICHMENT_DONE = "enrichment_done"
TOPIC_RISK_SCORED = "risk_scored"
TOPIC_DECISION_READY = "decision_ready"


class UnderwritingPipeline:
    """Orchestrates the 4 underwriting agents via immutable explicit message passing."""

    def __init__(
        self,
        model: LLMModel,
        bureau_client: BureauClient,
        message_queue: MessageQueue,
        trace_store: TraceStore,
        clock: Callable[[], float] = time.perf_counter,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        """Inject model adapter, bureau client, persistent queue, trace store, and retry policy."""
        self._model = model
        self._bureau = bureau_client
        self._queue = message_queue
        self._traces = trace_store
        self._clock = clock
        self._retry_policy = retry_policy or RetryPolicy()

    def run_intake_to_enrichment(self, raw_app: RawApplication) -> EnrichmentRecord:
        """Execute Stage 1 -> Queue -> Stage 2 handoff with structured tracing."""
        intake = self._run_intake_stage(raw_app)
        self._queue.enqueue(TOPIC_INTAKE_DONE, raw_app.case_id, intake.model_dump_json())

        dequeued_intake = self._queue.dequeue(TOPIC_INTAKE_DONE, case_id=raw_app.case_id)
        if dequeued_intake is None:
            raise RuntimeError(f"Missing queued intake message for {raw_app.case_id}")
        intake_msg = IntakeRecord.model_validate_json(dequeued_intake.payload_json)

        enrichment = self._run_enrichment_stage(intake_msg)
        envelope = {
            "intake": intake_msg.model_dump(),
            "enrichment": enrichment.model_dump(),
        }
        self._queue.enqueue(TOPIC_ENRICHMENT_DONE, raw_app.case_id, json.dumps(envelope))
        return enrichment

    def run(self, raw_app: RawApplication) -> UnderwritingDecision:
        """Execute all 4 stages via queued message passing with retry-then-escalate handling."""
        # Idempotency guard: return finalized decision for duplicate case_id without side effects
        existing = self._find_existing_decision(raw_app.case_id)
        if existing is not None:
            return existing

        try:
            self.run_intake_to_enrichment(raw_app)

            dequeued_enrichment = self._queue.dequeue(
                TOPIC_ENRICHMENT_DONE, case_id=raw_app.case_id
            )
            if dequeued_enrichment is None:
                raise RuntimeError(f"Missing queued enrichment message for {raw_app.case_id}")
            enrichment_envelope = json.loads(dequeued_enrichment.payload_json)
            intake_msg = IntakeRecord.model_validate(enrichment_envelope["intake"])
            enrichment_msg = EnrichmentRecord.model_validate(enrichment_envelope["enrichment"])

            risk = self._run_risk_stage(intake_msg, enrichment_msg)
            risk_envelope = {
                "intake": intake_msg.model_dump(),
                "enrichment": enrichment_msg.model_dump(),
                "risk": risk.model_dump(),
            }
            self._queue.enqueue(TOPIC_RISK_SCORED, raw_app.case_id, json.dumps(risk_envelope))

            dequeued_risk = self._queue.dequeue(TOPIC_RISK_SCORED, case_id=raw_app.case_id)
            if dequeued_risk is None:
                raise RuntimeError(f"Missing queued risk message for {raw_app.case_id}")
            final_envelope = json.loads(dequeued_risk.payload_json)
            risk_msg = RiskAssessment.model_validate(final_envelope["risk"])

            decision = self._run_recommendation_stage(intake_msg, enrichment_msg, risk_msg)
        except StageExecutionError as exc:
            # Deterministic escalation: never crash and never silently approve/deny after failure
            decision = UnderwritingDecision(
                case_id=raw_app.case_id,
                decision="REFER_TO_UNDERWRITER",
                confidence=0.0,
                customer_message=(
                    "We could not complete your instant quote right now. "
                    "A specialist underwriter has been notified and will follow up shortly."
                ),
                underwriter_notes=(
                    f"Escalated after {exc.agent} failed following {exc.retries} retries: "
                    f"{exc.cause}"
                ),
                policy_overrides=[
                    f"Escalated to REFER_TO_UNDERWRITER due to {exc.agent} failure: {exc.cause}"
                ],
            )
            self._record_trace(
                case_id=raw_app.case_id,
                step="escalation",
                agent="escalation_handler",
                input_payload={
                    "failed_step": exc.step,
                    "failed_agent": exc.agent,
                    "retries": exc.retries,
                    "cause": str(exc.cause),
                },
                output_payload=decision.model_dump(),
                duration_ms=0.0,
                model_response=None,
                queue_depth=self._queue.depth(TOPIC_DECISION_READY),
                retries=exc.retries,
                error=str(exc.cause),
            )
        self._queue.enqueue(TOPIC_DECISION_READY, raw_app.case_id, decision.model_dump_json())
        return decision

    def _find_existing_decision(self, case_id: str) -> UnderwritingDecision | None:
        """Return an already-finalized decision for case_id if present in the message queue."""
        for message in self._queue.all_messages(case_id):
            if message.topic == TOPIC_DECISION_READY:
                return UnderwritingDecision.model_validate_json(message.payload_json)
        return None

    def _run_stage(
        self,
        *,
        case_id: str,
        step: str,
        agent: str,
        topic: str,
        input_payload: dict,
        call: Callable,
    ):
        """Execute a single agent stage with retry tracking and guaranteed trace logging."""
        start = self._clock()
        try:
            result, retries = execute_with_retry(
                step,
                agent,
                call,
                self._retry_policy,
                retriable_errors=STAGE_RETRIABLE_ERRORS,
            )
        except StageExecutionError as exc:
            duration_ms = (self._clock() - start) * 1000.0
            self._record_trace(
                case_id=case_id,
                step=step,
                agent=agent,
                input_payload=input_payload,
                output_payload=None,
                duration_ms=duration_ms,
                model_response=None,
                queue_depth=self._queue.depth(topic),
                retries=exc.retries,
                error=str(exc.cause),
            )
            raise

        duration_ms = (self._clock() - start) * 1000.0
        self._record_trace(
            case_id=case_id,
            step=step,
            agent=agent,
            input_payload=input_payload,
            output_payload=result.output.model_dump(),
            duration_ms=duration_ms,
            model_response=result.model_response,
            queue_depth=self._queue.depth(topic),
            retries=retries,
        )
        return result.output

    def _run_intake_stage(self, raw_app: RawApplication) -> IntakeRecord:
        """Run intake_agent with retry and trace recording."""
        return self._run_stage(
            case_id=raw_app.case_id,
            step="intake",
            agent="intake_agent",
            topic=TOPIC_INTAKE_DONE,
            input_payload=raw_app.model_dump(),
            call=lambda: intake_agent(raw_app, self._model),
        )

    def _run_enrichment_stage(self, intake: IntakeRecord) -> EnrichmentRecord:
        """Run enrichment_agent with retry and trace recording."""
        return self._run_stage(
            case_id=intake.case_id,
            step="enrichment",
            agent="enrichment_agent",
            topic=TOPIC_ENRICHMENT_DONE,
            input_payload=intake.model_dump(),
            call=lambda: enrichment_agent(intake, self._bureau, self._model),
        )

    def _run_risk_stage(self, intake: IntakeRecord, enrichment: EnrichmentRecord) -> RiskAssessment:
        """Run risk_scoring_agent with retry and trace recording."""
        return self._run_stage(
            case_id=intake.case_id,
            step="risk_scoring",
            agent="risk_scoring_agent",
            topic=TOPIC_RISK_SCORED,
            input_payload={"intake": intake.model_dump(), "enrichment": enrichment.model_dump()},
            call=lambda: risk_scoring_agent(intake, enrichment, self._model),
        )

    def _run_recommendation_stage(
        self,
        intake: IntakeRecord,
        enrichment: EnrichmentRecord,
        risk: RiskAssessment,
    ) -> UnderwritingDecision:
        """Run recommendation_agent with retry and trace recording."""
        return self._run_stage(
            case_id=intake.case_id,
            step="recommendation",
            agent="recommendation_agent",
            topic=TOPIC_DECISION_READY,
            input_payload={
                "intake": intake.model_dump(),
                "enrichment": enrichment.model_dump(),
                "risk": risk.model_dump(),
            },
            call=lambda: recommendation_agent(intake, enrichment, risk, self._model),
        )

    def _record_trace(
        self,
        *,
        case_id: str,
        step: str,
        agent: str,
        input_payload: dict,
        output_payload: dict | None,
        duration_ms: float,
        model_response,
        queue_depth: int,
        retries: int = 0,
        error: str | None = None,
    ) -> None:
        """Build and persist a structured TraceEntry with token and USD cost metrics."""
        in_tok = model_response.input_tokens if model_response else 0
        out_tok = model_response.output_tokens if model_response else 0
        model_name = model_response.model_name if model_response else "none"
        entry = TraceEntry(
            case_id=case_id,
            step=step,
            agent=agent,
            input_payload=input_payload,
            output_payload=output_payload,
            duration_ms=duration_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cost_usd=calculate_cost_usd(model_name, in_tok, out_tok),
            retries=retries,
            error=error,
            queue_depth=queue_depth,
            timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        self._traces.record(entry)
