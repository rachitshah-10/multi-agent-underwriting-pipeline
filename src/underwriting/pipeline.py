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
    ) -> None:
        """Inject model adapter, bureau client, persistent queue, trace store, and clock."""
        self._model = model
        self._bureau = bureau_client
        self._queue = message_queue
        self._traces = trace_store
        self._clock = clock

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
        """Execute all 4 stages via explicit queued message passing and full tracing."""
        self.run_intake_to_enrichment(raw_app)

        dequeued_enrichment = self._queue.dequeue(TOPIC_ENRICHMENT_DONE, case_id=raw_app.case_id)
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
        self._queue.enqueue(TOPIC_DECISION_READY, raw_app.case_id, decision.model_dump_json())
        return decision

    def _run_intake_stage(self, raw_app: RawApplication) -> IntakeRecord:
        """Run intake_agent and record its trace entry."""
        start = self._clock()
        result = intake_agent(raw_app, self._model)
        duration_ms = (self._clock() - start) * 1000.0
        self._record_trace(
            case_id=raw_app.case_id,
            step="intake",
            agent="intake_agent",
            input_payload=raw_app.model_dump(),
            output_payload=result.output.model_dump(),
            duration_ms=duration_ms,
            model_response=result.model_response,
            queue_depth=self._queue.depth(TOPIC_INTAKE_DONE),
        )
        return result.output

    def _run_enrichment_stage(self, intake: IntakeRecord) -> EnrichmentRecord:
        """Run enrichment_agent and record its trace entry."""
        start = self._clock()
        result = enrichment_agent(intake, self._bureau, self._model)
        duration_ms = (self._clock() - start) * 1000.0
        self._record_trace(
            case_id=intake.case_id,
            step="enrichment",
            agent="enrichment_agent",
            input_payload=intake.model_dump(),
            output_payload=result.output.model_dump(),
            duration_ms=duration_ms,
            model_response=result.model_response,
            queue_depth=self._queue.depth(TOPIC_ENRICHMENT_DONE),
        )
        return result.output

    def _run_risk_stage(self, intake: IntakeRecord, enrichment: EnrichmentRecord) -> RiskAssessment:
        """Run risk_scoring_agent and record its trace entry."""
        start = self._clock()
        result = risk_scoring_agent(intake, enrichment, self._model)
        duration_ms = (self._clock() - start) * 1000.0
        self._record_trace(
            case_id=intake.case_id,
            step="risk_scoring",
            agent="risk_scoring_agent",
            input_payload={"intake": intake.model_dump(), "enrichment": enrichment.model_dump()},
            output_payload=result.output.model_dump(),
            duration_ms=duration_ms,
            model_response=result.model_response,
            queue_depth=self._queue.depth(TOPIC_RISK_SCORED),
        )
        return result.output

    def _run_recommendation_stage(
        self,
        intake: IntakeRecord,
        enrichment: EnrichmentRecord,
        risk: RiskAssessment,
    ) -> UnderwritingDecision:
        """Run recommendation_agent and record its trace entry."""
        start = self._clock()
        result = recommendation_agent(intake, enrichment, risk, self._model)
        duration_ms = (self._clock() - start) * 1000.0
        self._record_trace(
            case_id=intake.case_id,
            step="recommendation",
            agent="recommendation_agent",
            input_payload={
                "intake": intake.model_dump(),
                "enrichment": enrichment.model_dump(),
                "risk": risk.model_dump(),
            },
            output_payload=result.output.model_dump(),
            duration_ms=duration_ms,
            model_response=result.model_response,
            queue_depth=self._queue.depth(TOPIC_DECISION_READY),
        )
        return result.output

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
