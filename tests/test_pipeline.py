import json
import os

import pytest

from underwriting.analytics import analyze_sla_suitability, summarize_case_trace
from underwriting.bureau import MockBureauClient
from underwriting.models import AnthropicFoundryModel, SimulatedLatencyModel
from underwriting.pipeline import UnderwritingPipeline
from underwriting.queue import SQLiteMessageQueue
from underwriting.sample_cases import SAMPLE_APPLICATIONS
from underwriting.tracing import SQLiteTraceStore, TraceEntry


def _make_routing_model() -> SimulatedLatencyModel:
    """Create a deterministic multi-stage fake model routing responses by system prompt."""
    def _respond(system_prompt: str, user_prompt: str) -> str:
        prompt_lower = system_prompt.lower()
        data = json.loads(user_prompt)

        if "intake specialist" in prompt_lower:
            listing = data.get("vehicle_listing_text", "").lower()
            usage = data.get("buyer_usage_statement", "").lower()
            return json.dumps(
                {
                    "intended_use": "rideshare" if "uber" in usage else "commute",
                    "aftermarket_mods": "turbo" in listing or "lift" in listing,
                    "unlisted_drivers_mentioned": "son" in usage or "roommate" in usage,
                    "missing_fields": [],
                    "intake_notes": "Parsed checkout submission.",
                }
            )

        if "enrichment specialist" in prompt_lower:
            bureau = data["bureau"]
            discrepancy = bureau["title_brand"] != "clean" or bureau["at_fault_claims_3yr"] > 0
            return json.dumps(
                {
                    "material_discrepancy": discrepancy,
                    "discrepancy_details": ["Bureau history discrepancy"] if discrepancy else [],
                    "enrichment_summary": "Reconciled bureau records with intake.",
                }
            )

        if "risk scoring actuary" in prompt_lower:
            bureau = data["enrichment"]["bureau"]
            if bureau["license_status"] == "suspended" or bureau["dui_count_5yr"] >= 1:
                score, tier = 92, "CRITICAL"
            elif bureau["vehicle_value_usd"] > 75_000:
                score, tier = 58, "MEDIUM"
            else:
                score, tier = 24, "LOW"
            return json.dumps(
                {
                    "risk_score": score,
                    "risk_tier": tier,
                    "risk_factors": [f"score={score}"],
                    "reasoning": "Evaluated driver and vehicle risk.",
                }
            )

        risk_score = data["risk"]["risk_score"]
        decision = (
            "DENY"
            if risk_score >= 75
            else ("REFER_TO_UNDERWRITER" if risk_score > 40 else "APPROVE")
        )
        return json.dumps(
            {
                "decision": decision,
                "confidence": 0.91,
                "customer_message": f"Outcome: {decision}",
                "underwriter_notes": f"Finalized based on risk score {risk_score}.",
            }
        )

    return SimulatedLatencyModel(responder=_respond, latency_ms=0.0, sleeper=lambda _: None)


def _make_pipeline(tmp_path) -> tuple[UnderwritingPipeline, SQLiteMessageQueue, SQLiteTraceStore]:
    """Build an isolated UnderwritingPipeline backed by temp SQLite databases."""
    queue = SQLiteMessageQueue(tmp_path / "queue.db")
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    pipeline = UnderwritingPipeline(
        model=_make_routing_model(),
        bureau_client=MockBureauClient(),
        message_queue=queue,
        trace_store=traces,
    )
    return pipeline, queue, traces


def _trace_with_duration(duration_ms: float) -> list[TraceEntry]:
    """Build a single-entry trace list with exact duration for SLA boundary tests."""
    return [
        TraceEntry(
            case_id="CASE-SLA",
            step="intake",
            agent="intake_agent",
            input_payload={},
            output_payload={},
            duration_ms=duration_ms,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            cost_usd=0.001,
            retries=0,
            error=None,
            queue_depth=0,
            timestamp="2026-12-03T17:00:00Z",
        )
    ]


# ---------- UnderwritingPipeline: staged 2-agent handoff ----------


def test_pipeline_two_agent_handoff_returns_enrichment_for_case(tmp_path):
    pipeline, _, _ = _make_pipeline(tmp_path)

    enrichment = pipeline.run_intake_to_enrichment(SAMPLE_APPLICATIONS[0])

    assert enrichment.case_id == SAMPLE_APPLICATIONS[0].case_id


def test_pipeline_two_agent_handoff_records_two_trace_steps(tmp_path):
    pipeline, _, traces = _make_pipeline(tmp_path)

    pipeline.run_intake_to_enrichment(SAMPLE_APPLICATIONS[0])

    assert [t.agent for t in traces.get_case_trace(SAMPLE_APPLICATIONS[0].case_id)] == [
        "intake_agent",
        "enrichment_agent",
    ]


# ---------- UnderwritingPipeline: full 4-agent pipeline ----------


def test_pipeline_approves_clean_checkout_application(tmp_path):
    pipeline, _, _ = _make_pipeline(tmp_path)

    decision = pipeline.run(SAMPLE_APPLICATIONS[0])

    assert decision.decision == "APPROVE"


def test_pipeline_denies_high_risk_suspended_salvage_application(tmp_path):
    pipeline, _, _ = _make_pipeline(tmp_path)

    decision = pipeline.run(SAMPLE_APPLICATIONS[1])

    assert decision.decision == "DENY"


def test_pipeline_refers_high_value_discrepancy_application(tmp_path):
    pipeline, _, _ = _make_pipeline(tmp_path)

    decision = pipeline.run(SAMPLE_APPLICATIONS[2])

    assert decision.decision == "REFER_TO_UNDERWRITER"


def test_pipeline_logs_all_four_agents_in_order(tmp_path):
    pipeline, _, traces = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)

    assert [t.agent for t in traces.get_case_trace(app.case_id)] == [
        "intake_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "recommendation_agent",
    ]


def test_pipeline_persists_four_immutable_queue_messages_per_case(tmp_path):
    pipeline, queue, _ = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)

    assert [m.topic for m in queue.all_messages(app.case_id)] == [
        "intake_done",
        "enrichment_done",
        "risk_scored",
        "decision_ready",
    ]


class _ExplodingModel:
    def generate(self, system_prompt: str, user_prompt: str):
        """Fail immediately if a repeat case_id invokes any LLM."""
        raise AssertionError("LLM must not be called for an already-finalized case_id")


def test_pipeline_repeat_case_id_returns_prior_decision_without_calling_model(tmp_path):
    pipeline, queue, traces = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]
    first_decision = pipeline.run(app)
    replay_pipeline = UnderwritingPipeline(
        model=_ExplodingModel(),
        bureau_client=MockBureauClient(),
        message_queue=queue,
        trace_store=traces,
    )

    second_decision = replay_pipeline.run(app)

    assert second_decision == first_decision


def test_pipeline_repeat_case_id_does_not_duplicate_queue_messages(tmp_path):
    pipeline, queue, _ = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]
    pipeline.run(app)

    pipeline.run(app)

    assert len(queue.all_messages(app.case_id)) == 4


# ---------- UnderwritingPipeline: trace content verification ----------


def _make_billed_pipeline(tmp_path, clock=None):
    """Build a pipeline using claude-sonnet-5-5 model naming so USD cost is non-zero."""
    base_model = _make_routing_model()
    billed_model = SimulatedLatencyModel(
        responder=base_model._responder,
        latency_ms=0.0,
        model_name="claude-sonnet-5-5",
        sleeper=lambda _: None,
    )
    queue = SQLiteMessageQueue(tmp_path / "queue.db")
    traces = SQLiteTraceStore(tmp_path / "traces.db")
    kwargs = {"clock": clock} if clock is not None else {}
    pipeline = UnderwritingPipeline(
        model=billed_model,
        bureau_client=MockBureauClient(),
        message_queue=queue,
        trace_store=traces,
        **kwargs,
    )
    return pipeline, traces


def test_pipeline_trace_records_positive_input_tokens_per_stage(tmp_path):
    pipeline, _, traces = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    entries = traces.get_case_trace(app.case_id)

    assert all(entry.input_tokens > 0 for entry in entries)


def test_pipeline_trace_records_positive_output_tokens_per_stage(tmp_path):
    pipeline, _, traces = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    entries = traces.get_case_trace(app.case_id)

    assert all(entry.output_tokens > 0 for entry in entries)


def test_pipeline_trace_records_total_tokens_matching_input_plus_output(tmp_path):
    pipeline, _, traces = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    entries = traces.get_case_trace(app.case_id)

    assert all(entry.total_tokens == entry.input_tokens + entry.output_tokens for entry in entries)


def test_pipeline_trace_records_non_empty_input_payload_for_every_stage(tmp_path):
    pipeline, _, traces = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    entries = traces.get_case_trace(app.case_id)

    assert all(bool(entry.input_payload) for entry in entries)


def test_pipeline_trace_records_non_empty_output_payload_for_every_stage(tmp_path):
    pipeline, _, traces = _make_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    entries = traces.get_case_trace(app.case_id)

    assert [
        (entry.output_payload or {}).get("case_id") for entry in entries
    ] == [app.case_id] * 4


def test_pipeline_trace_records_duration_ms_from_injected_clock(tmp_path):
    ticks = iter([1.0, 1.2, 2.0, 2.3, 3.0, 3.4, 4.0, 4.5])
    pipeline, traces = _make_billed_pipeline(tmp_path, clock=lambda: next(ticks))
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    durations = [entry.duration_ms for entry in traces.get_case_trace(app.case_id)]

    assert durations == pytest.approx([200.0, 300.0, 400.0, 500.0])


def test_pipeline_trace_records_positive_cost_usd_for_billed_model(tmp_path):
    pipeline, traces = _make_billed_pipeline(tmp_path)
    app = SAMPLE_APPLICATIONS[0]

    pipeline.run(app)
    entries = traces.get_case_trace(app.case_id)

    assert all(entry.cost_usd > 0.0 for entry in entries)


# ---------- analytics: cost & latency SLA boundaries ----------


def test_summarize_case_trace_sums_total_tokens():
    entries = _trace_with_duration(2500.0) + _trace_with_duration(2500.0)

    summary = summarize_case_trace("CASE-SLA", entries)

    assert summary.total_tokens == 300


def test_analyze_sla_suitability_exact_10000ms_meets_realtime_sla():
    summary = summarize_case_trace("CASE-SLA", _trace_with_duration(10_000.0))

    assessment = analyze_sla_suitability(summary, realtime_sla_ms=10_000.0)

    assert assessment.meets_realtime_sla is True


def test_analyze_sla_suitability_10000_01ms_breaches_realtime_sla():
    summary = summarize_case_trace("CASE-SLA", _trace_with_duration(10_000.01))

    assessment = analyze_sla_suitability(summary, realtime_sla_ms=10_000.0)

    assert assessment.meets_realtime_sla is False


# ---------- sample_cases data guard ----------


def test_sample_applications_contains_at_least_three_unique_cases():
    assert len({app.case_id for app in SAMPLE_APPLICATIONS}) >= 3


# ---------- real dependency (slow) ----------


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.skipif(
    not (os.environ.get("AZURE_FOUNDRY_API_KEY") or os.environ.get("FOUNDRY_API_KEY_SONNET_5.5")),
    reason="Azure Foundry API key not set",
)
def test_real_pipeline_runs_clean_application_end_to_end(tmp_path):
    pipeline = UnderwritingPipeline(
        model=AnthropicFoundryModel.from_env(),
        bureau_client=MockBureauClient(),
        message_queue=SQLiteMessageQueue(tmp_path / "queue.db"),
        trace_store=SQLiteTraceStore(tmp_path / "traces.db"),
    )

    decision = pipeline.run(SAMPLE_APPLICATIONS[0])

    assert decision.decision == "APPROVE"
