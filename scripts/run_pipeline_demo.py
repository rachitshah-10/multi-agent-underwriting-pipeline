"""Run all 3 embedded auto checkout mock applications and print full traces & SLA analysis."""

import json
import sys
from pathlib import Path

from underwriting.analytics import analyze_sla_suitability, summarize_case_trace
from underwriting.bureau import MockBureauClient
from underwriting.models import AnthropicFoundryModel
from underwriting.pipeline import UnderwritingPipeline
from underwriting.queue import SQLiteMessageQueue
from underwriting.sample_cases import SAMPLE_APPLICATIONS
from underwriting.tracing import SQLiteTraceStore


def main() -> None:
    """Execute the 3 sample applications against Azure Foundry and print traces + SLA report."""
    db_dir = Path("traces")
    db_dir.mkdir(exist_ok=True)
    queue_db = db_dir / "demo_queue.db"
    trace_db = db_dir / "demo_traces.db"
    # Fresh DB per demo run so screenshots show exact 3-case output cleanly
    for path in (queue_db, trace_db):
        if path.exists():
            path.unlink()

    queue = SQLiteMessageQueue(queue_db)
    traces = SQLiteTraceStore(trace_db)
    model = AnthropicFoundryModel.from_env(effort="low")
    pipeline = UnderwritingPipeline(
        model=model,
        bureau_client=MockBureauClient(),
        message_queue=queue,
        trace_store=traces,
    )

    print("=== MULTI-AGENT EMBEDDED AUTO UNDERWRITING PIPELINE (LIVE AZURE FOUNDRY) ===\n")
    for app in SAMPLE_APPLICATIONS:
        decision = pipeline.run(app)
        case_traces = traces.get_case_trace(app.case_id)
        summary = summarize_case_trace(app.case_id, case_traces)
        sla = analyze_sla_suitability(summary)

        print(f"--- CASE: {app.case_id} ({app.applicant_name}) -> {decision.decision} ---")
        for step in case_traces:
            tok_info = f"in={step.input_tokens}, out={step.output_tokens}"
            print(
                f"  [{step.timestamp}] {step.agent:<22} | "
                f"{step.duration_ms:7.1f} ms | "
                f"tokens={step.total_tokens:4d} ({tok_info}) | "
                f"cost=${step.cost_usd:.6f}"
            )
            print(f"    INPUT : {json.dumps(step.input_payload)}")
            print(f"    OUTPUT: {json.dumps(step.output_payload)}")
        print(
            f"  TOTAL: {summary.total_duration_ms:.1f} ms | "
            f"tokens={summary.total_tokens} | cost=${summary.total_cost_usd:.6f} | "
            f"realtime_sla(<10s)={sla.meets_realtime_sla}"
        )
        print(f"  DECISION JSON: {json.dumps(decision.model_dump())}\n")
        print(f"  SLA ANALYSIS: {sla.rationale}")
        print(f"  EST COST @ 10,000 CASES/MO: ${sla.estimated_cost_per_10k_cases_usd:.2f}\n")


if __name__ == "__main__":
    sys.exit(main())
