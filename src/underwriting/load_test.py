import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from underwriting.bureau import MockBureauClient
from underwriting.models import SimulatedLatencyModel
from underwriting.pipeline import (
    TOPIC_ENRICHMENT_DONE,
    TOPIC_INTAKE_DONE,
    TOPIC_RISK_SCORED,
    UnderwritingPipeline,
)
from underwriting.queue import SQLiteMessageQueue
from underwriting.sample_cases import SAMPLE_APPLICATIONS
from underwriting.schemas import RawApplication
from underwriting.tracing import SQLiteTraceStore

EXPECTED_OUTCOMES = ("APPROVE", "DENY", "REFER_TO_UNDERWRITER")


@dataclass(frozen=True)
class LoadTestConfig:
    """Configuration parameters for an async concurrency load test."""

    total_requests: int = 500
    concurrency: int = 50
    simulated_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        """Validate positive request/concurrency counts and non-negative latency."""
        if self.total_requests < 1:
            raise ValueError("total_requests must be >= 1")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.simulated_latency_ms < 0.0:
            raise ValueError("simulated_latency_ms must be >= 0.0")


@dataclass(frozen=True)
class LoadTestReport:
    """Summary metrics produced by run_async_load_test."""

    total_requests: int
    succeeded: int
    failed: int
    context_bleed_count: int
    total_wall_ms: float
    throughput_rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_queue_depth: int
    decision_counts: dict[str, int]


def percentile(values: list[float], pct: float) -> float:
    """Return the nearest-rank percentile for a list of numeric durations."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def _build_load_model(simulated_latency_ms: float) -> SimulatedLatencyModel:
    """Build a deterministic multi-stage model adapter for high-concurrency load tests."""
    def _respond(system_prompt: str, user_prompt: str) -> str:
        """Route load-test prompts by stage and return deterministic JSON."""
        lower = system_prompt.lower()
        data = json.loads(user_prompt)

        if "intake specialist" in lower:
            return json.dumps(
                {
                    "intended_use": "commute",
                    "aftermarket_mods": False,
                    "unlisted_drivers_mentioned": False,
                    "missing_fields": [],
                    "intake_notes": "Parsed load-test checkout payload.",
                }
            )
        if "enrichment specialist" in lower:
            bureau = data["bureau"]
            discrepancy = bureau["title_brand"] != "clean" or bureau["at_fault_claims_3yr"] > 0
            return json.dumps(
                {
                    "material_discrepancy": discrepancy,
                    "discrepancy_details": ["Bureau discrepancy"] if discrepancy else [],
                    "enrichment_summary": "Bureau reconciliation complete.",
                }
            )
        if "risk scoring actuary" in lower:
            bureau = data["enrichment"]["bureau"]
            if bureau["license_status"] == "suspended" or bureau["dui_count_5yr"] >= 1:
                score, tier = 92, "CRITICAL"
            elif bureau["vehicle_value_usd"] > 75_000.0:
                score, tier = 58, "MEDIUM"
            else:
                score, tier = 24, "LOW"
            return json.dumps(
                {
                    "risk_score": score,
                    "risk_tier": tier,
                    "risk_factors": [f"score={score}"],
                    "reasoning": "Load-test risk evaluation.",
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
                "confidence": 0.93,
                "customer_message": f"Outcome: {decision}",
                "underwriter_notes": f"Finalized for risk score {risk_score}.",
            }
        )

    return SimulatedLatencyModel(responder=_respond, latency_ms=simulated_latency_ms)


def _generate_case(index: int) -> tuple[RawApplication, str]:
    """Create a unique checkout application and its expected decision outcome."""
    template_idx = index % len(SAMPLE_APPLICATIONS)
    template = SAMPLE_APPLICATIONS[template_idx]
    expected_decision = EXPECTED_OUTCOMES[template_idx]
    app = template.model_copy(
        update={
            "case_id": f"LOAD-{index + 1:05d}",
            "applicant_name": f"{template.applicant_name} #{index + 1}",
        }
    )
    return app, expected_decision


async def run_async_load_test(
    config: LoadTestConfig,
    db_dir: str | Path,
) -> LoadTestReport:
    """Run concurrent underwriting requests over SQLite WAL queue and verify zero context bleed."""
    base_dir = Path(db_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    queue = SQLiteMessageQueue(base_dir / "load_queue.db")
    traces = SQLiteTraceStore(base_dir / "load_traces.db")
    pipeline = UnderwritingPipeline(
        model=_build_load_model(config.simulated_latency_ms),
        bureau_client=MockBureauClient(),
        message_queue=queue,
        trace_store=traces,
    )

    semaphore = asyncio.Semaphore(config.concurrency)
    latencies_ms: list[float] = []
    decision_counts: dict[str, int] = {outcome: 0 for outcome in EXPECTED_OUTCOMES}
    succeeded = 0
    failed = 0
    context_bleed_count = 0
    max_queue_depth = 0

    async def _worker(idx: int) -> None:
        """Execute one checkout application under the concurrency semaphore."""
        nonlocal succeeded, failed, context_bleed_count, max_queue_depth
        app, expected_decision = _generate_case(idx)
        async with semaphore:
            req_start = time.perf_counter()
            try:
                decision = await asyncio.to_thread(pipeline.run, app)
                elapsed_ms = (time.perf_counter() - req_start) * 1000.0
                latencies_ms.append(elapsed_ms)
                succeeded += 1
                decision_counts[decision.decision] = decision_counts.get(decision.decision, 0) + 1
                # Any mismatch in case_id or expected decision signals cross-applicant bleed
                if decision.case_id != app.case_id or decision.decision != expected_decision:
                    context_bleed_count += 1
                current_depth = (
                    queue.depth(TOPIC_INTAKE_DONE)
                    + queue.depth(TOPIC_ENRICHMENT_DONE)
                    + queue.depth(TOPIC_RISK_SCORED)
                )
                if current_depth > max_queue_depth:
                    max_queue_depth = current_depth
            except Exception:
                failed += 1

    wall_start = time.perf_counter()
    await asyncio.gather(*(_worker(i) for i in range(config.total_requests)))
    wall_s = max(1e-6, time.perf_counter() - wall_start)

    return LoadTestReport(
        total_requests=config.total_requests,
        succeeded=succeeded,
        failed=failed,
        context_bleed_count=context_bleed_count,
        total_wall_ms=wall_s * 1000.0,
        throughput_rps=succeeded / wall_s,
        p50_ms=percentile(latencies_ms, 50.0),
        p95_ms=percentile(latencies_ms, 95.0),
        p99_ms=percentile(latencies_ms, 99.0),
        max_queue_depth=max_queue_depth,
        decision_counts=decision_counts,
    )
