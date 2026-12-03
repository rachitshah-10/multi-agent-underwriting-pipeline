from dataclasses import dataclass

from underwriting.tracing import TraceEntry

REALTIME_CHECKOUT_SLA_MS = 10_000.0


@dataclass(frozen=True)
class CaseTraceSummary:
    """Aggregated latency, token, and cost metrics for a single underwriting case."""

    case_id: str
    total_duration_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_usd: float
    per_agent_duration_ms: dict[str, float]
    per_agent_cost_usd: dict[str, float]


@dataclass(frozen=True)
class SLAAssessment:
    """Real-time checkout SLA and overnight batch suitability evaluation."""

    case_id: str
    total_duration_ms: float
    realtime_sla_ms: float
    meets_realtime_sla: bool
    suitable_for_batch: bool
    estimated_cost_per_10k_cases_usd: float
    rationale: str


def summarize_case_trace(case_id: str, entries: list[TraceEntry]) -> CaseTraceSummary:
    """Aggregate per-agent and total latency, token usage, and USD cost from trace entries."""
    per_agent_duration: dict[str, float] = {}
    per_agent_cost: dict[str, float] = {}
    for entry in entries:
        per_agent_duration[entry.agent] = (
            per_agent_duration.get(entry.agent, 0.0) + entry.duration_ms
        )
        per_agent_cost[entry.agent] = per_agent_cost.get(entry.agent, 0.0) + entry.cost_usd

    return CaseTraceSummary(
        case_id=case_id,
        total_duration_ms=sum(e.duration_ms for e in entries),
        total_input_tokens=sum(e.input_tokens for e in entries),
        total_output_tokens=sum(e.output_tokens for e in entries),
        total_tokens=sum(e.total_tokens for e in entries),
        total_cost_usd=sum(e.cost_usd for e in entries),
        per_agent_duration_ms=per_agent_duration,
        per_agent_cost_usd=per_agent_cost,
    )


def analyze_sla_suitability(
    summary: CaseTraceSummary,
    realtime_sla_ms: float = REALTIME_CHECKOUT_SLA_MS,
) -> SLAAssessment:
    """Evaluate whether case latency and cost fit real-time checkout vs. overnight batch."""
    meets_realtime = summary.total_duration_ms <= realtime_sla_ms
    cost_10k = summary.total_cost_usd * 10_000.0
    if meets_realtime:
        rationale = (
            f"Total latency {summary.total_duration_ms:.0f}ms is within the "
            f"{realtime_sla_ms:.0f}ms embedded checkout SLA and suitable for both "
            "real-time point-of-sale quoting and overnight batch renewals."
        )
    else:
        rationale = (
            f"Total latency {summary.total_duration_ms:.0f}ms exceeds the "
            f"{realtime_sla_ms:.0f}ms embedded checkout SLA; suitable for overnight batch "
            "or async queued processing, not synchronous checkout."
        )
    return SLAAssessment(
        case_id=summary.case_id,
        total_duration_ms=summary.total_duration_ms,
        realtime_sla_ms=realtime_sla_ms,
        meets_realtime_sla=meets_realtime,
        suitable_for_batch=True,
        estimated_cost_per_10k_cases_usd=cost_10k,
        rationale=rationale,
    )
