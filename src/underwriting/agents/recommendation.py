import json

from underwriting.agents.json_utils import parse_llm_json
from underwriting.models.base import LLMModel
from underwriting.policy import enforce_underwriting_policy
from underwriting.schemas import (
    AgentResult,
    EnrichmentRecord,
    IntakeRecord,
    RiskAssessment,
    UnderwritingDecision,
)

RECOMMENDATION_SYSTEM_PROMPT = (
    "You are a senior auto insurance underwriter making a point-of-sale checkout decision. "
    "Policy thresholds: APPROVE if risk_score <= 40 with no flags; REFER_TO_UNDERWRITER if "
    "41 <= risk_score <= 74, vehicle_value > $75,000, or material discrepancy; "
    "DENY if risk_score >= 75, suspended license, DUI >= 1, or salvage title. "
    "Return ONLY valid JSON with keys: "
    "decision (APPROVE|DENY|REFER_TO_UNDERWRITER), confidence (float 0.0-1.0), "
    "customer_message (short checkout message), underwriter_notes (concise rationale)."
)


def recommendation_agent(
    intake: IntakeRecord,
    enrichment: EnrichmentRecord,
    risk: RiskAssessment,
    model: LLMModel,
) -> AgentResult[UnderwritingDecision]:
    """Generate a final recommendation via LLM and gate it with deterministic policy rules."""
    payload = {
        "intake": intake.model_dump(),
        "enrichment": enrichment.model_dump(),
        "risk": risk.model_dump(),
    }
    response = model.generate(RECOMMENDATION_SYSTEM_PROMPT, json.dumps(payload, indent=2))
    extracted = parse_llm_json(response.text)

    candidate = UnderwritingDecision(
        case_id=intake.case_id,
        decision=extracted["decision"],
        confidence=float(extracted["confidence"]),
        customer_message=str(extracted["customer_message"]),
        underwriter_notes=str(extracted["underwriter_notes"]),
        policy_overrides=[],
    )
    # Deterministic write-boundary guardrail ensures untrusted LLM output cannot break policy
    enforced = enforce_underwriting_policy(intake, enrichment, risk, candidate)
    return AgentResult(output=enforced, model_response=response)
