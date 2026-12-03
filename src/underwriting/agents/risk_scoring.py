import json

from underwriting.agents.json_utils import parse_llm_json
from underwriting.models.base import LLMModel
from underwriting.schemas import AgentResult, EnrichmentRecord, IntakeRecord, RiskAssessment

RISK_SCORING_SYSTEM_PROMPT = (
    "You are an auto insurance risk scoring actuary for instant checkout underwriting. "
    "Evaluate the intake and enrichment records holistically. "
    "Score 0-40 for clean low-risk drivers/vehicles, 41-74 for moderate/borderline risk, "
    "and 75-100 for severe/unacceptable risk (suspended license, DUI, salvage title, high claims). "
    "Return ONLY valid JSON with keys: "
    "risk_score (int 0-100), risk_tier (LOW|MEDIUM|HIGH|CRITICAL), "
    "risk_factors (list of short strings), reasoning (concise 1-2 sentence string)."
)


def risk_scoring_agent(
    intake: IntakeRecord,
    enrichment: EnrichmentRecord,
    model: LLMModel,
) -> AgentResult[RiskAssessment]:
    """Compute a 0-100 underwriting risk assessment from intake and enrichment via LLM."""
    payload = {
        "intake": intake.model_dump(),
        "enrichment": enrichment.model_dump(),
    }
    response = model.generate(RISK_SCORING_SYSTEM_PROMPT, json.dumps(payload, indent=2))
    extracted = parse_llm_json(response.text)

    assessment = RiskAssessment(
        case_id=intake.case_id,
        risk_score=int(extracted["risk_score"]),
        risk_tier=extracted["risk_tier"],
        risk_factors=[str(item) for item in extracted.get("risk_factors", [])],
        reasoning=str(extracted["reasoning"]),
    )
    return AgentResult(output=assessment, model_response=response)
