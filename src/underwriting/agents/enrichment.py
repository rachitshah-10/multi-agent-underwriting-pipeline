import json

from underwriting.agents.json_utils import parse_llm_json
from underwriting.bureau import BureauClient
from underwriting.models.base import LLMModel
from underwriting.schemas import AgentResult, EnrichmentRecord, IntakeRecord

ENRICHMENT_SYSTEM_PROMPT = (
    "You are an auto underwriting data enrichment specialist. "
    "Compare the applicant's intake record against external VIN, MVR, and prior-claims records. "
    "Flag material discrepancies (e.g., undisclosed accidents, salvage title, suspended license, "
    "or high-value mismatch). Return ONLY valid JSON with keys: "
    "material_discrepancy (bool), discrepancy_details (list of short strings), "
    "enrichment_summary (concise 1-2 sentence string)."
)


def enrichment_agent(
    intake: IntakeRecord,
    bureau_client: BureauClient,
    model: LLMModel,
) -> AgentResult[EnrichmentRecord]:
    """Fetch external bureau records and reconcile them against intake via LLM reasoning."""
    bureau = bureau_client.lookup(intake.vin, intake.driver_license_id)
    payload = {
        "intake": intake.model_dump(),
        "bureau": bureau.model_dump(),
    }
    response = model.generate(ENRICHMENT_SYSTEM_PROMPT, json.dumps(payload, indent=2))
    extracted = parse_llm_json(response.text)

    record = EnrichmentRecord(
        case_id=intake.case_id,
        bureau=bureau,
        material_discrepancy=bool(extracted["material_discrepancy"]),
        discrepancy_details=[str(item) for item in extracted.get("discrepancy_details", [])],
        enrichment_summary=str(extracted["enrichment_summary"]),
    )
    return AgentResult(output=record, model_response=response)
