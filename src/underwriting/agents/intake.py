import json

from underwriting.agents.json_utils import parse_llm_json
from underwriting.models.base import LLMModel
from underwriting.schemas import AgentResult, IntakeRecord, RawApplication

INTAKE_SYSTEM_PROMPT = (
    "You are an auto insurance intake specialist for point-of-sale checkout. "
    "Analyze the structured checkout fields, vehicle listing text, and buyer usage statement. "
    "Return ONLY valid JSON with keys: "
    "intended_use (string: personal|commute|rideshare|delivery|business), "
    "aftermarket_mods (bool), unlisted_drivers_mentioned (bool), "
    "missing_fields (list of strings), intake_notes (concise 1-sentence string)."
)


def intake_agent(raw_app: RawApplication, model: LLMModel) -> AgentResult[IntakeRecord]:
    """Extract underwriting signals from raw checkout submission via LLM reasoning."""
    user_prompt = json.dumps(raw_app.model_dump(), indent=2)
    response = model.generate(INTAKE_SYSTEM_PROMPT, user_prompt)
    extracted = parse_llm_json(response.text)

    record = IntakeRecord(
        case_id=raw_app.case_id,
        applicant_name=raw_app.applicant_name,
        applicant_age=raw_app.applicant_age,
        driver_license_id=raw_app.driver_license_id,
        state=raw_app.state,
        vin=raw_app.vin,
        vehicle_year=raw_app.vehicle_year,
        vehicle_make=raw_app.vehicle_make,
        vehicle_model=raw_app.vehicle_model,
        transaction_type=raw_app.transaction_type,
        term_months=raw_app.term_months,
        intended_use=str(extracted["intended_use"]),
        aftermarket_mods=bool(extracted["aftermarket_mods"]),
        unlisted_drivers_mentioned=bool(extracted["unlisted_drivers_mentioned"]),
        missing_fields=[str(item) for item in extracted.get("missing_fields", [])],
        intake_notes=str(extracted["intake_notes"]),
    )
    return AgentResult(output=record, model_response=response)
