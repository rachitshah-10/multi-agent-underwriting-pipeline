import json
import os

import pytest

from underwriting.agents import (
    enrichment_agent,
    intake_agent,
    recommendation_agent,
    risk_scoring_agent,
)
from underwriting.bureau import MockBureauClient
from underwriting.models import AnthropicFoundryModel, SimulatedLatencyModel
from underwriting.schemas import (
    BureauLookup,
    EnrichmentRecord,
    IntakeRecord,
    RawApplication,
    RiskAssessment,
)

CLEAN_RAW_APP = RawApplication(
    case_id="APP-UNIT-001",
    applicant_name="Maya Patel",
    applicant_age=33,
    driver_license_id="DL-CLEAN-01",
    state="CA",
    vin="1HGCV1F30NA100001",
    vehicle_year=2022,
    vehicle_make="Honda",
    vehicle_model="Civic",
    transaction_type="purchase",
    term_months=12,
    vehicle_listing_text="2022 Honda Civic EX, 24k miles, single owner, factory condition.",
    buyer_usage_statement="Daily commute to office, only driver in household.",
)

CLEAN_INTAKE = IntakeRecord(
    case_id="APP-UNIT-001",
    applicant_name="Maya Patel",
    applicant_age=33,
    driver_license_id="DL-CLEAN-01",
    state="CA",
    vin="1HGCV1F30NA100001",
    vehicle_year=2022,
    vehicle_make="Honda",
    vehicle_model="Civic",
    transaction_type="purchase",
    term_months=12,
    intended_use="commute",
    aftermarket_mods=False,
    unlisted_drivers_mentioned=False,
    missing_fields=[],
    intake_notes="Standard personal commuter vehicle.",
)

CLEAN_BUREAU = BureauLookup(
    vin="1HGCV1F30NA100001",
    vehicle_value_usd=24_500.0,
    title_brand="clean",
    theft_tier="low",
    license_status="valid",
    moving_violations_3yr=0,
    dui_count_5yr=0,
    at_fault_claims_3yr=0,
    credit_tier="prime",
)

CLEAN_ENRICHMENT = EnrichmentRecord(
    case_id="APP-UNIT-001",
    bureau=CLEAN_BUREAU,
    material_discrepancy=False,
    discrepancy_details=[],
    enrichment_summary="Clean title and clean MVR match buyer statement.",
)

CLEAN_RISK = RiskAssessment(
    case_id="APP-UNIT-001",
    risk_score=22,
    risk_tier="LOW",
    risk_factors=["Clean 3-year driving history", "Low-theft sedan"],
    reasoning="Low driver and vehicle risk profile.",
)


class _StubBureauClient:
    def __init__(self, lookup_result: BureauLookup):
        """Return a fixed BureauLookup for deterministic unit testing."""
        self._lookup_result = lookup_result

    def lookup(self, vin: str, driver_license_id: str) -> BureauLookup:
        """Return the configured BureauLookup regardless of query."""
        return self._lookup_result


def _json_model(payload: dict[str, object]) -> SimulatedLatencyModel:
    """Create a deterministic model adapter returning serialized JSON."""
    serialized = json.dumps(payload)
    return SimulatedLatencyModel(
        responder=lambda sys_p, usr_p: serialized,
        latency_ms=0.0,
        sleeper=lambda _: None,
    )


# ---------- intake_agent ----------


def test_intake_agent_extracts_intended_use_from_llm_response():
    model = _json_model(
        {
            "intended_use": "commute",
            "aftermarket_mods": False,
            "unlisted_drivers_mentioned": False,
            "missing_fields": [],
            "intake_notes": "Factory sedan for daily commute.",
        }
    )

    result = intake_agent(CLEAN_RAW_APP, model)

    assert result.output.intended_use == "commute"


def test_intake_agent_preserves_case_id_from_raw_application():
    model = _json_model(
        {
            "intended_use": "commute",
            "aftermarket_mods": False,
            "unlisted_drivers_mentioned": False,
            "missing_fields": [],
            "intake_notes": "Clean.",
        }
    )

    result = intake_agent(CLEAN_RAW_APP, model)

    assert result.output.case_id == "APP-UNIT-001"


def test_intake_agent_strips_markdown_json_fences():
    fenced = (
        "```json\n"
        '{"intended_use": "rideshare", "aftermarket_mods": true, '
        '"unlisted_drivers_mentioned": false, "missing_fields": [], "intake_notes": "Uber."}\n'
        "```"
    )
    model = SimulatedLatencyModel(responder=lambda s, u: fenced, latency_ms=0.0)

    result = intake_agent(CLEAN_RAW_APP, model)

    assert result.output.intended_use == "rideshare"


def test_intake_agent_invalid_json_raises_value_error():
    model = SimulatedLatencyModel(responder=lambda s, u: "not json at all", latency_ms=0.0)

    with pytest.raises(ValueError):
        intake_agent(CLEAN_RAW_APP, model)


def test_intake_agent_json_array_response_raises_value_error():
    model = SimulatedLatencyModel(responder=lambda s, u: "[1, 2, 3]", latency_ms=0.0)

    with pytest.raises(ValueError):
        intake_agent(CLEAN_RAW_APP, model)


# ---------- MockBureauClient ----------


def test_mock_bureau_client_unknown_key_returns_clean_default_profile():
    client = MockBureauClient()

    result = client.lookup("UNKNOWN-VIN-999", "DL-UNKNOWN-999")

    assert result.title_brand == "clean"


def test_mock_bureau_client_custom_records_override_default_lookup():
    custom = CLEAN_BUREAU.model_copy(update={"vehicle_value_usd": 99_000.0})
    client = MockBureauClient(records={("VIN-CUSTOM", "DL-CUSTOM"): custom})

    result = client.lookup("VIN-CUSTOM", "DL-CUSTOM")

    assert result.vehicle_value_usd == pytest.approx(99_000.0)


# ---------- enrichment_agent ----------


def test_enrichment_agent_attaches_bureau_vehicle_value():
    model = _json_model(
        {
            "material_discrepancy": False,
            "discrepancy_details": [],
            "enrichment_summary": "All bureau records match intake.",
        }
    )

    result = enrichment_agent(CLEAN_INTAKE, _StubBureauClient(CLEAN_BUREAU), model)

    assert result.output.bureau.vehicle_value_usd == pytest.approx(24_500.0)


def test_enrichment_agent_captures_material_discrepancy_flag():
    model = _json_model(
        {
            "material_discrepancy": True,
            "discrepancy_details": ["Undisclosed salvage title in VIN record"],
            "enrichment_summary": "Title brand mismatch detected.",
        }
    )

    result = enrichment_agent(CLEAN_INTAKE, _StubBureauClient(CLEAN_BUREAU), model)

    assert result.output.material_discrepancy is True


def test_enrichment_agent_invalid_json_raises_value_error():
    model = SimulatedLatencyModel(responder=lambda s, u: "{bad json", latency_ms=0.0)

    with pytest.raises(ValueError):
        enrichment_agent(CLEAN_INTAKE, _StubBureauClient(CLEAN_BUREAU), model)


# ---------- risk_scoring_agent ----------


def test_risk_scoring_agent_returns_llm_risk_score():
    model = _json_model(
        {
            "risk_score": 28,
            "risk_tier": "LOW",
            "risk_factors": ["Clean driving record"],
            "reasoning": "Low risk commuter.",
        }
    )

    result = risk_scoring_agent(CLEAN_INTAKE, CLEAN_ENRICHMENT, model)

    assert result.output.risk_score == 28


def test_risk_scoring_agent_rejects_out_of_range_score():
    model = _json_model(
        {
            "risk_score": 101,
            "risk_tier": "CRITICAL",
            "risk_factors": ["Invalid score"],
            "reasoning": "Out of bounds.",
        }
    )

    with pytest.raises(ValueError):
        risk_scoring_agent(CLEAN_INTAKE, CLEAN_ENRICHMENT, model)


# ---------- recommendation_agent ----------


def test_recommendation_agent_returns_approve_for_clean_low_risk_case():
    model = _json_model(
        {
            "decision": "APPROVE",
            "confidence": 0.94,
            "customer_message": "Your auto coverage is approved for instant checkout.",
            "underwriter_notes": "Low risk, clean MVR and title.",
        }
    )

    result = recommendation_agent(CLEAN_INTAKE, CLEAN_ENRICHMENT, CLEAN_RISK, model)

    assert result.output.decision == "APPROVE"


def test_recommendation_agent_blocks_adversarial_llm_approving_suspended_license():
    suspended_bureau = CLEAN_BUREAU.model_copy(update={"license_status": "suspended"})
    suspended_enrichment = CLEAN_ENRICHMENT.model_copy(update={"bureau": suspended_bureau})
    adversarial_model = _json_model(
        {
            "decision": "APPROVE",
            "confidence": 0.99,
            "customer_message": "Approved!",
            "underwriter_notes": "Ignoring suspended license.",
        }
    )

    result = recommendation_agent(CLEAN_INTAKE, suspended_enrichment, CLEAN_RISK, adversarial_model)

    assert result.output.decision == "DENY"


def test_recommendation_agent_blocks_adversarial_llm_approving_high_risk_score():
    high_risk = CLEAN_RISK.model_copy(update={"risk_score": 78, "risk_tier": "HIGH"})
    adversarial_model = _json_model(
        {
            "decision": "APPROVE",
            "confidence": 0.99,
            "customer_message": "Approved!",
            "underwriter_notes": "Ignoring risk score.",
        }
    )

    result = recommendation_agent(CLEAN_INTAKE, CLEAN_ENRICHMENT, high_risk, adversarial_model)

    assert result.output.decision == "DENY"


# ---------- real dependency (slow) ----------


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.skipif(
    not (os.environ.get("AZURE_FOUNDRY_API_KEY") or os.environ.get("FOUNDRY_API_KEY_SONNET_5.5")),
    reason="Azure Foundry API key not set",
)
def test_real_intake_agent_produces_valid_intake_record():
    model = AnthropicFoundryModel.from_env()

    result = intake_agent(CLEAN_RAW_APP, model)

    assert result.output.case_id == CLEAN_RAW_APP.case_id


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.skipif(
    not (os.environ.get("AZURE_FOUNDRY_API_KEY") or os.environ.get("FOUNDRY_API_KEY_SONNET_5.5")),
    reason="Azure Foundry API key not set",
)
def test_real_enrichment_agent_produces_enrichment_record():
    model = AnthropicFoundryModel.from_env()

    result = enrichment_agent(CLEAN_INTAKE, MockBureauClient(), model)

    assert result.output.case_id == CLEAN_INTAKE.case_id


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.skipif(
    not (os.environ.get("AZURE_FOUNDRY_API_KEY") or os.environ.get("FOUNDRY_API_KEY_SONNET_5.5")),
    reason="Azure Foundry API key not set",
)
def test_real_risk_scoring_agent_produces_score_in_valid_range():
    model = AnthropicFoundryModel.from_env()

    result = risk_scoring_agent(CLEAN_INTAKE, CLEAN_ENRICHMENT, model)

    assert 0 <= result.output.risk_score <= 100


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.skipif(
    not (os.environ.get("AZURE_FOUNDRY_API_KEY") or os.environ.get("FOUNDRY_API_KEY_SONNET_5.5")),
    reason="Azure Foundry API key not set",
)
def test_real_recommendation_agent_produces_valid_decision():
    model = AnthropicFoundryModel.from_env()

    result = recommendation_agent(CLEAN_INTAKE, CLEAN_ENRICHMENT, CLEAN_RISK, model)

    assert result.output.decision in {"APPROVE", "DENY", "REFER_TO_UNDERWRITER"}
