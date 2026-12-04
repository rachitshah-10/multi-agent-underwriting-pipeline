import pytest

from underwriting.policy import enforce_underwriting_policy
from underwriting.schemas import (
    BureauLookup,
    EnrichmentRecord,
    IntakeRecord,
    RiskAssessment,
    UnderwritingDecision,
)


def _make_intake(missing_fields: list[str] | None = None) -> IntakeRecord:
    """Build a clean baseline IntakeRecord for policy boundary tests."""
    return IntakeRecord(
        case_id="CASE-POLICY",
        applicant_name="Jordan Lee",
        applicant_age=34,
        driver_license_id="DL-1001",
        state="TX",
        vin="1HGCV1F30NA000001",
        vehicle_year=2022,
        vehicle_make="Honda",
        vehicle_model="Accord",
        transaction_type="purchase",
        term_months=12,
        intended_use="commute",
        aftermarket_mods=False,
        unlisted_drivers_mentioned=False,
        missing_fields=missing_fields or [],
        intake_notes="Clean checkout submission.",
    )


def _make_enrichment(
    vehicle_value_usd: float = 28_000.0,
    title_brand: str = "clean",
    license_status: str = "valid",
    dui_count_5yr: int = 0,
    material_discrepancy: bool = False,
) -> EnrichmentRecord:
    """Build a configurable EnrichmentRecord for exact-boundary policy checks."""
    bureau = BureauLookup(
        vin="1HGCV1F30NA000001",
        vehicle_value_usd=vehicle_value_usd,
        title_brand=title_brand,
        theft_tier="low",
        license_status=license_status,
        moving_violations_3yr=0,
        dui_count_5yr=dui_count_5yr,
        at_fault_claims_3yr=0,
        credit_tier="prime",
    )
    return EnrichmentRecord(
        case_id="CASE-POLICY",
        bureau=bureau,
        material_discrepancy=material_discrepancy,
        discrepancy_details=["Undisclosed claim"] if material_discrepancy else [],
        enrichment_summary="Verified against VIN and MVR bureaus.",
    )


def _make_risk(score: int) -> RiskAssessment:
    """Build a RiskAssessment with the requested exact numeric score."""
    return RiskAssessment(
        case_id="CASE-POLICY",
        risk_score=score,
        risk_tier="LOW" if score <= 40 else ("MEDIUM" if score <= 74 else "HIGH"),
        risk_factors=["Baseline factor"],
        reasoning="Computed risk assessment.",
    )


def _make_llm_decision(decision: str = "APPROVE") -> UnderwritingDecision:
    """Build a candidate LLM UnderwritingDecision before policy gating."""
    return UnderwritingDecision(
        case_id="CASE-POLICY",
        decision=decision,
        confidence=0.92,
        customer_message="Quote ready.",
        underwriter_notes="Model proposed decision.",
        policy_overrides=[],
    )


# ---------- enforce_underwriting_policy: risk_score exact boundaries ----------


def test_policy_risk_score_40_clean_case_allows_approve():
    result = enforce_underwriting_policy(
        _make_intake(), _make_enrichment(), _make_risk(40), _make_llm_decision("APPROVE")
    )

    assert result.decision == "APPROVE"


def test_policy_risk_score_41_overrides_llm_approve_to_refer():
    result = enforce_underwriting_policy(
        _make_intake(), _make_enrichment(), _make_risk(41), _make_llm_decision("APPROVE")
    )

    assert result.decision == "REFER_TO_UNDERWRITER"


def test_policy_risk_score_74_overrides_llm_approve_to_refer():
    result = enforce_underwriting_policy(
        _make_intake(), _make_enrichment(), _make_risk(74), _make_llm_decision("APPROVE")
    )

    assert result.decision == "REFER_TO_UNDERWRITER"


def test_policy_risk_score_75_overrides_llm_approve_to_deny():
    result = enforce_underwriting_policy(
        _make_intake(), _make_enrichment(), _make_risk(75), _make_llm_decision("APPROVE")
    )

    assert result.decision == "DENY"


# ---------- enforce_underwriting_policy: vehicle_value exact boundaries ----------


def test_policy_vehicle_value_75000_exact_allows_approve():
    enrichment = _make_enrichment(vehicle_value_usd=75_000.0)

    result = enforce_underwriting_policy(
        _make_intake(), enrichment, _make_risk(25), _make_llm_decision("APPROVE")
    )

    assert result.decision == "APPROVE"


def test_policy_vehicle_value_75000_01_overrides_llm_approve_to_refer():
    enrichment = _make_enrichment(vehicle_value_usd=75_000.01)

    result = enforce_underwriting_policy(
        _make_intake(), enrichment, _make_risk(25), _make_llm_decision("APPROVE")
    )

    assert result.decision == "REFER_TO_UNDERWRITER"


# ---------- enforce_underwriting_policy: hard deny & referral flags ----------


@pytest.mark.parametrize(
    "enrichment_kwargs",
    [
        {"license_status": "suspended"},
        {"dui_count_5yr": 1},
        {"title_brand": "salvage"},
    ],
    ids=["suspended_license", "one_dui", "salvage_title"],
)
def test_policy_hard_deny_trigger_overrides_adversarial_llm_approve(enrichment_kwargs):
    enrichment = _make_enrichment(**enrichment_kwargs)

    result = enforce_underwriting_policy(
        _make_intake(), enrichment, _make_risk(15), _make_llm_decision("APPROVE")
    )

    assert result.decision == "DENY"


def test_policy_material_discrepancy_overrides_llm_approve_to_refer():
    enrichment = _make_enrichment(material_discrepancy=True)

    result = enforce_underwriting_policy(
        _make_intake(), enrichment, _make_risk(20), _make_llm_decision("APPROVE")
    )

    assert result.decision == "REFER_TO_UNDERWRITER"


def test_policy_missing_intake_fields_overrides_llm_approve_to_refer():
    intake = _make_intake(missing_fields=["driver_license_id"])

    result = enforce_underwriting_policy(
        intake, _make_enrichment(), _make_risk(20), _make_llm_decision("APPROVE")
    )

    assert result.decision == "REFER_TO_UNDERWRITER"


def test_policy_hard_deny_takes_precedence_over_refer_triggers():
    enrichment = _make_enrichment(
        vehicle_value_usd=90_000.0,
        material_discrepancy=True,
        dui_count_5yr=1,
    )

    result = enforce_underwriting_policy(
        _make_intake(), enrichment, _make_risk(50), _make_llm_decision("REFER_TO_UNDERWRITER")
    )

    assert result.decision == "DENY"


def test_policy_override_records_reason_when_llm_decision_changed():
    enrichment = _make_enrichment(license_status="suspended")

    result = enforce_underwriting_policy(
        _make_intake(), enrichment, _make_risk(20), _make_llm_decision("APPROVE")
    )

    assert len(result.policy_overrides) == 1


def test_policy_clean_approve_leaves_policy_overrides_empty():
    result = enforce_underwriting_policy(
        _make_intake(), _make_enrichment(), _make_risk(25), _make_llm_decision("APPROVE")
    )

    assert result.policy_overrides == []


# ---------- enforce_underwriting_policy: override consistency & unsupported deny ----------


def test_policy_override_to_deny_replaces_contradictory_approve_customer_message():
    llm = _make_llm_decision("APPROVE").model_copy(
        update={"customer_message": "Great news - you're approved!"}
    )
    enrichment = _make_enrichment(license_status="suspended")

    result = enforce_underwriting_policy(_make_intake(), enrichment, _make_risk(20), llm)

    assert "approved" not in result.customer_message.lower()


def test_policy_override_to_refer_replaces_contradictory_approve_customer_message():
    llm = _make_llm_decision("APPROVE").model_copy(
        update={"customer_message": "Great news - you're approved!"}
    )
    enrichment = _make_enrichment(vehicle_value_usd=82_000.0)

    result = enforce_underwriting_policy(_make_intake(), enrichment, _make_risk(20), llm)

    assert "approved" not in result.customer_message.lower()


def test_policy_override_sets_deterministic_confidence_to_one():
    llm = _make_llm_decision("APPROVE").model_copy(update={"confidence": 0.97})
    enrichment = _make_enrichment(license_status="suspended")

    result = enforce_underwriting_policy(_make_intake(), enrichment, _make_risk(20), llm)

    assert result.confidence == pytest.approx(1.0)


def test_policy_unsupported_llm_deny_on_clean_case_overrides_to_refer():
    result = enforce_underwriting_policy(
        _make_intake(), _make_enrichment(), _make_risk(20), _make_llm_decision("DENY")
    )

    assert result.decision == "REFER_TO_UNDERWRITER"


def test_policy_unsupported_llm_deny_replaces_customer_message_with_review_notice():
    llm = _make_llm_decision("DENY").model_copy(
        update={"customer_message": "Your application has been denied."}
    )

    result = enforce_underwriting_policy(_make_intake(), _make_enrichment(), _make_risk(20), llm)

    assert "underwriter" in result.customer_message.lower()
