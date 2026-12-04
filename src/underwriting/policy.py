from underwriting.schemas import (
    DecisionType,
    EnrichmentRecord,
    IntakeRecord,
    RiskAssessment,
    UnderwritingDecision,
)

AUTO_APPROVE_MAX_RISK_SCORE = 40
AUTO_DENY_MIN_RISK_SCORE = 75
AUTO_APPROVE_MAX_VEHICLE_VALUE_USD = 75_000.0

OVERRIDE_CUSTOMER_MESSAGES: dict[DecisionType, str] = {
    "DENY": (
        "We are unable to offer instant auto coverage for this vehicle at checkout "
        "based on our underwriting guidelines."
    ),
    "REFER_TO_UNDERWRITER": (
        "Your application requires a quick review by a specialist underwriter before "
        "we can finalize your coverage. Our team will follow up shortly."
    ),
    "APPROVE": "Your auto coverage is ready to bind at checkout.",
}


def enforce_underwriting_policy(
    intake: IntakeRecord,
    enrichment: EnrichmentRecord,
    risk: RiskAssessment,
    llm_decision: UnderwritingDecision,
) -> UnderwritingDecision:
    """Deterministically enforce hard underwriting rules over untrusted LLM output."""
    bureau = enrichment.bureau

    # Hard DENY rules always take precedence over REFER and APPROVE
    deny_reasons: list[str] = []
    if risk.risk_score >= AUTO_DENY_MIN_RISK_SCORE:
        deny_reasons.append(f"risk_score {risk.risk_score} >= {AUTO_DENY_MIN_RISK_SCORE}")
    if bureau.license_status == "suspended":
        deny_reasons.append("driver license is suspended")
    if bureau.dui_count_5yr >= 1:
        deny_reasons.append(f"dui_count_5yr {bureau.dui_count_5yr} >= 1")
    if bureau.title_brand == "salvage":
        deny_reasons.append("vehicle has salvage title")

    if deny_reasons:
        return _apply_override(llm_decision, "DENY", deny_reasons)

    # Unsupported LLM DENY without any hard deny trigger routes to human underwriter review
    if llm_decision.decision == "DENY":
        return _apply_override(
            llm_decision,
            "REFER_TO_UNDERWRITER",
            ["LLM proposed DENY without any hard deny policy trigger"],
        )

    # Hard REFER rules prevent silent auto-approval on borderline or flagged cases
    refer_reasons: list[str] = []
    if risk.risk_score > AUTO_APPROVE_MAX_RISK_SCORE:
        refer_reasons.append(
            f"risk_score {risk.risk_score} exceeds auto-approve max {AUTO_APPROVE_MAX_RISK_SCORE}"
        )
    if bureau.vehicle_value_usd > AUTO_APPROVE_MAX_VEHICLE_VALUE_USD:
        refer_reasons.append(
            f"vehicle_value_usd {bureau.vehicle_value_usd:.2f} > "
            f"{AUTO_APPROVE_MAX_VEHICLE_VALUE_USD:.2f}"
        )
    if enrichment.material_discrepancy:
        refer_reasons.append("material discrepancy detected during enrichment")
    if intake.missing_fields:
        refer_reasons.append(f"missing intake fields: {', '.join(intake.missing_fields)}")

    if refer_reasons and llm_decision.decision == "APPROVE":
        return _apply_override(llm_decision, "REFER_TO_UNDERWRITER", refer_reasons)

    return llm_decision


def _apply_override(
    llm_decision: UnderwritingDecision,
    enforced_decision: DecisionType,
    reasons: list[str],
) -> UnderwritingDecision:
    """Return an updated decision with consistent message, confidence, and override note."""
    if llm_decision.decision == enforced_decision:
        return llm_decision
    joined = "; ".join(reasons)
    override_note = (
        f"Overrode LLM '{llm_decision.decision}' to '{enforced_decision}': {joined}"
    )
    return llm_decision.model_copy(
        update={
            "decision": enforced_decision,
            "confidence": 1.0,
            "customer_message": OVERRIDE_CUSTOMER_MESSAGES[enforced_decision],
            "policy_overrides": [*llm_decision.policy_overrides, override_note],
        }
    )
