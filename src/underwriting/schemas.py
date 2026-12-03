from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from underwriting.models.base import ModelResponse

TransactionType = Literal["purchase", "short_term_lease"]
TitleBrand = Literal["clean", "rebuilt", "salvage"]
TheftTier = Literal["low", "medium", "high"]
LicenseStatus = Literal["valid", "suspended"]
CreditTier = Literal["prime", "near_prime", "subprime"]
RiskTier = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
DecisionType = Literal["APPROVE", "DENY", "REFER_TO_UNDERWRITER"]

T = TypeVar("T", bound=BaseModel)


class RawApplication(BaseModel):
    """Immutable raw checkout submission received from the auto marketplace."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    applicant_name: str
    applicant_age: int = Field(ge=16, le=120)
    driver_license_id: str
    state: str
    vin: str
    vehicle_year: int = Field(ge=1980, le=2030)
    vehicle_make: str
    vehicle_model: str
    transaction_type: TransactionType
    term_months: int = Field(ge=1, le=84)
    vehicle_listing_text: str
    buyer_usage_statement: str


class IntakeRecord(BaseModel):
    """Immutable normalized intake message produced by intake_agent."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    applicant_name: str
    applicant_age: int
    driver_license_id: str
    state: str
    vin: str
    vehicle_year: int
    vehicle_make: str
    vehicle_model: str
    transaction_type: TransactionType
    term_months: int
    intended_use: str
    aftermarket_mods: bool
    unlisted_drivers_mentioned: bool
    missing_fields: list[str] = Field(default_factory=list)
    intake_notes: str


class BureauLookup(BaseModel):
    """Immutable external VIN, MVR, and prior-claims record."""

    model_config = ConfigDict(frozen=True)

    vin: str
    vehicle_value_usd: float = Field(ge=0.0)
    title_brand: TitleBrand
    theft_tier: TheftTier
    license_status: LicenseStatus
    moving_violations_3yr: int = Field(ge=0)
    dui_count_5yr: int = Field(ge=0)
    at_fault_claims_3yr: int = Field(ge=0)
    credit_tier: CreditTier


class EnrichmentRecord(BaseModel):
    """Immutable enrichment message combining bureau facts and LLM reconciliation."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    bureau: BureauLookup
    material_discrepancy: bool
    discrepancy_details: list[str] = Field(default_factory=list)
    enrichment_summary: str


class RiskAssessment(BaseModel):
    """Immutable risk scoring message produced by risk_scoring_agent."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    risk_score: int = Field(ge=0, le=100)
    risk_tier: RiskTier
    risk_factors: list[str] = Field(default_factory=list)
    reasoning: str


class UnderwritingDecision(BaseModel):
    """Immutable final underwriting decision produced by recommendation_agent."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    decision: DecisionType
    confidence: float = Field(ge=0.0, le=1.0)
    customer_message: str
    underwriter_notes: str
    policy_overrides: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class AgentResult(Generic[T]):
    """Wrapper pairing an agent's immutable output message with its model metadata."""

    output: T
    model_response: ModelResponse
