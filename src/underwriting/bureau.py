from typing import Protocol

from underwriting.schemas import BureauLookup

# Deterministic mock bureau directory for embedded auto checkout demos and tests
DEFAULT_BUREAU_RECORDS: dict[tuple[str, str], BureauLookup] = {
    ("1HGCV1F30NA100001", "DL-CLEAN-01"): BureauLookup(
        vin="1HGCV1F30NA100001",
        vehicle_value_usd=24_500.0,
        title_brand="clean",
        theft_tier="low",
        license_status="valid",
        moving_violations_3yr=0,
        dui_count_5yr=0,
        at_fault_claims_3yr=0,
        credit_tier="prime",
    ),
    ("WBA53BJ09MCG20002", "DL-DENY-02"): BureauLookup(
        vin="WBA53BJ09MCG20002",
        vehicle_value_usd=41_000.0,
        title_brand="salvage",
        theft_tier="high",
        license_status="suspended",
        moving_violations_3yr=3,
        dui_count_5yr=1,
        at_fault_claims_3yr=2,
        credit_tier="subprime",
    ),
    ("5YJ3E1EB7NF300003", "DL-REFER-03"): BureauLookup(
        vin="5YJ3E1EB7NF300003",
        vehicle_value_usd=82_000.0,
        title_brand="clean",
        theft_tier="medium",
        license_status="valid",
        moving_violations_3yr=1,
        dui_count_5yr=0,
        at_fault_claims_3yr=1,
        credit_tier="near_prime",
    ),
}


class BureauClient(Protocol):
    """Interface for external VIN, MVR, and prior-claims data providers."""

    def lookup(self, vin: str, driver_license_id: str) -> BureauLookup:
        """Fetch external vehicle and driver records for the given VIN and license."""
        ...


class MockBureauClient:
    """In-memory deterministic bureau client for demos, unit tests, and load tests."""

    def __init__(self, records: dict[tuple[str, str], BureauLookup] | None = None) -> None:
        """Initialize the mock directory with optional custom lookup overrides."""
        self._records = dict(DEFAULT_BUREAU_RECORDS)
        if records:
            self._records.update(records)

    def lookup(self, vin: str, driver_license_id: str) -> BureauLookup:
        """Return matching bureau record or a clean default profile for unknown keys."""
        if (vin, driver_license_id) in self._records:
            return self._records[(vin, driver_license_id)]
        return BureauLookup(
            vin=vin,
            vehicle_value_usd=26_000.0,
            title_brand="clean",
            theft_tier="low",
            license_status="valid",
            moving_violations_3yr=0,
            dui_count_5yr=0,
            at_fault_claims_3yr=0,
            credit_tier="prime",
        )
