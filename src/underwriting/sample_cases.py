from underwriting.schemas import RawApplication

# Three realistic embedded auto point-of-sale checkout cases covering APPROVE, DENY, and REFER
SAMPLE_APPLICATIONS: list[RawApplication] = [
    RawApplication(
        case_id="APP-APPROVE-001",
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
        vehicle_listing_text=(
            "2022 Honda Civic EX sedan, 24,100 miles, single owner, factory condition, "
            "no accidents reported."
        ),
        buyer_usage_statement="Daily commute to work, sole driver in household, clean record.",
    ),
    RawApplication(
        case_id="APP-DENY-002",
        applicant_name="Derek Vance",
        applicant_age=24,
        driver_license_id="DL-DENY-02",
        state="FL",
        vin="WBA53BJ09MCG20002",
        vehicle_year=2021,
        vehicle_make="BMW",
        vehicle_model="330i",
        transaction_type="short_term_lease",
        term_months=6,
        vehicle_listing_text=(
            "2021 BMW 330i with aftermarket turbo tune and lowered suspension, "
            "prior front-end repair."
        ),
        buyer_usage_statement="Weekend driving and occasional rideshare on Friday nights.",
    ),
    RawApplication(
        case_id="APP-REFER-003",
        applicant_name="Elena Rostova",
        applicant_age=41,
        driver_license_id="DL-REFER-03",
        state="TX",
        vin="5YJ3E1EB7NF300003",
        vehicle_year=2024,
        vehicle_make="Tesla",
        vehicle_model="Model S",
        transaction_type="purchase",
        term_months=12,
        vehicle_listing_text=(
            "2024 Tesla Model S Dual Motor, 6,200 miles, clean dealership inspection, "
            "premium performance trim."
        ),
        buyer_usage_statement=(
            "Personal commuting and family trips; no recent claims that I recall."
        ),
    ),
]
