"""Deterministic, row-wise cleaning for HMDA NY 2025 (no parameters learned from data -> safe before split)."""
import re
import numpy as np
import pandas as pd

DROP_CONSTANT = ["activity_year", "state_code", "loan_purpose",
                 "applicant_ethnicity-5", "co-applicant_ethnicity-5"]
DROP_LEAKAGE = ["interest_rate", "rate_spread", "origination_charges", "total_loan_costs",
                "discount_points", "lender_credits", "total_points_and_fees",
                "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
                "purchaser_type", "hoepa_status"]
DROP_OTHER = ["lei", "county_code", "census_tract",                       # location / lender decisions
              "derived_loan_product_type", "derived_dwelling_category",   # redundant (derived)
              "prepayment_penalty_term", "intro_rate_period",             # structurally empty
              "multifamily_affordable_units", "aus-2", "aus-3", "aus-4", "aus-5",
              "co-applicant_credit_score_type",                           # replaced by has_co_applicant
              "initially_payable_to_institution",                         # code 3 = 100% denied (leak), codes 1/2 ~no signal
              "ffiec_msa_md_median_family_income"]                        # one value per MSA -> duplicates derived_msa-md]                           # replaced by has_co_applicant
FAIRNESS_PATTERN = r"ethnicity|race|sex|applicant_age"
FAIRNESS_EXTRA = ["tract_minority_population_percent"]                    # race proxy

EXEMPT_TEXT_COLS = ["loan_to_value_ratio", "property_value", "loan_term", "debt_to_income_ratio"]
EXEMPT_CODE_COLS = ["reverse_mortgage", "open-end_line_of_credit", "business_or_commercial_purpose",
                    "negative_amortization", "interest_only_payment", "balloon_payment",
                    "other_nonamortizing_features", "manufactured_home_secured_property_type",
                    "manufactured_home_land_property_interest", "applicant_credit_score_type",
                    "co-applicant_credit_score_type", "submission_of_application",
                    "initially_payable_to_institution", "aus-1"]
MISSING_FLAG_COLS = ["loan_to_value_ratio", "property_value", "debt_to_income_ratio", "income"]

DTI_MIDPOINTS = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
TRACT_COLS = ["tract_population", "tract_to_msa_income_percentage", "tract_owner_occupied_units",
              "tract_one_to_four_family_homes", "tract_median_age_of_housing_units"]
LTV_MAX = 150   # above the 99.9th percentile (120.7%); implausible for a home purchase
UNITS_ORDINAL = {"1": 1, "2": 2, "3": 3, "4": 4, "5-24": 5, "25-49": 6,
                 "50-99": 7, "100-149": 8, ">149": 9}


def clean_hmda(df: pd.DataFrame):
    """Return (X, y, fairness). Raw input is never modified."""
    out = df.copy()
    y = (out["action_taken"] == 3).astype(int).rename("denied")

    fair_cols = [c for c in out.columns if re.search(FAIRNESS_PATTERN, c)] + FAIRNESS_EXTRA
    fairness = out[fair_cols].copy()

    # 1. Missing flags from TRUE blanks -- must run BEFORE 'Exempt' becomes NaN
    for c in MISSING_FLAG_COLS:
        out[f"{c}_missing"] = out[c].isna().astype(int)

    # 2. Co-applicant presence (code 10 = no co-applicant); 1111 (exempt) -> unknown
    co = out["co-applicant_credit_score_type"]
    out["has_co_applicant"] = np.where(co == 1111, np.nan, (co != 10).astype(float))

    # 3. Lender-level exemption: text 'Exempt' or code 1111 -> one flag, values -> NaN
    text_ex = out[EXEMPT_TEXT_COLS].eq("Exempt").any(axis=1)
    code_ex = out[EXEMPT_CODE_COLS].eq(1111).any(axis=1)
    out["exempt_reporter"] = (text_ex | code_ex).astype(int)
    out[EXEMPT_TEXT_COLS] = out[EXEMPT_TEXT_COLS].replace("Exempt", np.nan)
    out[EXEMPT_CODE_COLS] = out[EXEMPT_CODE_COLS].replace(1111, np.nan)

    # 4. Text -> numeric
    out["debt_to_income_ratio"] = pd.to_numeric(
        out["debt_to_income_ratio"].replace(DTI_MIDPOINTS), errors="coerce")
    for c in ["loan_to_value_ratio", "property_value", "loan_term"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["total_units"] = out["total_units"].astype(str).map(UNITS_ORDINAL)

        # 4b. Placeholders and impossible values -> NaN (evidence: eda.ipynb, Section 8.4)
    out.loc[out["census_tract"].isna(), TRACT_COLS] = np.nan            # tract unknown -> zeros are placeholders
    out.loc[out["tract_median_age_of_housing_units"] == 0,
            "tract_median_age_of_housing_units"] = np.nan                # 0 with no values 1-5 -> treated as a code
    out.loc[out["loan_to_value_ratio"] > LTV_MAX, "loan_to_value_ratio"] = np.nan

    # 5. Drop everything that must not be a predictor
    drop = list(dict.fromkeys(DROP_CONSTANT + DROP_LEAKAGE + DROP_OTHER + fair_cols
                              + ["action_taken", "denied"]))
    X = out.drop(columns=drop, errors="ignore")
    return X, y, fairness