"""Preprocessing for HMDA NY 2025: feature groups, split and ColumnTransformers.
Everything here LEARNS from data (medians, categories, scaling) -> fit on the training set only."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SKEWED = ["loan_amount", "property_value", "income"]                     # log for linear models (EDA 9)
NUMERIC = ["loan_to_value_ratio", "loan_term", "total_units", "debt_to_income_ratio",
           "tract_population", "tract_to_msa_income_percentage", "tract_owner_occupied_units",
           "tract_one_to_four_family_homes", "tract_median_age_of_housing_units"]
CATEGORICAL = ["derived_msa-md", "conforming_loan_limit", "preapproval", "loan_type", "lien_status",
               "reverse_mortgage", "open-end_line_of_credit", "business_or_commercial_purpose",
               "negative_amortization", "interest_only_payment", "balloon_payment",
               "other_nonamortizing_features", "construction_method", "occupancy_type",
               "manufactured_home_secured_property_type", "manufactured_home_land_property_interest",
               "applicant_credit_score_type", "submission_of_application", "aus-1"]
MISSING_FLAGS = ["loan_to_value_ratio_missing", "property_value_missing",
                 "debt_to_income_ratio_missing", "income_missing"]
OTHER_FLAGS = ["exempt_reporter", "has_co_applicant"]
BORDERLINE_CATS = ["aus-1", "applicant_credit_score_type"]   # "not applicable" codes may reflect early denial (audit 4.1)
RANDOM_STATE = 42


def log1p_nonneg(x):
    """log(1 + x) after clipping negatives to 0 (income can be <= 0). Named function -> model can be saved."""
    return np.log1p(np.clip(x, 0, None))


def split_data(X, y, fairness, test_size=0.15, val_size=0.15, seed=RANDOM_STATE):
    """Stratified train / validation / test split (70/15/15). Fairness rows follow the same indices."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1 - test_size), stratify=y_tmp, random_state=seed)
    return (X_train, X_val, X_test, y_train, y_val, y_test,
            fairness.loc[X_train.index], fairness.loc[X_val.index], fairness.loc[X_test.index])


def build_preprocessor(kind="linear", use_missing_flags=True, min_frequency=50, drop_borderline=False):
    """kind='linear': impute + log + scale + one-hot (Logistic Regression).
       kind='tree'  : impute + one-hot only (Random Forest, HistGradientBoosting: no scaling needed).
       use_missing_flags=False drops the 4 missing flags; drop_borderline=True drops BORDERLINE_CATS
       (the two switches are independent; the sensitivity test turns both off)."""
    if kind == "linear":
        skewed = Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("log", FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")),
                           ("scale", StandardScaler())])
        numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    elif kind == "tree":
        skewed = numeric = SimpleImputer(strategy="median")
    else:
        raise ValueError("kind must be 'linear' or 'tree'")

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                 sparse_output=False)),
    ])
    flags = SimpleImputer(strategy="most_frequent")          # has_co_applicant unknown for exempt rows

    cat_cols = [c for c in CATEGORICAL if not (drop_borderline and c in BORDERLINE_CATS)]
    flag_cols = OTHER_FLAGS + (MISSING_FLAGS if use_missing_flags else [])
    return ColumnTransformer([
        ("skewed", skewed, SKEWED),
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, cat_cols),
        ("flags", flags, flag_cols),
    ], remainder="drop", verbose_feature_names_out=False)