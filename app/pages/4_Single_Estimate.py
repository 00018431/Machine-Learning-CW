import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]  # app/ and repo root

import numpy as np
import pandas as pd
import streamlit as st

from utils import DISCLAIMER, load_metadata, load_model, load_sample

st.title("4. Single-application estimate")
st.warning(DISCLAIMER)

df = load_sample()
X = df.drop(columns="denied")
meta = load_metadata()
hgb, lr = load_model("hgb_final"), load_model("logreg")

# Start from a "typical" application (median / most frequent value), then let the user change key fields
row = {c: (X[c].median() if X[c].dtype.kind in "fi" and X[c].nunique() > 20 else X[c].mode()[0]) for c in X.columns}

c1, c2, c3 = st.columns(3)
row["income"] = c1.number_input("Income ($000s)", 0, 5000, int(row["income"]))
row["loan_amount"] = c1.number_input("Loan amount ($)", 5000, 5_000_000, int(row["loan_amount"]), step=5000)
row["property_value"] = c1.number_input("Property value ($)", 5000, 10_000_000, int(row["property_value"]), step=5000)
row["debt_to_income_ratio"] = c2.slider("Debt-to-income ratio (%)", 15, 65, int(row["debt_to_income_ratio"]))
ltv = row["loan_amount"] / row["property_value"] * 100
if ltv > 150:   # same rule as src/cleaning.py: above 150% is treated as missing
    c2.warning("Loan is over 150% of property value; treated as missing, as in training.")
    ltv = np.nan
row["loan_to_value_ratio"] = ltv
c2.metric("Loan-to-value ratio (calculated)", "missing" if pd.isna(ltv) else f"{ltv:.0f}%")
row["loan_term"] = c2.selectbox("Loan term (months)", [360, 300, 240, 180, 120], index=0)
row["loan_type"] = c3.selectbox("Loan type", [1, 2, 3, 4], format_func={1: "Conventional", 2: "FHA", 3: "VA",
                                                                        4: "USDA/RHS"}.get)
row["occupancy_type"] = c3.selectbox("Occupancy", [1, 2, 3], format_func={1: "Principal residence",
                                                                          2: "Second residence",
                                                                          3: "Investment"}.get)
row["construction_method"] = c3.selectbox("Construction", [1, 2], format_func={1: "Site-built",
                                                                               2: "Manufactured"}.get)
row["has_co_applicant"] = float(c3.checkbox("Has co-applicant", value=bool(row["has_co_applicant"])))

x = pd.DataFrame([row])[X.columns]
p_hgb = hgb.predict_proba(x)[0, 1]
p_lr = lr.predict_proba(x)[0, 1]
thr = meta["threshold"]

m1, m2, m3 = st.columns(3)
m1.metric("Estimated denial probability (final model)", f"{p_hgb:.1%}")
m2.metric("Flagged at threshold?", "Yes" if p_hgb >= thr else "No", help=f"Threshold {thr:.3f} (page 5)")
m3.metric("Logistic Regression estimate", f"{p_lr:.1%}")

st.subheader("Which factors drove this? (Logistic Regression)")
st.caption("Contribution = coefficient × preprocessed value, on the log-odds scale. Positive pushes towards denial. "
           "Shown for the interpretable Logistic Regression; the final model (HGB) has no simple per-feature "
           "breakdown — see permutation importance on page 5.")
prep, clf = lr.named_steps["prep"], lr.named_steps["model"]
contrib = pd.Series(prep.transform(x)[0] * clf.coef_[0], index=prep.get_feature_names_out())
top = contrib[contrib.abs() > 1e-9].sort_values(key=np.abs, ascending=False).head(10).iloc[::-1]
st.bar_chart(top, horizontal=True)
