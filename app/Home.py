import pandas as pd
import streamlit as st

from utils import DISCLAIMER, load_importance, load_metadata, load_test_predictions

st.set_page_config(page_title="HMDA NY 2025 — Mortgage denial", layout="wide")
st.title("Mortgage denial prediction — HMDA New York 2025")
st.caption("Using only information available before the lender's decision, how well can we predict whether a "
           "home-purchase mortgage application is denied? Use the sidebar pages for details.")

meta = load_metadata()
pred = load_test_predictions()
imp = load_importance()
hgb = meta["test_metrics"]["hgb"]

# Row 1: headline numbers (test set, final model, threshold chosen on validation)
c = st.columns(5)
c[0].metric("Applications", "138,106")
c[1].metric("Denial rate", "13.2%")
c[2].metric("Test PR-AUC", f'{hgb["PR-AUC"]:.3f}',
            help=f'Baseline (guessing) = {meta["test_metrics"]["dummy"]["PR-AUC"]:.3f}')
c[3].metric("Denials found (recall)", f'{hgb["recall"]:.0%}')
c[4].metric("Flags that were real denials (precision)", f'{hgb["precision"]:.0%}')

# Row 2: model comparison + top factors
left, right = st.columns(2)
with left:
    st.subheader("Model comparison (test PR-AUC)")
    names = {"dummy": "Baseline", "logreg": "Logistic Regression",
             "rf": "Random Forest", "hgb": "HistGradientBoosting (final)"}
    st.bar_chart(pd.Series({names[k]: meta["test_metrics"][k]["PR-AUC"] for k in names}), horizontal=True)
with right:
    st.subheader("Top 5 factors (final model)")
    st.bar_chart(imp["mean_drop"].head(5).iloc[::-1], horizontal=True)
    st.caption("How much test PR-AUC drops when the factor is shuffled. Association, not cause.")

# Row 3: fairness snapshot
st.subheader("Fairness snapshot (test set)")
labels = {"derived_race": "Race", "derived_ethnicity": "Ethnicity", "derived_sex": "Sex"}
attr = st.radio("Group by", list(labels), format_func=labels.get, horizontal=True)
flag = (pred["p_hgb"] >= meta["threshold"]).astype(int)
d = pd.DataFrame({"g": pred[attr], "y": pred["y_true"], "flag": flag})
rows = {}
for g, s in d.groupby("g"):
    if len(s) < 200:            # small groups give unstable rates (see page 5)
        continue
    denied, approved = s["y"] == 1, s["y"] == 0
    rows[g] = {"Missed denials (FNR)": ((s["flag"] == 0) & denied).sum() / denied.sum(),
               "False alarms (FPR)": ((s["flag"] == 1) & approved).sum() / approved.sum()}
st.bar_chart(pd.DataFrame(rows).T, stack=False)
st.caption("Race, ethnicity and sex were never model inputs; they are used only to check errors. "
           "Groups under 200 applications are hidden.")

st.info(DISCLAIMER)
