import streamlit as st

from utils import DISCLAIMER, load_metadata

st.set_page_config(page_title="HMDA NY 2025 — Mortgage denial", layout="wide")
st.title("Mortgage denial prediction — HMDA New York 2025")
st.markdown("""
**Question.** Using only information available before the lender's decision, how well can we predict whether a
home-purchase mortgage application is **denied**?

**Data.** FFIEC HMDA public Loan/Application Register, 2025, New York, home purchase, originated vs denied
(138,106 applications, 13.2% denied).

**Pages**
1. **Data exploration** — distributions, denial rates, correlations
2. **Preprocessing** — choose the pipeline options and see what the model receives
3. **Model training** — train and compare models on a sample; final results on the full data
4. **Single estimate** — probability for one application, and which factors drove it
5. **Evaluation** — curves, threshold control and the fairness audit
""")
meta = load_metadata()
c1, c2, c3 = st.columns(3)
c1.metric("Final model", meta["model"])
c2.metric("Test PR-AUC", f'{meta["test_metrics"]["hgb"]["PR-AUC"]:.3f}')
c3.metric("Decision threshold", f'{meta["threshold"]:.3f}', help=f'Chosen on validation for recall {meta["target_recall"]:.0%}')
st.info(DISCLAIMER)
