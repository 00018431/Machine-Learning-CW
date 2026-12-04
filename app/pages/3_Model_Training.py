import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]  # app/ and repo root

import time

import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.models import make_model
from src.pipeline import RANDOM_STATE, build_preprocessor
from utils import load_metadata, load_sample

st.title("3. Model training and comparison")
prep = st.session_state.get("prep", {"kind": None, "drop_borderline": False, "min_frequency": 50})
st.caption(f"Preprocessing from page 2: borderline features removed = {prep['drop_borderline']}, "
           f"min_frequency = {prep['min_frequency']} (each model uses its own linear/tree variant).")

tab_live, tab_final = st.tabs(["Train on the sample", "Final results (full data)"])

BEST = {"logreg": {"model__C": 0.1},
        "rf": {"model__min_samples_leaf": 5, "model__max_features": 0.3, "model__n_estimators": 100},
        "hgb": {"model__learning_rate": 0.05, "model__max_leaf_nodes": 63, "model__min_samples_leaf": 20,
                "model__l2_regularization": 1.0}}
LABELS = {"dummy": "Dummy (baseline)", "logreg": "Logistic Regression", "rf": "Random Forest",
          "hgb": "HistGradientBoosting"}

with tab_live:
    st.markdown("Trains on 75% of the 20,000-row sample and scores the other 25%, using the tuned settings "
                "from the notebook. Numbers are lower-precision than the full-data results.")
    chosen = st.multiselect("Models", list(LABELS), default=list(LABELS), format_func=LABELS.get)
    if st.button("Train", type="primary") and chosen:
        df = load_sample()
        X, y = df.drop(columns="denied"), df["denied"]
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
        rows = {}
        for name in chosen:
            t0 = time.time()
            m = make_model(name)
            kind = "linear" if name == "logreg" else "tree"
            m.set_params(prep=build_preprocessor(kind, use_missing_flags=not prep["drop_borderline"],
                                                 min_frequency=prep["min_frequency"],
                                                 drop_borderline=prep["drop_borderline"]), **BEST.get(name, {}))
            m.fit(X_tr, y_tr)
            p = m.predict_proba(X_va)[:, 1]
            rows[LABELS[name]] = {"PR-AUC": average_precision_score(y_va, p), "ROC-AUC": roc_auc_score(y_va, p),
                                  "seconds": time.time() - t0}
        res = pd.DataFrame(rows).T
        st.dataframe(res.round(3), width="stretch")
        st.bar_chart(res["PR-AUC"])

with tab_final:
    meta = load_metadata()
    st.subheader("Test set (used once), threshold chosen on validation")
    st.dataframe(pd.DataFrame(meta["test_metrics"]).T.round(3), width="stretch")
    st.subheader("Sensitivity test (validation): with vs without borderline features")
    st.dataframe(pd.DataFrame(meta["sensitivity_val"]).T.round(3), width="stretch")
    st.caption(f'Final model: {meta["model"]}, {meta["params"]}, feature set: {meta["feature_set"]}.')
