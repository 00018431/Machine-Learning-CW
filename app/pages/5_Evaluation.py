import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]  # app/ and repo root

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score,
                             roc_curve)

from utils import load_importance, load_metadata, load_test_predictions

st.title("5. Evaluation (test set)")
meta = load_metadata()
pred = load_test_predictions()
y = pred["y_true"]

name = st.selectbox("Model", ["hgb", "rf", "logreg"],
                    format_func={"hgb": "HistGradientBoosting (final)", "rf": "Random Forest",
                                 "logreg": "Logistic Regression"}.get)
p = pred[f"p_{name}"]
default_thr = meta["threshold"] if name == "hgb" else meta["test_metrics"][name]["threshold"]
thr = st.slider("Decision threshold", 0.01, 0.99, float(round(default_thr, 2)), 0.01,
                help=f"Chosen on validation for recall {meta['target_recall']:.0%}: {default_thr:.3f}")
yhat = (p >= thr).astype(int)

tab_m, tab_c, tab_f, tab_i = st.tabs(["Metrics", "Curves", "Fairness", "Feature importance"])

with tab_m:
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    m = {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
         "Recall": tp / (tp + fn), "Precision": tp / max(tp + fp, 1), "Specificity": tn / (tn + fp),
         "F1": 2 * tp / max(2 * tp + fp + fn, 1)}
    cols = st.columns(6)
    for c, (k, v) in zip(cols, m.items()):
        c.metric(k, f"{v:.3f}")
    st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual approved", "Actual denied"],
                              columns=["Predicted approved", "Predicted denied"]), width="stretch")
    st.caption("PR-AUC and ROC-AUC do not depend on the threshold; the other metrics do.")

with tab_c:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    prec, rec, _ = precision_recall_curve(y, p)
    axes[0].plot(rec, prec); axes[0].axhline(y.mean(), ls="--", c="grey", label="baseline")
    axes[0].scatter([m["Recall"]], [m["Precision"]], c="red", zorder=3, label="current threshold")
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision"); axes[0].set_title("Precision-recall"); axes[0].legend()
    fpr, tpr, _ = roc_curve(y, p)
    axes[1].plot(fpr, tpr); axes[1].plot([0, 1], [0, 1], ls="--", c="grey")
    axes[1].scatter([1 - m["Specificity"]], [m["Recall"]], c="red", zorder=3)
    axes[1].set_xlabel("False-positive rate"); axes[1].set_ylabel("Recall (TPR)"); axes[1].set_title("ROC")
    st.pyplot(fig)

with tab_f:
    st.markdown("Protected attributes were **never model inputs**; they are used here only to audit errors.")
    attr = st.selectbox("Group by", ["derived_race", "derived_ethnicity", "derived_sex", "applicant_age"])
    g = pred[attr].astype(str).replace({"8888": "Not applicable (8888)"})
    d = pd.DataFrame({"g": g, "y": y, "pred": yhat})
    t = d.groupby("g").apply(lambda s: pd.Series({
        "n": len(s), "actual_denial_rate": s["y"].mean(), "selection_rate": s["pred"].mean(),
        "FNR": ((s["pred"] == 0) & (s["y"] == 1)).sum() / max((s["y"] == 1).sum(), 1),
        "FPR": ((s["pred"] == 1) & (s["y"] == 0)).sum() / max((s["y"] == 0).sum(), 1)}), include_groups=False)
    t["n"] = t["n"].astype(int)
    t = t.sort_values("n", ascending=False)
    st.dataframe(t.round(3), width="stretch")
    st.caption("FNR = share of real denials the model missed; FPR = share of approvals wrongly flagged. "
               "Groups under 200 rows give unstable rates.")
    st.bar_chart(t[t["n"] >= 200][["FNR", "FPR"]])

with tab_i:
    imp = load_importance().head(15).iloc[::-1]
    st.bar_chart(imp["mean_drop"], horizontal=True)
    st.caption("Permutation importance of the final model on the test set: drop in PR-AUC when one feature is "
               "shuffled. Association, not causation.")
