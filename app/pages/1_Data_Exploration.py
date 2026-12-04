import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]  # app/ and repo root

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st

from src.pipeline import CATEGORICAL, MISSING_FLAGS, NUMERIC, OTHER_FLAGS, SKEWED
from utils import load_sample

st.title("1. Data exploration")
df = load_sample()
y = df["denied"]
st.caption(f"Stratified sample of the cleaned training set: {len(df):,} rows, {df.shape[1] - 1} features. "
           "Full analysis: notebooks/eda.ipynb")

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Denial rate", f"{y.mean():.1%}")
c3.metric("Features", df.shape[1] - 1)

tab1, tab2, tab3, tab4 = st.tabs(["Summary statistics", "Numeric feature", "Categorical feature", "Correlation"])
num_cols = SKEWED + NUMERIC

with tab1:
    stats = df[num_cols].describe().T
    stats["missing_%"] = df[num_cols].isna().mean() * 100
    st.dataframe(stats.round(2), width="stretch")
    st.dataframe(df[num_cols].groupby(y).median().T.rename(columns={0: "median approved", 1: "median denied"}),
                 width="stretch")

with tab2:
    col = st.selectbox("Feature", num_cols)
    log = st.checkbox("Log10 scale (values > 0)", value=col in SKEWED)
    s = np.log10(df[col].where(df[col] > 0)) if log else df[col]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(x=s, hue=y.map({0: "Approved", 1: "Denied"}), stat="density", common_norm=False,
                 element="step", bins=50, ax=ax)
    ax.set_xlabel(f"log10 {col}" if log else col)
    st.pyplot(fig)
    st.caption("Each class is normalised separately, so shapes are comparable despite the 13% denial rate.")

with tab3:
    col = st.selectbox("Feature", CATEGORICAL + OTHER_FLAGS + MISSING_FLAGS)
    t = y.groupby(df[col].fillna(-1)).agg(denial_rate="mean", n="size")
    t = t[t["n"] >= 30]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(t.index.astype(str), t["denial_rate"])
    ax.axhline(y.mean(), ls="--", c="grey", label="overall")
    ax.set_ylabel("Denial rate"); ax.legend(); ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)
    st.dataframe(t.round(3), width="stretch")
    st.caption("-1 = unknown (exempt reporter). Groups with fewer than 30 rows are hidden.")

with tab4:
    cols = num_cols + MISSING_FLAGS + OTHER_FLAGS + ["denied"]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), k=1), cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax)
    st.pyplot(fig)
    st.caption("Spearman (rank) correlation: robust to skewed money variables and banded DTI.")
