import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]  # app/ and repo root

import pandas as pd
import streamlit as st

from src.pipeline import BORDERLINE_CATS, MISSING_FLAGS, build_preprocessor
from utils import load_sample

st.title("2. Preprocessing choices")
st.markdown("""
Cleaning (fixed, row-wise, `src/cleaning.py`): leakage fields removed, protected attributes kept out of the model,
"Exempt"/1111 codes converted to missing, impossible values set to missing, missing flags created.

Preprocessing (learned from training data only, `src/pipeline.py`): choose the options below.
They are used by page 3.
""")

kind = st.radio("Model family", ["linear", "tree"], horizontal=True,
                format_func=lambda k: {"linear": "Linear (impute + log + scale + one-hot)",
                                       "tree": "Tree (impute + one-hot, no scaling)"}[k])
drop_borderline = st.toggle("Remove borderline features (sensitivity test)", value=False,
                            help=f"Removes {', '.join(BORDERLINE_CATS + MISSING_FLAGS)}: they may partly "
                                 "reflect early denial rather than the applicant (leakage audit).")
min_frequency = st.slider("Pool category codes seen fewer than N times as 'infrequent'", 10, 500, 50, step=10)

st.session_state["prep"] = {"kind": kind, "drop_borderline": drop_borderline, "min_frequency": min_frequency}

df = load_sample()
X = df.drop(columns="denied")
pre = build_preprocessor(kind, use_missing_flags=not drop_borderline, min_frequency=min_frequency,
                         drop_borderline=drop_borderline).fit(X)
names = pre.get_feature_names_out()
Xt = pd.DataFrame(pre.transform(X.head(5)), columns=names)

c1, c2 = st.columns(2)
c1.metric("Raw features", X.shape[1])
c2.metric("Model inputs after preprocessing", len(names))
st.subheader("First 5 rows after preprocessing")
st.dataframe(Xt.round(3), width="stretch")
with st.expander("All model inputs"):
    st.write(list(names))
