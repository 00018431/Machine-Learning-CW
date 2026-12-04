"""Shared loaders for the Streamlit app. Reads the files saved by notebooks/modelling.ipynb (Section 9)."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))          # makes `src` importable (needed to load the saved pipelines)

DISCLAIMER = ("Academic project on public 2025 HMDA data for New York. Estimates are statistical associations, "
              "not credit decisions, and must not be used to approve or deny anyone.")


@st.cache_data
def load_sample():
    """20,000-row stratified sample of the cleaned TRAINING set (features + 'denied')."""
    return pd.read_csv(ROOT / "data" / "processed" / "app_sample.csv")


@st.cache_data
def load_test_predictions():
    return pd.read_csv(ROOT / "data" / "processed" / "test_predictions.csv")


@st.cache_data
def load_importance():
    return pd.read_csv(ROOT / "data" / "processed" / "permutation_importance.csv", index_col=0)


@st.cache_data
def load_metadata():
    return json.loads((ROOT / "models" / "metadata.json").read_text())


@st.cache_resource
def load_model(name):
    return joblib.load(ROOT / "models" / f"{name}.joblib")
