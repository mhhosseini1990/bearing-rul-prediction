"""Streamlit entry point for prediction and research results."""
import os
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dashboard import research_views as views  # noqa: E402
from dashboard.application_views import predictor_view, research_view  # noqa: E402

PHASE9 = Path(os.environ.get("BEARING_RUL_PHASE9_DIR", ROOT / "outputs/phase_9"))
st.set_page_config(page_title="Bearing RUL Predictor", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer { max-width: 1440px; padding-top: 2rem; }
[data-testid="stMetric"] {
    background: #fff; padding: 14px 16px; border: 1px solid #dfe7ef;
    border-radius: 10px; height: 100%;
}
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
[data-testid="stSidebar"] { border-right: 1px solid #dfe7ef; }
</style>
""", unsafe_allow_html=True)

st.sidebar.header("Bearing RUL")
page = st.sidebar.radio("Application pages", ("RUL Predictor", "Research & Results"), key="research_page",
                        label_visibility="collapsed")
if page == "RUL Predictor":
    predictor_view()
else:
    research_view(*views.cached_evaluation(PHASE9, views.directory_version(PHASE9)))
