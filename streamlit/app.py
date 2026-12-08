"""Multipage Streamlit entry point for Residual Regression for Superconductor Temperatures."""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


from __future__ import annotations

import streamlit as st

from src.app_pages import demo, evaluasi, galeri_kesalahan, ikhtisar
from src.app_pages.common import inject_custom_css
from src.config import PROJECT_TITLE

st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

pages = [
    st.Page(ikhtisar.render, title="Ikhtisar", icon="📊", url_path="ikhtisar", default=True),
    st.Page(evaluasi.render, title="Evaluasi", icon="📈", url_path="evaluasi"),
    st.Page(demo.render, title="Demo", icon="🧪", url_path="demo"),
    st.Page(galeri_kesalahan.render, title="Galeri Kesalahan", icon="🔍", url_path="galeri-kesalahan"),
]

with st.sidebar:
    st.markdown(f"### {PROJECT_TITLE}")
    st.caption("Prediksi suhu kritis (K) dari 81 deskriptor material dengan split bebas kebocoran komposisi.")

nav = st.navigation(pages)
nav.run()
