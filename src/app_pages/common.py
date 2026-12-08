"""Shared cached loaders, dark theme helpers, and error handling for Streamlit pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.config import PROJECT_TITLE, ROOT_DIR, get_artifacts_dir
from src.inference import LoadedPredictor, load_residual_predictor
from src.utils import json_load, safe_read_csv

DARK_CHART_BG = "#111827"
DARK_GRID = "#1E293B"
DARK_TEXT = "#E2E8F0"


def inject_custom_css() -> None:
    """Apply clean dark-theme styling without horizontal overflow."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8;
            font-size: 0.86rem;
        }
        [data-testid="stMetricValue"] {
            color: #F8FAFC;
        }
        .section-card {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_altair_dark(chart: alt.TopLevelMixin, height: int = 340) -> alt.TopLevelMixin:
    """Apply consistent dark theme to an Altair chart."""
    return (
        chart.properties(height=height, background=DARK_CHART_BG)
        .configure_view(stroke="#1E293B", fill=DARK_CHART_BG)
        .configure_axis(
            gridColor=DARK_GRID,
            domainColor="#334155",
            tickColor="#475569",
            labelColor=DARK_TEXT,
            titleColor=DARK_TEXT,
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=DARK_TEXT,
            titleColor=DARK_TEXT,
            fillColor="#0F172A",
            strokeColor="#334155",
            padding=8,
            cornerRadius=6,
        )
        .configure_title(color="#F8FAFC", fontSize=14, anchor="start")
    )


def check_required_artifacts() -> list[Path]:
    """Return any missing required processed, model, or metric files."""
    art = get_artifacts_dir(smoke=False)
    required = [
        art / "processed" / "data_manifest.json",
        art / "processed" / "eda_summary.json",
        art / "processed" / "feature_schema.json",
        art / "processed" / "split_assignments.csv",
        art / "processed" / "demo_examples.json",
        art / "models" / "residual_mlp_best.pt",
        art / "models" / "scaler.joblib",
        art / "metrics" / "experiment_summary.json",
        art / "metrics" / "metrics_overall.csv",
        art / "metrics" / "metrics_segmented.csv",
        art / "metrics" / "training_history.csv",
        art / "metrics" / "neural_ablation.csv",
        art / "metrics" / "test_predictions.csv",
    ]
    return [p for p in required if not p.exists()]


def require_artifacts_or_stop() -> None:
    """Display actionable setup instructions and stop page execution if artifacts are missing."""
    missing = check_required_artifacts()
    if missing:
        st.error(
            f"Artefak proyek belum lengkap ({len(missing)} file tidak ditemukan). "
            "Jalankan pipeline persiapan dan pelatihan terlebih dahulu dari root proyek:"
        )
        st.code(
            "python -m src.data_prep\npython -m src.train_eval\npython -m scripts.export_charts",
            language="bash",
        )
        with st.expander("Daftar file yang belum tersedia"):
            for p in missing:
                st.write(f"- `{p.relative_to(ROOT_DIR)}`")
        st.stop()


@st.cache_data(show_spinner=False)
def load_json_cached(path_str: str) -> Any:
    """Cached UTF-8 JSON loader."""
    return json_load(Path(path_str))


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str) -> pd.DataFrame:
    """Cached UTF-8 CSV loader."""
    return safe_read_csv(Path(path_str))


@st.cache_resource(show_spinner="Memuat checkpoint Residual MLP dan scaler...")
def load_predictor_cached() -> LoadedPredictor:
    """Cached Residual MLP checkpoint + StandardScaler loader for Demo page."""
    return load_residual_predictor(smoke=False)


def get_project_artifacts() -> dict[str, Any]:
    """Load all standard project JSON and CSV artifacts via Streamlit cache."""
    art = get_artifacts_dir(smoke=False)
    return {
        "manifest": load_json_cached(str(art / "processed" / "data_manifest.json")),
        "eda": load_json_cached(str(art / "processed" / "eda_summary.json")),
        "schema": load_json_cached(str(art / "processed" / "feature_schema.json")),
        "demo_examples": load_json_cached(str(art / "processed" / "demo_examples.json")),
        "assignments": load_csv_cached(str(art / "processed" / "split_assignments.csv")),
        "summary": load_json_cached(str(art / "metrics" / "experiment_summary.json")),
        "metrics_overall": load_csv_cached(str(art / "metrics" / "metrics_overall.csv")),
        "metrics_segmented": load_csv_cached(str(art / "metrics" / "metrics_segmented.csv")),
        "history": load_csv_cached(str(art / "metrics" / "training_history.csv")),
        "ablation": load_csv_cached(str(art / "metrics" / "neural_ablation.csv")),
        "test_preds": load_csv_cached(str(art / "metrics" / "test_predictions.csv")),
    }


def render_page_header(subtitle: str) -> None:
    """Render standardized project title and page subtitle."""
    st.title(PROJECT_TITLE)
    st.caption(subtitle)
