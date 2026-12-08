"""Page 4: Galeri Kesalahan — inspect worst over/under-predictions with group & error filters."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.app_pages.common import (
    get_project_artifacts,
    render_page_header,
    require_artifacts_or_stop,
    style_altair_dark,
)
from src.config import TARGET_COL

PAGE_SIZE = 10


def render() -> None:
    require_artifacts_or_stop()
    render_page_header(
        "Galeri kesalahan prediksi Residual MLP pada locked test split: inspeksi over-prediction, "
        "under-prediction, dukungan grup komposisi, dan perbandingan dengan Gradient Boosting."
    )

    art = get_project_artifacts()
    test_preds: pd.DataFrame = art["test_preds"].copy()

    # Filters
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 1.0])
    with f1:
        direction = st.selectbox(
            "Arah Kesalahan:",
            options=["Semua", "Over-prediction (Pred > Aktual)", "Under-prediction (Pred < Aktual)"],
        )
    with f2:
        support_opts = sorted(test_preds["group_support_bucket"].unique().tolist())
        sel_support = st.multiselect("Dukungan Ukuran Grup:", options=support_opts, default=support_opts)
    with f3:
        regime_opts = [
            "< 10 K (Low-Tc)",
            "10–30 K (Conventional)",
            "30–77 K (Intermediate)",
            ">= 77 K (High-Tc / LN2)",
        ]
        sel_regimes = st.multiselect("Rentang Suhu Aktual:", options=regime_opts, default=regime_opts)
    with f4:
        max_abs = float(test_preds["residual_mlp_abs_error"].max())
        min_abs_err = st.slider(
            "Error Absolut Min (K):",
            min_value=0.0,
            max_value=float(round(max_abs, 1)),
            value=10.0 if max_abs >= 10.0 else 0.0,
            step=1.0,
        )

    filtered = test_preds[
        test_preds["group_support_bucket"].isin(sel_support)
        & test_preds["temp_regime"].isin(sel_regimes)
        & (test_preds["residual_mlp_abs_error"] >= min_abs_err)
    ].copy()

    if direction.startswith("Over-prediction"):
        filtered = filtered[filtered["residual_mlp_error"] > 0]
    elif direction.startswith("Under-prediction"):
        filtered = filtered[filtered["residual_mlp_error"] < 0]

    sort_mode = st.radio(
        "Urutkan sampel berdasarkan:",
        options=["Error Absolut Terbesar", "Over-prediction Terbesar", "Under-prediction Terbesar"],
        horizontal=True,
    )
    if sort_mode == "Error Absolut Terbesar":
        filtered = filtered.sort_values("residual_mlp_abs_error", ascending=False)
    elif sort_mode == "Over-prediction Terbesar":
        filtered = filtered.sort_values("residual_mlp_error", ascending=False)
    else:
        filtered = filtered.sort_values("residual_mlp_error", ascending=True)

    if filtered.empty:
        st.warning("Tidak ada sampel error yang sesuai filter. Turunkan batas error absolut atau perluas filter.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sampel Cocok Filter", f"{len(filtered):,}")
    k2.metric("Mean |Error| Filter", f"{filtered['residual_mlp_abs_error'].mean():.2f} K")
    k3.metric("Maks |Error| Filter", f"{filtered['residual_mlp_abs_error'].max():.2f} K")
    over_pct = 100.0 * (filtered["residual_mlp_error"] > 0).mean()
    k4.metric("Porsi Over-prediction", f"{over_pct:.1f}%")

    # Visual plot of filtered errors
    plot_src = filtered.head(1000).copy()
    plot_src["arah"] = plot_src["residual_mlp_error"].apply(
        lambda e: "Over-prediction" if e > 0 else "Under-prediction"
    )
    err_scatter = (
        alt.Chart(plot_src)
        .mark_circle(size=40, opacity=0.72)
        .encode(
            x=alt.X(f"{TARGET_COL}:Q", title="Suhu Aktual (K)"),
            y=alt.Y("residual_mlp_error:Q", title="Error = Prediksi - Aktual (K)"),
            color=alt.Color(
                "arah:N",
                title="Arah Kesalahan",
                scale=alt.Scale(
                    domain=["Over-prediction", "Under-prediction"],
                    range=["#F59E0B", "#FB7185"],
                ),
            ),
            tooltip=[
                "material:N",
                "element_set:N",
                "group_id:N",
                "group_size:Q",
                f"{TARGET_COL}:Q",
                "pred_residual_mlp:Q",
                "pred_gbdt:Q",
                "residual_mlp_error:Q",
            ],
        )
    )
    zero_line = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#94A3B8", strokeDash=[5, 4]).encode(y="y:Q")
    st.altair_chart(
        style_altair_dark((err_scatter + zero_line).properties(title="Peta Sampel Kesalahan Terfilter"), height=300),
        use_container_width=True,
    )

    # Paginated table
    total_pages = max(1, (len(filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
    page_num = st.number_input("Halaman Tabel:", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (int(page_num) - 1) * PAGE_SIZE
    page_df = filtered.iloc[start_idx : start_idx + PAGE_SIZE]

    display_cols = [
        "row_index",
        "material",
        "element_set",
        "group_id",
        "group_size",
        "number_of_elements",
        TARGET_COL,
        "pred_residual_mlp",
        "pred_gbdt",
        "residual_mlp_error",
        "residual_mlp_abs_error",
    ]
    renamed = page_df[display_cols].rename(
        columns={
            "row_index": "Idx",
            "material": "Material",
            "element_set": "Unsur",
            "group_id": "Grup",
            "group_size": "Ukuran",
            "number_of_elements": "El",
            TARGET_COL: "Aktual (K)",
            "pred_residual_mlp": "ResMLP (K)",
            "pred_gbdt": "GBDT (K)",
            "residual_mlp_error": "Error (K)",
            "residual_mlp_abs_error": "|Error| (K)",
        }
    )
    st.caption(f"Menampilkan baris {start_idx + 1}–{start_idx + len(page_df)} dari {len(filtered):,} sampel (Halaman {page_num}/{total_pages}).")
    table_h = (len(renamed) + 1) * 35 + 8
    st.dataframe(renamed, use_container_width=True, hide_index=True, height=table_h)

    st.download_button(
        label="Unduh Daftar Kesalahan Terfilter (CSV)",
        data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="galeri_kesalahan_terfilter.csv",
        mime="text/csv",
    )
