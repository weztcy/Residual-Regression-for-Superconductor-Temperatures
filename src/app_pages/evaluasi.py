"""Page 2: Evaluasi — side-by-side baselines, Residual MLP, interactive segment filters & residuals."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error

from src.app_pages.common import (
    get_project_artifacts,
    render_page_header,
    require_artifacts_or_stop,
    style_altair_dark,
)
from src.config import ROOT_DIR, TARGET_COL

MODEL_PRED_COL = {
    "Median Baseline": "pred_median",
    "Ridge": "pred_ridge",
    "Gradient Boosting": "pred_gbdt",
    "Plain MLP": "pred_plain_mlp",
    "Residual MLP": "pred_residual_mlp",
}


def compute_subset_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    n = len(y_true)
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "medae": None, "r2": None, "bias": None}
    return {
        "n": int(n),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "medae": round(float(median_absolute_error(y_true, y_pred)), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4) if n >= 2 and np.std(y_true) > 0 else None,
        "bias": round(float(np.mean(y_pred - y_true)), 3),
    }


def render() -> None:
    require_artifacts_or_stop()
    render_page_header(
        "Evaluasi komparatif Residual MLP dan seluruh baseline pada locked test split, "
        "lengkap dengan filter model, rentang suhu, dan jumlah unsur."
    )

    art = get_project_artifacts()
    summary = art["summary"]
    overall_df: pd.DataFrame = art["metrics_overall"]
    ablation_df: pd.DataFrame = art["ablation"]
    history_df: pd.DataFrame = art["history"]
    test_preds: pd.DataFrame = art["test_preds"]

    # Side-by-side overall table
    st.subheader("Perbandingan Model Keseluruhan (Train / Validation / Locked Test)")
    split_view = st.radio(
        "Pilih partisi untuk tabel ringkasan:",
        options=["test", "val", "train"],
        format_func=lambda s: {"test": "Locked Test (3.177)", "val": "Validation (3.264)", "train": "Train (14.822)"}[s],
        horizontal=True,
    )
    overall_sub = (
        overall_df[overall_df["split"] == split_view]
        .sort_values("mae")
        .rename(
            columns={
                "model": "Model",
                "n_samples": "Sampel (n)",
                "mae": "MAE (K)",
                "rmse": "RMSE (K)",
                "medae": "MedAE (K)",
                "r2": "R²",
                "mean_bias": "Mean Bias (K)",
            }
        )
    )
    st.dataframe(
        overall_sub[["Model", "Sampel (n)", "MAE (K)", "RMSE (K)", "MedAE (K)", "R²", "Mean Bias (K)"]],
        use_container_width=True,
        hide_index=True,
    )

    # Interactive segment filters on locked test
    st.subheader("Filter Evaluasi Interaktif pada Locked Test Split")
    f1, f2, f3 = st.columns([1.2, 1.4, 1.4])
    all_models = list(MODEL_PRED_COL.keys())
    with f1:
        selected_model = st.selectbox(
            "Model Utama untuk Plot Residual:",
            options=all_models,
            index=all_models.index("Residual MLP"),
        )
        compare_models = st.multiselect(
            "Model Pembanding:",
            options=all_models,
            default=["Ridge", "Gradient Boosting", "Plain MLP", "Residual MLP"],
        )
    with f2:
        regime_options = [
            "< 10 K (Low-Tc)",
            "10–30 K (Conventional)",
            "30–77 K (Intermediate)",
            ">= 77 K (High-Tc / LN2)",
        ]
        selected_regimes = st.multiselect(
            "Rentang Suhu Aktual:",
            options=regime_options,
            default=regime_options,
        )
    with f3:
        elem_options = sorted(test_preds["number_of_elements"].unique().tolist())
        selected_elems = st.multiselect(
            "Jumlah Unsur Kimia:",
            options=elem_options,
            default=elem_options,
        )

    filtered = test_preds[
        test_preds["temp_regime"].isin(selected_regimes)
        & test_preds["number_of_elements"].isin(selected_elems)
    ].copy()

    if filtered.empty or not compare_models:
        st.warning("Tidak ada data test atau model yang cocok dengan filter saat ini. Sesuaikan filter di atas.")
        return

    y_true = filtered[TARGET_COL].to_numpy()
    sel_pred = filtered[MODEL_PRED_COL[selected_model]].to_numpy()
    sel_metrics = compute_subset_metrics(y_true, sel_pred)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Sampel Terfilter", f"{sel_metrics['n']:,}")
    k2.metric(f"MAE ({selected_model})", f"{sel_metrics['mae']:.2f} K")
    k3.metric(f"RMSE ({selected_model})", f"{sel_metrics['rmse']:.2f} K")
    k4.metric(f"MedAE ({selected_model})", f"{sel_metrics['medae']:.2f} K")
    k5.metric(
        f"R² ({selected_model})",
        f"{sel_metrics['r2']:.4f}" if sel_metrics["r2"] is not None else "N/A",
    )

    # Filtered comparison table & bar chart
    comp_rows = []
    for m in compare_models:
        yp = filtered[MODEL_PRED_COL[m]].to_numpy()
        mm = compute_subset_metrics(y_true, yp)
        comp_rows.append(
            {
                "Model": m,
                "Sampel (n)": mm["n"],
                "MAE (K)": mm["mae"],
                "RMSE (K)": mm["rmse"],
                "MedAE (K)": mm["medae"],
                "R²": mm["r2"],
                "Mean Bias (K)": mm["bias"],
            }
        )
    comp_df = pd.DataFrame(comp_rows).sort_values("MAE (K)")

    c_left, c_right = st.columns(2)
    with c_left:
        bar_melt = comp_df.melt(
            id_vars=["Model"],
            value_vars=["MAE (K)", "RMSE (K)", "MedAE (K)"],
            var_name="Metrik",
            value_name="Nilai (K)",
        )
        bar_chart = (
            alt.Chart(bar_melt)
            .mark_bar()
            .encode(
                x=alt.X("Model:N", sort=comp_df["Model"].tolist(), title="Model"),
                y=alt.Y("Nilai (K):Q", title="Error (Kelvin)"),
                xOffset="Metrik:N",
                color=alt.Color(
                    "Metrik:N",
                    scale=alt.Scale(range=["#38BDF8", "#F59E0B", "#10B981"]),
                ),
                tooltip=["Model:N", "Metrik:N", "Nilai (K):Q"],
            )
            .properties(title="Perbandingan Error pada Subset Terfilter (K)")
        )
        st.altair_chart(style_altair_dark(bar_chart, height=340), use_container_width=True)

    with c_right:
        plot_df = pd.DataFrame(
            {
                "material": filtered["material"],
                "element_set": filtered["element_set"],
                "actual_K": y_true,
                "predicted_K": sel_pred,
                "residual_K": sel_pred - y_true,
                "abs_error_K": np.abs(sel_pred - y_true),
            }
        )
        if len(plot_df) > 1500:
            plot_sample = plot_df.sample(n=1500, random_state=42)
        else:
            plot_sample = plot_df

        max_lim = max(float(plot_sample["actual_K"].max()), float(plot_sample["predicted_K"].max()), 10.0) * 1.03
        diag_df = pd.DataFrame({"x": [0.0, max_lim], "y": [0.0, max_lim]})
        pts = (
            alt.Chart(plot_sample)
            .mark_circle(size=30, opacity=0.65)
            .encode(
                x=alt.X("actual_K:Q", title="Suhu Aktual (K)", scale=alt.Scale(domain=[0, max_lim])),
                y=alt.Y("predicted_K:Q", title=f"Prediksi {selected_model} (K)", scale=alt.Scale(domain=[0, max_lim])),
                color=alt.Color("abs_error_K:Q", title="|Error| (K)", scale=alt.Scale(scheme="viridis")),
                tooltip=["material:N", "actual_K:Q", "predicted_K:Q", "residual_K:Q"],
            )
        )
        line = alt.Chart(diag_df).mark_line(color="#F43F5E", strokeDash=[6, 4], strokeWidth=2).encode(x="x:Q", y="y:Q")
        scatter_chart = (pts + line).properties(title=f"Observasi vs Prediksi: {selected_model}")
        st.altair_chart(style_altair_dark(scatter_chart, height=340), use_container_width=True)

    # Residual bias plot
    res_chart = (
        alt.Chart(plot_sample)
        .mark_circle(size=26, opacity=0.58, color="#38BDF8")
        .encode(
            x=alt.X("actual_K:Q", title="Suhu Aktual (K)"),
            y=alt.Y("residual_K:Q", title="Residual = Prediksi - Aktual (K)"),
            tooltip=["material:N", "element_set:N", "actual_K:Q", "predicted_K:Q", "residual_K:Q"],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#F43F5E", strokeDash=[5, 4]).encode(y="y:Q")
    st.altair_chart(
        style_altair_dark((res_chart + zero_rule).properties(title=f"Distribusi Residual {selected_model} terhadap Suhu Aktual"), height=290),
        use_container_width=True,
    )

    # Export filtered table
    st.download_button(
        label="Unduh Hasil Subset Terfilter (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_test_predictions.csv",
        mime="text/csv",
    )

    # Ablation & Conformal section
    st.subheader("Ablasi Neural (Residual vs Plain MLP & Huber vs MSE) dan Kalibrasi Konformal")
    conf = summary["conformal_calibration"]
    st.info(
        f"Kalibrasi Interval Prediksi 90% (hanya pada Validation): q90 = ±{conf['q90_abs_error_K']:.2f} K | "
        f"Coverage Validation = {conf['val_empirical_coverage']*100:.2f}% | "
        f"Coverage Locked Test = {conf['test_empirical_coverage']*100:.2f}%."
    )
    ablation_view = ablation_df[
        [
            "run_id",
            "model_type",
            "loss_name",
            "hidden_dim",
            "depth",
            "dropout",
            "best_epoch",
            "val_mae",
            "test_mae",
            "test_rmse",
            "test_r2",
            "is_selected_residual",
        ]
    ].rename(
        columns={
            "run_id": "Run ID",
            "model_type": "Arsitektur",
            "loss_name": "Loss",
            "hidden_dim": "Dim",
            "depth": "Blok",
            "dropout": "Drop",
            "best_epoch": "Epoch",
            "val_mae": "Val MAE",
            "test_mae": "Test MAE",
            "test_rmse": "Test RMSE",
            "test_r2": "Test R²",
            "is_selected_residual": "Terpilih",
        }
    )
    st.dataframe(ablation_view, use_container_width=True, hide_index=True)

    with st.expander("Pratinjau Grafik Pelatihan & Segmen PNG"):
        p1 = ROOT_DIR / "figures" / "kurva-training.png"
        p2 = ROOT_DIR / "figures" / "mae-per-segmen.png"
        if p1.exists() and p2.exists():
            g1, g2 = st.columns(2)
            g1.image(str(p1), caption="kurva-training.png", use_container_width=True)
            g2.image(str(p2), caption="mae-per-segmen.png", use_container_width=True)
        else:
            st.write(f"Epoch log tersedia: {len(history_df):,} baris.")
