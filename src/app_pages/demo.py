"""Page 3: Demo — interactive inference using saved Residual MLP checkpoint & batch CSV validation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_pages.common import (
    get_project_artifacts,
    load_predictor_cached,
    render_page_header,
    require_artifacts_or_stop,
)

MAX_BATCH_ROWS = 5000


def render() -> None:
    require_artifacts_or_stop()
    render_page_header(
        "Demo interaktif menggunakan checkpoint Residual MLP dan StandardScaler tersimpan. "
        "Mendukung contoh material uji maupun unggah CSV batch berisikan 81 deskriptor numerik."
    )

    art = get_project_artifacts()
    schema = art["schema"]
    examples = art["demo_examples"]
    predictor = load_predictor_cached()
    feature_names: list[str] = schema["feature_names"]
    meta = predictor.model_meta
    conf = predictor.conformal_meta

    st.markdown(
        f"""
        <div class="section-card">
        <b>Checkpoint Aktif:</b> <code>residual_mlp_best.pt</code> ({meta.get('run_id', 'ResidualMLP')}) ·
        <b>Perangkat Inferensi:</b> <code>{predictor.device}</code> ·
        <b>Fitur Input:</b> {len(feature_names)} deskriptor numerik ·
        <b>Band Konformal 90%:</b> ±{conf.get('q90_abs_error_K', 0.0):.2f} K
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Pilih Mode Input Demo:",
        options=["Contoh Material Tersimpan", "Unggah CSV Batch (81 Fitur)"],
        horizontal=True,
    )

    if mode == "Contoh Material Tersimpan":
        labels = [ex["label"] for ex in examples]
        selected_label = st.selectbox("Pilih Material dari Split Evaluasi:", options=labels, index=0)
        chosen = next(ex for ex in examples if ex["label"] == selected_label)

        c_info1, c_info2, c_info3 = st.columns(3)
        c_info1.metric("Formula Material", chosen["material"], f"Split: {chosen['split']}")
        c_info2.metric("Jumlah Unsur", f"{chosen['number_of_elements']} unsur", f"Grup: {chosen['group_id']}")
        c_info3.metric("Suhu Kritis Aktual", f"{chosen['critical_temp']:.2f} K", "Ground truth uji")

        feat_df = pd.DataFrame([chosen["features"]], columns=feature_names)

        with st.expander("Lihat 12 Deskriptor Material Utama (dari 81 Fitur)"):
            preview_cols = [
                "number_of_elements",
                "mean_atomic_mass",
                "wtd_mean_atomic_mass",
                "mean_fie",
                "mean_atomic_radius",
                "mean_Density",
                "mean_ElectronAffinity",
                "mean_FusionHeat",
                "mean_ThermalConductivity",
                "wtd_mean_ThermalConductivity",
                "mean_Valence",
                "wtd_mean_Valence",
            ]
            st.dataframe(feat_df[preview_cols].round(4), use_container_width=True, hide_index=True)

        run_clicked = st.button("Jalankan Prediksi Residual MLP", type="primary")
        if run_clicked or st.session_state.get("demo_last_label") != selected_label:
            pred_out = predictor.predict_df(feat_df)
            st.session_state["demo_last_label"] = selected_label
            st.session_state["demo_last_pred"] = pred_out.iloc[0].to_dict()

        pred_row = st.session_state["demo_last_pred"]
        pred_k = float(pred_row["predicted_critical_temp_K"])
        low_k = float(pred_row["interval_90_low_K"])
        high_k = float(pred_row["interval_90_high_K"])
        abs_err = abs(pred_k - float(chosen["critical_temp"]))

        r1, r2, r3 = st.columns(3)
        r1.metric("Prediksi Residual MLP", f"{pred_k:.2f} K")
        r2.metric("Interval Konformal 90%", f"{low_k:.2f} – {high_k:.2f} K")
        r3.metric("Selisih terhadap Aktual", f"{abs_err:.2f} K")

        st.caption(
            f"Komposisi himpunan unsur: `{chosen['element_set']}` · Split: `{chosen['split']}`. "
            "Prediksi dihasilkan langsung oleh pipeline `load_residual_predictor()`."
        )

    else:
        st.subheader("Inferensi Batch via CSV (81 Kolom Fitur)")
        st.markdown(
            f"Unggah file CSV UTF-8 dengan tepat **{len(feature_names)} kolom fitur numerik** "
            f"sesuai urutan skema (maksimum **{MAX_BATCH_ROWS:,} baris**, tanpa `NaN`/`Inf`)."
        )

        sample_batch_df = pd.DataFrame([ex["features"] for ex in examples], columns=feature_names)
        d1, d2 = st.columns(2)
        d1.download_button(
            label="Unduh Contoh Batch CSV (8 Material)",
            data=sample_batch_df.to_csv(index=False).encode("utf-8"),
            file_name="contoh_batch_81_fitur.csv",
            mime="text/csv",
        )
        d2.download_button(
            label="Unduh Template Header CSV (81 Fitur)",
            data=sample_batch_df.iloc[:1].to_csv(index=False).encode("utf-8"),
            file_name="template_81_fitur.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Pilih file CSV input (81 deskriptor):", type=["csv"])
        if uploaded is not None:
            if uploaded.size == 0:
                st.error("File CSV yang diunggah kosong (0 byte).")
                return
            try:
                raw_df = pd.read_csv(uploaded, encoding="utf-8")
            except UnicodeDecodeError:
                st.error("Format encoding tidak valid. Pastikan file CSV menggunakan UTF-8.")
                return
            except Exception as exc:
                st.error(f"Gagal membaca CSV: {exc}")
                return

            if raw_df.empty:
                st.error("CSV tidak memiliki baris data untuk diprediksi.")
                return
            if len(raw_df) > MAX_BATCH_ROWS:
                st.error(
                    f"Jumlah baris ({len(raw_df):,}) melebihi batas maksimum batch ({MAX_BATCH_ROWS:,} baris)."
                )
                return

            try:
                preds = predictor.predict_df(raw_df)
            except ValueError as val_err:
                st.error(f"Validasi skema input gagal: {val_err}")
                return

            result_df = pd.concat([preds, raw_df[["number_of_elements", "mean_atomic_mass", "mean_ThermalConductivity"]]], axis=1)
            b1, b2, b3 = st.columns(3)
            b1.metric("Baris Diprediksi", f"{len(result_df):,}")
            b2.metric("Mean Prediksi Tc", f"{result_df['predicted_critical_temp_K'].mean():.2f} K")
            b3.metric("Rentang Prediksi Tc", f"{result_df['predicted_critical_temp_K'].min():.1f} – {result_df['predicted_critical_temp_K'].max():.1f} K")

            st.dataframe(result_df.round(4), use_container_width=True, hide_index=True)
            full_export = pd.concat([preds, raw_df[feature_names]], axis=1)
            st.download_button(
                label="Unduh Hasil Prediksi Batch (CSV)",
                data=full_export.to_csv(index=False).encode("utf-8"),
                file_name="batch_predictions_kelvin.csv",
                mime="text/csv",
            )
