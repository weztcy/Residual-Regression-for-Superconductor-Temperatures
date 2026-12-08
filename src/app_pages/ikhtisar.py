"""Page 1: Ikhtisar — dataset profile, group splits, audit checks, and target distribution."""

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
from src.config import ROOT_DIR, TARGET_COL


def render() -> None:
    require_artifacts_or_stop()
    render_page_header(
        "Ikhtisar dataset material superkonduktor, protokol split berbasis komposisi (70/15/15), "
        "audit korespondensi & kebocoran, serta distribusi suhu kritis dalam Kelvin."
    )

    art = get_project_artifacts()
    manifest = art["manifest"]
    eda = art["eda"]
    assign_df: pd.DataFrame = art["assignments"]

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Entri Material", f"{eda['total_rows']:,}", "0 nilai hilang / non-hingga")
    c2.metric("Deskriptor Numerik", f"{eda['num_features']}", "Target: critical_temp (K)")
    c3.metric(
        "Grup Komposisi",
        f"{manifest['grouping_audit']['final_connected_groups']:,}",
        f"{manifest['grouping_audit']['unique_materials']:,} formula unik",
    )
    leak_free = manifest["leakage_verification"]["leakage_free"]
    c4.metric(
        "Kebocoran Lintas-Split",
        "0 Grup" if leak_free else "TERDETEKSI",
        "Unsur + formula + fitur",
    )

    st.subheader("Ringkasan Split Berbasis Komposisi (Train / Validation / Test)")
    split_rows = []
    for split_name in ("train", "val", "test"):
        p = eda["split_profiles"][split_name]
        split_rows.append(
            {
                "Split": split_name.upper(),
                "Jumlah Baris": p["n_rows"],
                "Porsi Baris (%)": round(p["row_share"] * 100, 2),
                "Jumlah Grup": p["n_groups"],
                "Porsi Grup (%)": round(p["group_share"] * 100, 2),
                "Formula Unik": p["n_unique_materials"],
                "Mean Tc (K)": p["target_mean_K"],
                "Median Tc (K)": p["target_median_K"],
                "Std Tc (K)": p["target_std_K"],
                "Rentang Tc (K)": f"{p['target_min_K']:.3f} – {p['target_max_K']:.1f}",
            }
        )
    st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Distribusi Suhu Kritis per Split (K)")
        chart_hist = (
            alt.Chart(assign_df)
            .transform_bin("tc_bin", field=TARGET_COL, bin=alt.Bin(maxbins=30))
            .mark_bar(opacity=0.65)
            .encode(
                x=alt.X("tc_bin:Q", title="Suhu Kritis (K)"),
                x2="tc_bin_end:Q",
                y=alt.Y("count():Q", stack=None, title="Jumlah Material"),
                color=alt.Color(
                    "split:N",
                    title="Split",
                    scale=alt.Scale(
                        domain=["train", "val", "test"],
                        range=["#38BDF8", "#F59E0B", "#10B981"],
                    ),
                ),
                tooltip=["split:N", "count():Q"],
            )
            .properties(title="Histogram Suhu Kritis (critical_temp) per Split")
        )
        st.altair_chart(style_altair_dark(chart_hist, height=340), use_container_width=True)

    with col_right:
        st.subheader("Profil Jumlah Unsur per Split")
        elem_counts = (
            assign_df.groupby(["split", "number_of_elements"])
            .size()
            .reset_index(name="count")
        )
        elem_totals = elem_counts.groupby("split")["count"].transform("sum")
        elem_counts["share_pct"] = (100.0 * elem_counts["count"] / elem_totals).round(2)
        chart_elem = (
            alt.Chart(elem_counts)
            .mark_bar()
            .encode(
                x=alt.X("number_of_elements:O", title="Jumlah Unsur Kimia"),
                y=alt.Y("share_pct:Q", title="Proporsi Sampel (%)"),
                xOffset="split:N",
                color=alt.Color(
                    "split:N",
                    title="Split",
                    scale=alt.Scale(
                        domain=["train", "val", "test"],
                        range=["#38BDF8", "#F59E0B", "#10B981"],
                    ),
                ),
                tooltip=["split:N", "number_of_elements:O", "count:Q", "share_pct:Q"],
            )
            .properties(title="Proporsi Jumlah Unsur per Split")
        )
        st.altair_chart(style_altair_dark(chart_elem, height=340), use_container_width=True)

    st.subheader("Verifikasi Integritas Data, SHA-256 & Audit Konflik Suhu")
    col_a, col_b = st.columns(2)
    with col_a:
        sha_rows = [
            {
                "File Sumber": fname,
                "SHA-256 Aktual": info["actual_sha256"][:20] + "...",
                "Status": "COCOK" if info["matched"] else "GAGAL",
            }
            for fname, info in manifest["source_sha256"].items()
        ]
        st.dataframe(pd.DataFrame(sha_rows), use_container_width=True, hide_index=True)

        corr = manifest["correspondence_audit"]
        st.markdown(
            f"""
            <div class="section-card">
            <b>Audit Korespondensi (train.csv ↔ unique_m.csv):</b><br>
            • Jumlah baris identik: <b>{corr['row_count_train']:,}</b> vs <b>{corr['row_count_unique_m']:,}</b><br>
            • Selisih maksimum target per indeks: <b>{corr['max_target_abs_diff']:.1e} K</b><br>
            • Ketidakcocokan <code>number_of_elements</code>: <b>{corr['number_of_elements_mismatch_count']}</b> baris<br>
            • Selisih maksimum <code>mean_atomic_mass</code> terhitung: <b>{corr['mean_atomic_mass_max_abs_diff']:.4f}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        conf = manifest["conflict_audit"]
        st.markdown(
            f"""
            <div class="section-card">
            <b>Audit Formula Identik & Konflik Suhu Pengukuran:</b><br>
            • Formula berulang: <b>{conf['duplicate_material_formulas']:,}</b> formula ({conf['duplicate_material_extra_rows']:,} baris ekstra)<br>
            • Formula dengan variasi <i>T<sub>c</sub></i>: <b>{conf['conflicting_temp_materials']:,}</b> (median spread <b>{conf['median_material_temp_spread_K']:.2f} K</b>, maks <b>{conf['max_material_temp_spread_K']:.1f} K</b>)<br>
            • Vektor 81 fitur identik berulang: <b>{conf['duplicate_feature_hashes']:,}</b> grup hash<br>
            • Kebijakan: seluruh pengukuran berulang dipertahankan untuk mencerminkan variasi kondisi eksperimen dan dikunci dalam satu partisi agar 0 kebocoran.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Pratinjau Grafik PNG Resmi (figures/)"):
        v1 = ROOT_DIR / "figures" / "distribusi-suhu.png"
        v2 = ROOT_DIR / "figures" / "profil-grup.png"
        if v1.exists() and v2.exists():
            g1, g2 = st.columns(2)
            g1.image(str(v1), caption="distribusi-suhu.png", use_container_width=True)
            g2.image(str(v2), caption="profil-grup.png", use_container_width=True)
        else:
            st.info("Grafik PNG belum diekspor. Jalankan `python -m scripts.export_charts`.")
