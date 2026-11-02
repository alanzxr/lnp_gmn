"""Export all web dashboard figures, legends, dataset descriptions, sample scales, and filter conditions to PDF (White-Background Print Edition)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from src.sc_tce_platform.empirical_analysis import save_empirical_bundle


def _clean_mojibake(text: Any) -> str:
    if pd.isna(text):
        return "—"
    s = str(text)
    return (
        s.replace("¥ìg", "μg")
        .replace("¡¾", "±")
        .replace("¥ã", "γ")
        .replace("Ã—", "×")
    )


def _load_bundle() -> dict[str, Any]:
    pkl_path = "data/processed/empirical_bundle.pkl"
    if os.path.exists(pkl_path):
        try:
            b = joblib.load(pkl_path)
            if (
                "df_im_sc_cohorts" in b
                and "df_hsc_atlas" in b
                and len(b["df_hsc_atlas"]) == 27
            ):
                return b
        except Exception:
            pass
    return save_empirical_bundle(output_path=pkl_path)


def _style_pdf_fig(
    fig: go.Figure,
    width: int,
    height: int,
    bottom_margin: int = 82,
    top_margin: int = 32,
    left_margin: int = 50,
    right_margin: int = 22,
    legend_y: float = -0.18,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title_text="",
        width=width,
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(
            family="PingFang SC, Hiragino Sans GB, Microsoft YaHei, Inter, sans-serif",
            size=10.5,
            color="#0f172a",
        ),
        margin=dict(l=left_margin, r=right_margin, t=top_margin, b=bottom_margin),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(248, 250, 252, 0.96)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(size=9.8, color="#0f172a"),
        ),
    )
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            ann.font = dict(size=10.8, color="#0f172a")
    fig.update_xaxes(
        gridcolor="#e2e8f0",
        linecolor="#94a3b8",
        linewidth=1,
        mirror=True,
        zeroline=False,
        title_standoff=6,
        tickfont=dict(color="#1e293b"),
        title_font=dict(color="#0f172a", size=10.5),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#e2e8f0",
        linecolor="#94a3b8",
        linewidth=1,
        mirror=True,
        zeroline=False,
        title_standoff=6,
        tickfont=dict(color="#1e293b"),
        title_font=dict(color="#0f172a", size=10.5),
        automargin=True,
    )
    if fig.layout.legend.title.text is None:
        fig.layout.legend.title.text = ""
    for k in fig.layout:
        if k.startswith("xaxis") or k.startswith("yaxis"):
            ax = fig.layout[k]
            if ax.title.text is None:
                ax.title.text = ""
    return fig


def _fig_to_div(fig: go.Figure, width: int, height: int) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        default_width=f"{width}px",
        default_height=f"{height}px",
        config={"displayModeBar": False, "responsive": False},
    )


def _df_to_html_table(
    df: pd.DataFrame, max_rows: int | None = None, compact: bool = False, dense: bool = False
) -> str:
    work = df.head(max_rows).copy() if max_rows else df.copy()
    for col in work.columns:
        if pd.api.types.is_float_dtype(work[col]):
            work[col] = work[col].map(lambda v: "—" if pd.isna(v) else f"{v:.3g}")
        else:
            work[col] = work[col].map(_clean_mojibake)
    if dense:
        cls = "audit-table compact-table dense-table"
    elif compact:
        cls = "audit-table compact-table"
    else:
        cls = "audit-table"
    return work.to_html(index=False, classes=cls, border=0, escape=False)


def generate_dashboard_pdf(
    output_pdf_path: str = "exports/SC_vs_IM_4Comp_mRNA_InVivo_Report.pdf",
    strict_named_peg: bool = True,
    max_size_cut: float = 100.0,
    max_pdi_cut: float = 0.20,
    min_ee_cut: float = 75.0,
    focus_core_range: bool = True,
) -> Path:
    """Build all dashboard figures and metadata and export to a multi-page white-background landscape PDF."""
    bundle = _load_bundle()
    df_atlas: pd.DataFrame = bundle["df_atlas"]
    df_lnpdb_dedup: pd.DataFrame = bundle["df_lnpdb_dedup"]
    df_witten_4comp: pd.DataFrame = bundle["df_witten_4comp"]
    df_im_mrna_invivo: pd.DataFrame = bundle["df_im_mrna_invivo"]
    df_hsc_atlas: pd.DataFrame = bundle["df_hsc_atlas"]
    df_atlas_sc_im_quant: pd.DataFrame = bundle["df_atlas_sc_im_quant"]
    df_assay_methods: pd.DataFrame = bundle["df_assay_methods"]
    df_pk_routes: pd.DataFrame = bundle["df_pk_routes"]
    df_im_sc_cohorts: pd.DataFrame = bundle["df_im_sc_cohorts"]
    df_7gate_audit: pd.DataFrame = bundle.get("df_7gate_audit", pd.DataFrame())
    df_gate6_dedup_audit: pd.DataFrame = bundle.get("df_gate6_dedup_audit", pd.DataFrame())
    df_master_lineage: pd.DataFrame = bundle.get("df_master_lineage", pd.DataFrame())

    df_atlas_sc_im = df_atlas[df_atlas["route"].isin(["Subcutaneous", "Intramuscular"])].copy()

    if strict_named_peg:
        df_im_active = df_im_mrna_invivo[
            ~df_im_mrna_invivo["PEG_name"].astype(str).str.lower().isin(["unknown", "none", "nan"])
        ].copy()
    else:
        df_im_active = df_im_mrna_invivo.copy()

    # Extract IV 4-component (>0), pure mRNA, In Vivo cohorts across ATLAS, LNPDB, Witten 2024, and LNP_HSC_ATLAS_2025
    sc_sub = df_atlas_sc_im[df_atlas_sc_im["route"] == "Subcutaneous"].copy()
    im_sub = df_atlas_sc_im[df_atlas_sc_im["route"] == "Intramuscular"].copy()
    iv_atlas_sub = df_atlas[df_atlas["route"] == "Intravenous"].copy()
    iv_lnpdb_sub = df_lnpdb_dedup[
        (df_lnpdb_dedup["Route_of_administration"] == "intravenous")
        & (df_lnpdb_dedup["Cargo"] == "mRNA")
    ].copy()
    iv_witten_sub = df_witten_4comp[
        (df_witten_4comp["Route_of_administration"] == "intravenous")
        & (df_witten_4comp["Cargo"] == "mRNA")
    ].copy()
    iv_hsc_sub = df_hsc_atlas.copy()

    n_sc_atlas = int(len(sc_sub))
    n_im_atlas = int(len(im_sub))
    n_im_lnpdb_witten = int(len(df_im_active))
    n_im_lnpdb_all = int(len(df_im_mrna_invivo))
    n_im_merged = n_im_atlas + n_im_lnpdb_witten
    n_im_merged_all = n_im_atlas + n_im_lnpdb_all

    n_iv_atlas = int(len(iv_atlas_sub))
    n_iv_lnpdb = int(len(iv_lnpdb_sub))
    n_iv_witten = int(len(iv_witten_sub))
    n_iv_hsc = int(len(iv_hsc_sub))
    n_iv_merged = n_iv_atlas + n_iv_lnpdb + n_iv_witten + n_iv_hsc

    n_total_sc_im_iv = n_sc_atlas + n_im_merged + n_iv_merged
    n_total_sc_im_iv_all = n_sc_atlas + n_im_merged_all + n_iv_merged

    filtered_atlas = df_atlas_sc_im[
        (df_atlas_sc_im["size_nm_obs"] <= max_size_cut)
        & (df_atlas_sc_im["pdi_obs"].isna() | (df_atlas_sc_im["pdi_obs"] <= max_pdi_cut))
        & (df_atlas_sc_im["ee_pct_obs"].isna() | (df_atlas_sc_im["ee_pct_obs"] >= min_ee_cut))
    ].copy()
    n_sc_pass = int((filtered_atlas["route"] == "Subcutaneous").sum())
    n_im_pass = int((filtered_atlas["route"] == "Intramuscular").sum())

    # Build unified_ratio_rows (df_all_ratios) merging ATLAS + LNPDB + Witten across SC, IM, and IV
    unified_ratio_rows = []
    for _, r in sc_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/LNP_ATLAS.csv",
            "processed_table": "df_atlas_sc_im",
            "used_in_charts": "图1A, 图1B, 图1C, 图2A–2D",
            "short_group": f"SC 皮下<br>(n={n_sc_atlas})",
            "route": "SC",
            "record_id": r["record_id"],
            "il_name": str(r["ionizable_lipid"]),
            "hl_name": str(r["helper_lipid"]),
            "chol_name": str(r["sterol_lipid"]),
            "peg_name": str(r["peg_lipid"]),
            "molar_ratio_str": str(r["molar_ratio_str"]),
            "il_mol_pct": float(r["il_mol_pct"]),
            "hl_mol_pct": float(r["hl_mol_pct"]),
            "chol_mol_pct": float(r["chol_mol_pct"]),
            "peg_mol_pct": float(r["peg_mol_pct"]),
            "size_nm": r["size_nm_obs"],
            "ee_pct": r["ee_pct_obs"],
            "pdi": r["pdi_obs"],
            "zeta_mv": r["zeta_mv_obs"],
            "source_ref": str(r["publication_id"]),
        })
    for _, r in im_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/LNP_ATLAS.csv",
            "processed_table": "df_atlas_sc_im",
            "used_in_charts": "图1A, 图1B, 图1C, 图2A–2D",
            "short_group": f"IM 肌注<br>(n={n_im_merged})",
            "route": "IM",
            "record_id": r["record_id"],
            "il_name": str(r["ionizable_lipid"]),
            "hl_name": str(r["helper_lipid"]),
            "chol_name": str(r["sterol_lipid"]),
            "peg_name": str(r["peg_lipid"]),
            "molar_ratio_str": str(r["molar_ratio_str"]),
            "il_mol_pct": float(r["il_mol_pct"]),
            "hl_mol_pct": float(r["hl_mol_pct"]),
            "chol_mol_pct": float(r["chol_mol_pct"]),
            "peg_mol_pct": float(r["peg_mol_pct"]),
            "size_nm": r["size_nm_obs"],
            "ee_pct": r["ee_pct_obs"],
            "pdi": r["pdi_obs"],
            "zeta_mv": r["zeta_mv_obs"],
            "source_ref": str(r["publication_id"]),
        })
    for _, r in df_im_active.iterrows():
        is_witten = "WITTEN" in str(r["dataset_source"]).upper()
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/WITTEN_NATBIOTECH_2024.csv" if is_witten else "data/raw/LNPDB.csv",
            "processed_table": "df_im_active",
            "used_in_charts": "图1A, 图1B, 图1C, 图3C",
            "short_group": f"IM 肌注<br>(n={n_im_merged})",
            "route": "IM",
            "record_id": str(r["LNP_ID"]),
            "il_name": str(r["IL_name"]),
            "hl_name": str(r["HL_name"]),
            "chol_name": "Cholesterol",
            "peg_name": str(r["PEG_name"]),
            "molar_ratio_str": str(r["molar_ratio_str"]),
            "il_mol_pct": float(r["il_mol_pct"]),
            "hl_mol_pct": float(r["hl_mol_pct"]),
            "chol_mol_pct": float(r["chol_mol_pct"]),
            "peg_mol_pct": float(r["peg_mol_pct"]),
            "size_nm": np.nan,
            "ee_pct": np.nan,
            "pdi": np.nan,
            "zeta_mv": np.nan,
            "source_ref": str(r["publication_id"]),
        })
    for _, r in iv_atlas_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/LNP_ATLAS.csv",
            "processed_table": "df_atlas[Intravenous]",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": f"IV 静注<br>(n={n_iv_merged})",
            "route": "IV",
            "record_id": r["record_id"],
            "il_name": str(r["ionizable_lipid"]),
            "hl_name": str(r["helper_lipid"]),
            "chol_name": str(r["sterol_lipid"]),
            "peg_name": str(r["peg_lipid"]),
            "molar_ratio_str": str(r["molar_ratio_str"]),
            "il_mol_pct": float(r["il_mol_pct"]),
            "hl_mol_pct": float(r["hl_mol_pct"]),
            "chol_mol_pct": float(r["chol_mol_pct"]),
            "peg_mol_pct": float(r["peg_mol_pct"]),
            "size_nm": r["size_nm_obs"],
            "ee_pct": r["ee_pct_obs"],
            "pdi": r["pdi_obs"],
            "zeta_mv": r["zeta_mv_obs"],
            "source_ref": str(r["publication_id"]),
        })
    for _, r in iv_lnpdb_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/LNPDB.csv",
            "processed_table": "df_lnpdb_dedup[intravenous]",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": f"IV 静注<br>(n={n_iv_merged})",
            "route": "IV",
            "record_id": str(r["LNP_ID"]),
            "il_name": str(r["IL_name"]),
            "hl_name": str(r["HL_name"]),
            "chol_name": "Cholesterol",
            "peg_name": str(r["PEG_name"]),
            "molar_ratio_str": str(r["molar_ratio_str"]),
            "il_mol_pct": float(r["il_mol_pct"]),
            "hl_mol_pct": float(r["hl_mol_pct"]),
            "chol_mol_pct": float(r["chol_mol_pct"]),
            "peg_mol_pct": float(r["peg_mol_pct"]),
            "size_nm": np.nan,
            "ee_pct": np.nan,
            "pdi": np.nan,
            "zeta_mv": np.nan,
            "source_ref": str(r["publication_id"]),
        })
    for _, r in iv_witten_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/WITTEN_NATBIOTECH_2024.csv",
            "processed_table": "df_witten_4comp[intravenous]",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": f"IV 静注<br>(n={n_iv_merged})",
            "route": "IV",
            "record_id": str(r["LNP_ID"]),
            "il_name": str(r["IL_name"]),
            "hl_name": str(r["HL_name"]),
            "chol_name": "Cholesterol",
            "peg_name": str(r["PEG_name"]),
            "molar_ratio_str": str(r["molar_ratio_str"]),
            "il_mol_pct": float(r["il_mol_pct"]),
            "hl_mol_pct": float(r["hl_mol_pct"]),
            "chol_mol_pct": float(r["chol_mol_pct"]),
            "peg_mol_pct": float(r["peg_mol_pct"]),
            "size_nm": np.nan,
            "ee_pct": np.nan,
            "pdi": np.nan,
            "zeta_mv": np.nan,
            "source_ref": str(r["publication_id"]),
        })
    for _, r in iv_hsc_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/LNP_HSC_ATLAS_2025.csv",
            "processed_table": "df_hsc_atlas[intravenous]",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": f"IV 静注<br>(n={n_iv_merged})",
            "route": "IV",
            "record_id": str(r["LNP_ID"]),
            "il_name": str(r["IL_name"]),
            "hl_name": str(r["HL_name"]),
            "chol_name": str(r["Chol_name"]),
            "peg_name": str(r["PEG_name"]),
            "molar_ratio_str": str(r["molar_ratio_str"]),
            "il_mol_pct": float(r["il_mol_pct"]),
            "hl_mol_pct": float(r["hl_mol_pct"]),
            "chol_mol_pct": float(r["chol_mol_pct"]),
            "peg_mol_pct": float(r["peg_mol_pct"]),
            "size_nm": np.nan,
            "ee_pct": np.nan,
            "pdi": np.nan,
            "zeta_mv": np.nan,
            "source_ref": str(r["publication_id"]),
        })
    df_all_ratios = pd.DataFrame(unified_ratio_rows)

    sc_grp_key = f"SC 皮下<br>(n={n_sc_atlas})"
    im_grp_key = f"IM 肌注<br>(n={n_im_merged})"
    iv_grp_key = f"IV 静注<br>(n={n_iv_merged})"

    # ==========================================================================
    # FIGURE 1A (MERGED ATLAS + LNPDB + WITTEN + HSC_ATLAS BY ROUTE: SC vs IM vs IV)
    # ==========================================================================
    fig_1a = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=(
            "1. 可电离脂质 IL (mol%)",
            "2. 辅助脂质 HL (mol%)",
            "3. 胆固醇 Chol (mol%)",
            "4. PEG-脂质 (mol%)",
        ),
        horizontal_spacing=0.055,
    )
    group_specs = [
        (
            sc_grp_key,
            f"SC 皮下注射 (ATLAS合并, n={n_sc_atlas})",
            "#059669",
            "rgba(5, 150, 105, 0.16)",
            5.6,
            0.85,
        ),
        (
            im_grp_key,
            f"IM 肌肉注射 (ATLAS+LNPDB+Witten合并, n={n_im_merged}: ATLAS {n_im_atlas}+LNPDB 223+Witten 18)",
            "#0284c7",
            "rgba(2, 132, 199, 0.16)",
            4.5,
            0.70,
        ),
        (
            iv_grp_key,
            f"IV 静脉注射 (四库合并, n={n_iv_merged}: ATLAS {n_iv_atlas}+LNPDB {n_iv_lnpdb}+Witten {n_iv_witten}+HSC {n_iv_hsc})",
            "#d97706",
            "rgba(217, 119, 6, 0.16)",
            3.6,
            0.52,
        ),
    ]
    comp_cols = [
        ("il_mol_pct", "摩尔比 (mol%)", 1),
        ("hl_mol_pct", "", 2),
        ("chol_mol_pct", "", 3),
        ("peg_mol_pct", "", 4),
    ]
    for c_col, c_title, col_idx in comp_cols:
        for s_grp, full_lbl, clr, fill_clr, pt_sz, pt_op in group_specs:
            sub_g = df_all_ratios[df_all_ratios["short_group"] == s_grp]
            if c_col == "peg_mol_pct" and focus_core_range:
                sub_g = sub_g[sub_g["peg_mol_pct"] <= 10.5]
            fig_1a.add_trace(
                go.Box(
                    x=sub_g["short_group"],
                    y=sub_g[c_col],
                    name=full_lbl,
                    legendgroup=s_grp,
                    showlegend=(col_idx == 1),
                    boxpoints="all",
                    jitter=0.44,
                    pointpos=0.0,
                    boxmean=True,
                    marker=dict(
                        size=pt_sz,
                        color=clr,
                        opacity=pt_op,
                        line=dict(width=0.45, color="#0f172a"),
                    ),
                    line=dict(color=clr, width=1.8),
                    fillcolor=fill_clr,
                ),
                row=1,
                col=col_idx,
            )
        fig_1a.update_xaxes(tickangle=0, tickfont=dict(size=9.3, color="#0f172a"), row=1, col=col_idx)
        fig_1a.update_yaxes(title_text=c_title, row=1, col=col_idx)
        if col_idx in (1, 3):
            fig_1a.update_yaxes(dtick=10, row=1, col=col_idx)
            fig_1a.add_hline(
                y=50.0,
                line_dash="dash",
                line_color="#ef4444",
                line_width=2.0,
                row=1,
                col=col_idx,
            )
    _style_pdf_fig(fig_1a, width=1020, height=345, bottom_margin=76, top_margin=32, legend_y=-0.19)
    for col_idx in (1, 3):
        fig_1a.add_annotation(
            x=sc_grp_key,
            y=50.0,
            text="<b>50%</b>",
            showarrow=False,
            yshift=8,
            font=dict(size=9.5, color="#dc2626"),
            row=1,
            col=col_idx,
        )
    div_1a = _fig_to_div(fig_1a, 1020, 345)

    # ==========================================================================
    # FIGURE 1B & FIGURE 1C (MERGED SC vs IM vs IV)
    # ==========================================================================
    df_norm_r = df_all_ratios.copy()
    df_norm_r["norm_ratio"] = (
        df_norm_r["il_mol_pct"].round(1).astype(str)
        + " : "
        + df_norm_r["hl_mol_pct"].round(1).astype(str)
        + " : "
        + df_norm_r["chol_mol_pct"].round(1).astype(str)
        + " : "
        + df_norm_r["peg_mol_pct"].map(lambda v: f"{v:.2f}")
    )
    norm_grp = (
        df_norm_r.groupby(["route", "norm_ratio"], as_index=False)
        .agg(
            n=("record_id", "count"),
            il_pct=("il_mol_pct", "mean"),
            hl_pct=("hl_mol_pct", "mean"),
            chol_pct=("chol_mol_pct", "mean"),
            peg_pct=("peg_mol_pct", "mean"),
            size_med=("size_nm", "median"),
            ee_med=("ee_pct", "median"),
            hl_mode=("hl_name", lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else ""),
            peg_mode=("peg_name", lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else ""),
        )
    )
    clean_specs = [
        ("IM", "34.1 : 15.6 : 45.4 : 4.88", "🔵 [IM·主流] 34.1:15.6:45.4:4.88"),
        ("IV", "35.0 : 16.0 : 46.5 : 2.50", "🟠 [IV·主流] 35.0:16.0:46.5:2.50"),
        ("IM", "35.0 : 16.0 : 46.5 : 2.50", "🔵 [IM·主流] 35.0:16.0:46.5:2.50"),
        ("SC", "38.5 : 17.6 : 41.2 : 2.75", "🟢 [SC·主力] 38.5:17.6:41.2:2.75"),
        ("IM", "40.0 : 30.0 : 28.5 : 1.50", "🔵 [IM·主流] 40.0:30.0:28.5:1.50"),
        ("IV", "50.0 : 10.0 : 38.5 : 1.50", "🟠 [IV·主流] 50.0:10.0:38.5:1.50"),
        ("IM", "50.0 : 10.0 : 38.5 : 1.50", "🔵 [IM·主流] 50.0:10.0:38.5:1.50"),
        ("IM", "40.0 : 10.0 : 48.0 : 2.00", "🔵 [配对3·IM] 40.0:10.0:48.0:2.00"),
        ("SC", "40.0 : 10.0 : 48.0 : 2.00", "🟢 [配对3·SC] 40.0:10.0:48.0:2.00"),
        ("IM", "45.0 : 10.0 : 42.5 : 2.50", "🔵 [配对2·IM] 45.0:10.0:42.5:2.50"),
        ("SC", "45.0 : 10.0 : 42.5 : 2.50", "🟢 [配对2·SC] 45.0:10.0:42.5:2.50"),
        ("IM", "46.3 : 9.4 : 42.7 : 1.60", "🔵 [配对1·IM] 46.3:9.4:42.7:1.60"),
        ("SC", "46.3 : 9.4 : 42.7 : 1.60", "🟢 [配对1·SC] 46.3:9.4:42.7:1.60"),
    ]
    stack_rows = []
    for r_t, n_str, lbl_prefix in clean_specs:
        m_row = norm_grp[(norm_grp["route"] == r_t) & (norm_grp["norm_ratio"] == n_str)]
        if len(m_row) > 0:
            r0 = m_row.iloc[0]
            sz_txt = f"{r0['size_med']:.1f} nm" if pd.notna(r0["size_med"]) else "仅测体内表达"
            ee_txt = f"{r0['ee_med']:.1f}%" if pd.notna(r0["ee_med"]) else "未测"
            stack_rows.append({
                "y_label": f"{lbl_prefix} (n={int(r0['n'])})",
                "il_pct": float(r0["il_pct"]),
                "hl_pct": float(r0["hl_pct"]),
                "chol_pct": float(r0["chol_pct"]),
                "peg_pct": float(r0["peg_pct"]),
                "hover_detail": f"代表脂质: {r0['hl_mode']} / {r0['peg_mode']} | 中位粒径: {sz_txt} | 中位包封率: {ee_txt}",
            })
    for g_key, g_lbl in [
        (iv_grp_key, f"★ [全组均值·IV] 合并库 (n={n_iv_merged})"),
        (im_grp_key, f"★ [全组均值·IM] 合并库 (n={n_im_merged})"),
        (sc_grp_key, f"★ [全组均值·SC] 合并库 (n={n_sc_atlas})"),
    ]:
        sub_m = df_all_ratios[df_all_ratios["short_group"] == g_key]
        tot_m = (
            sub_m["il_mol_pct"].mean()
            + sub_m["hl_mol_pct"].mean()
            + sub_m["chol_mol_pct"].mean()
            + sub_m["peg_mol_pct"].mean()
        )
        sz_m = sub_m["size_nm"].median()
        ee_m = sub_m["ee_pct"].median()
        stack_rows.append({
            "y_label": g_lbl,
            "il_pct": float(sub_m["il_mol_pct"].mean() / tot_m * 100.0),
            "hl_pct": float(sub_m["hl_mol_pct"].mean() / tot_m * 100.0),
            "chol_pct": float(sub_m["chol_mol_pct"].mean() / tot_m * 100.0),
            "peg_pct": float(sub_m["peg_mol_pct"].mean() / tot_m * 100.0),
            "hover_detail": (
                f"ATLAS实测中位粒径: {sz_m:.1f} nm | 中位 EE: {ee_m:.1f}%"
                if pd.notna(sz_m)
                else "合并小鼠体内实测记录"
            ),
        })
    stack_df = pd.DataFrame(stack_rows)

    fig_1b = go.Figure()
    for comp_key, comp_label, comp_color, txt_clr in [
        ("il_pct", "第1组分: IL (mol%)", "#0284c7", "#ffffff"),
        ("hl_pct", "第2组分: HL (mol%)", "#f59e0b", "#0f172a"),
        ("chol_pct", "第3组分: Chol (mol%)", "#7c3aed", "#ffffff"),
        ("peg_pct", "第4组分: PEG (mol%)", "#10b981", "#0f172a"),
    ]:
        fig_1b.add_trace(
            go.Bar(
                y=stack_df["y_label"],
                x=stack_df[comp_key],
                name=comp_label,
                orientation="h",
                marker=dict(color=comp_color, line=dict(width=0.7, color="#ffffff")),
                text=stack_df[comp_key].map(lambda v: f"{v:.1f}%" if v >= 6.5 else ""),
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=8.8, color=txt_clr),
            )
        )
    fig_1b.update_layout(
        barmode="stack",
        xaxis_title="四组分摩尔百分比 (0–100 mol%)",
        yaxis_title_text="",
        yaxis=dict(categoryorder="array", categoryarray=stack_df["y_label"].tolist(), tickfont=dict(size=9.0, color="#0f172a")),
    )
    fig_1b.update_xaxes(range=[0, 100.5])
    _style_pdf_fig(fig_1b, width=545, height=445, bottom_margin=78, top_margin=14, left_margin=10, right_margin=14, legend_y=-0.15)
    div_1b = _fig_to_div(fig_1b, 545, 445)

    # Fig 1C (Merged SC vs IM vs IV)
    df_all_ratios["hl_cat"] = np.where(
        df_all_ratios["hl_name"].str.upper().str.contains("DOPE"),
        "DOPE (不饱和磷脂)",
        np.where(
            df_all_ratios["hl_name"].str.upper().str.contains("DSPC"),
            "DSPC (饱和磷脂)",
            "DOTAP / 其他",
        ),
    )

    def classify_peg(p_str: str) -> str:
        u = str(p_str).upper()
        if "CERAMIDE" in u:
            return "Ceramide-PEG2000"
        if "ALC-0159" in u:
            return "C14 ALC-0159"
        if any(k in u for k in ["C14", "DMG", "DMPE"]):
            return "C14 DMG/DMPE/C14-PEG"
        if any(k in u for k in ["DSPE", "DSG", "DPG", "DOG"]):
            return "C16/C18 长链 PEG"
        return "其他/未具名 PEG"

    df_all_ratios["peg_cat"] = df_all_ratios["peg_name"].map(classify_peg)

    fig_1c = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("辅助脂质 (HL) 占比", "PEG-脂质占比"),
        horizontal_spacing=0.13,
    )
    hl_colors = {
        "DOPE (不饱和磷脂)": ("#f59e0b", "#0f172a"),
        "DSPC (饱和磷脂)": ("#0284c7", "#ffffff"),
        "DOTAP / 其他": ("#7c3aed", "#ffffff"),
    }
    hl_ct = df_all_ratios.groupby(["short_group", "hl_cat"])["record_id"].count().unstack(fill_value=0)
    hl_pct_df = hl_ct.div(hl_ct.sum(axis=1), axis=0) * 100.0
    grp_order = [sc_grp_key, im_grp_key, iv_grp_key]
    hl_pct_df = hl_pct_df.reindex(grp_order)
    hl_ct = hl_ct.reindex(grp_order)
    for hl_k, (clr, t_clr) in hl_colors.items():
        if hl_k in hl_pct_df.columns:
            vals = hl_pct_df[hl_k]
            cnts = hl_ct[hl_k]
            fig_1c.add_trace(
                go.Bar(
                    x=hl_pct_df.index,
                    y=vals,
                    name=f"HL: {hl_k}",
                    marker=dict(color=clr, line=dict(width=0.6, color="#ffffff")),
                    text=[f"{v:.0f}% (n={c})" if v >= 9 else "" for v, c in zip(vals, cnts)],
                    textposition="inside",
                    textfont=dict(size=8.8, color=t_clr),
                ),
                row=1,
                col=1,
            )
    peg_colors = {
        "C14 DMG/DMPE/C14-PEG": ("#059669", "#ffffff"),
        "C14 ALC-0159": ("#34d399", "#0f172a"),
        "Ceramide-PEG2000": ("#0d9488", "#ffffff"),
        "C16/C18 长链 PEG": ("#e11d48", "#ffffff"),
        "其他/未具名 PEG": ("#64748b", "#ffffff"),
    }
    peg_ct = df_all_ratios.groupby(["short_group", "peg_cat"])["record_id"].count().unstack(fill_value=0)
    peg_pct_df = peg_ct.div(peg_ct.sum(axis=1), axis=0) * 100.0
    peg_pct_df = peg_pct_df.reindex(grp_order)
    peg_ct = peg_ct.reindex(grp_order)
    for peg_k, (clr, t_clr) in peg_colors.items():
        if peg_k in peg_pct_df.columns:
            vals = peg_pct_df[peg_k]
            cnts = peg_ct[peg_k]
            fig_1c.add_trace(
                go.Bar(
                    x=peg_pct_df.index,
                    y=vals,
                    name=f"PEG: {peg_k}",
                    marker=dict(color=clr, line=dict(width=0.6, color="#ffffff")),
                    text=[f"{v:.0f}% (n={c})" if v >= 9 else "" for v, c in zip(vals, cnts)],
                    textposition="inside",
                    textfont=dict(size=8.6, color=t_clr),
                ),
                row=1,
                col=2,
            )
    fig_1c.update_layout(barmode="stack")
    fig_1c.update_xaxes(tickangle=0, tickfont=dict(size=9.0, color="#0f172a"), row=1, col=1)
    fig_1c.update_xaxes(tickangle=0, tickfont=dict(size=9.0, color="#0f172a"), row=1, col=2)
    fig_1c.update_yaxes(title_text="样本占比 (%)", range=[0, 105], row=1, col=1)
    fig_1c.update_yaxes(range=[0, 105], row=1, col=2)
    _style_pdf_fig(fig_1c, width=460, height=445, bottom_margin=108, top_margin=30, legend_y=-0.16)
    div_1c = _fig_to_div(fig_1c, 460, 445)

    # ==========================================================================
    # FIGURE 2A
    # ==========================================================================
    fig_2a = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=(
            f"粒径 Size (nm) [虚线={max_size_cut:.0f}nm]",
            f"包封率 EE (%) [虚线={min_ee_cut:.0f}%]",
            f"PDI [虚线={max_pdi_cut:.2f}]",
            "Zeta (mV) [SC=9, IM=25]",
        ),
        horizontal_spacing=0.055,
    )
    phys_specs = [
        ("size_nm_obs", "Size (nm)", max_size_cut, 1),
        ("ee_pct_obs", "EE (%)", min_ee_cut, 2),
        ("pdi_obs", "PDI", max_pdi_cut, 3),
        ("zeta_mv_obs", "Zeta (mV)", 0.0, 4),
    ]
    for p_col, p_title, thresh_val, col_idx in phys_specs:
        for r_code, r_zh, r_clr, r_fill, r_sym in [
            ("Subcutaneous", "SC 皮下注射", "#059669", "rgba(5, 150, 105, 0.16)", "diamond"),
            ("Intramuscular", "IM 肌肉注射", "#0284c7", "rgba(2, 132, 199, 0.16)", "circle"),
        ]:
            sub_p = df_atlas_sc_im[
                (df_atlas_sc_im["route"] == r_code) & df_atlas_sc_im[p_col].notna()
            ].copy()
            fig_2a.add_trace(
                go.Box(
                    x=[r_zh] * len(sub_p),
                    y=sub_p[p_col],
                    name=r_zh,
                    legendgroup=r_code,
                    showlegend=(col_idx == 1),
                    boxpoints="all",
                    jitter=0.42,
                    pointpos=0.0,
                    boxmean=True,
                    marker=dict(size=6.0, symbol=r_sym, color=r_clr, opacity=0.86, line=dict(width=0.7, color="#0f172a")),
                    line=dict(color=r_clr, width=1.7),
                    fillcolor=r_fill,
                ),
                row=1,
                col=col_idx,
            )
        fig_2a.add_hline(y=thresh_val, line_dash="dash", line_color="#d97706", row=1, col=col_idx)
        fig_2a.update_yaxes(title_text=p_title if col_idx == 1 else "", row=1, col=col_idx)
    _style_pdf_fig(fig_2a, width=1020, height=300, bottom_margin=65, top_margin=30, legend_y=-0.16)
    div_2a = _fig_to_div(fig_2a, 1020, 300)

    # ==========================================================================
    # FIGURE 2B & FIGURE 2C
    # ==========================================================================
    plot_pool = df_atlas_sc_im.dropna(subset=["size_nm_obs", "ee_pct_obs"]).copy()
    plot_pool["hl_short"] = np.where(
        plot_pool["helper_lipid"].astype(str).str.upper().str.contains("DSPC"),
        "DSPC",
        "DOPE",
    )
    plot_pool["route_hl_group"] = np.where(
        plot_pool["route"] == "Subcutaneous",
        "SC 皮下 · " + plot_pool["hl_short"],
        "IM 肌注 · " + plot_pool["hl_short"],
    )
    fig_2b = go.Figure()
    series_2b = [
        ("SC 皮下 · DSPC", "#059669", "diamond", 12, 1.5),
        ("SC 皮下 · DOPE", "#10b981", "diamond-tall", 12, 1.5),
        ("IM 肌注 · DSPC", "#0284c7", "circle", 9.0, 0.8),
        ("IM 肌注 · DOPE", "#d97706", "square", 8.5, 0.8),
    ]
    for grp_name, clr, sym, sz_m, lw in series_2b:
        sub_df = plot_pool[plot_pool["route_hl_group"] == grp_name]
        if len(sub_df) == 0:
            continue
        fig_2b.add_trace(
            go.Scatter(
                x=sub_df["size_nm_obs"],
                y=sub_df["ee_pct_obs"],
                mode="markers",
                name=f"{grp_name} (n={len(sub_df)})",
                marker=dict(size=sz_m, symbol=sym, color=clr, opacity=0.90, line=dict(width=lw, color="#0f172a")),
            )
        )
    fig_2b.add_vline(x=max_size_cut, line_dash="dash", line_color="#059669")
    fig_2b.add_hline(y=min_ee_cut, line_dash="dash", line_color="#0284c7")
    fig_2b.update_layout(xaxis_title="实测粒径 Size (nm)", yaxis_title="实测包封率 EE (%)")
    if focus_core_range:
        fig_2b.update_xaxes(range=[44, 192])
        fig_2b.update_yaxes(range=[4, 105])
    _style_pdf_fig(fig_2b, width=500, height=425, bottom_margin=90, top_margin=16, legend_y=-0.18)
    div_2b = _fig_to_div(fig_2b, 500, 425)

    ratio_ee_pool = df_atlas_sc_im.dropna(subset=["peg_mol_pct", "il_mol_pct", "ee_pct_obs", "size_nm_obs"]).copy()
    if focus_core_range:
        ratio_ee_pool = ratio_ee_pool[ratio_ee_pool["peg_mol_pct"] <= 10.5].copy()
    sc_ree = ratio_ee_pool[ratio_ee_pool["route"] == "Subcutaneous"]
    im_ree = ratio_ee_pool[ratio_ee_pool["route"] == "Intramuscular"]

    fig_2c = go.Figure()
    fig_2c.add_trace(
        go.Scatter(
            x=im_ree["peg_mol_pct"],
            y=im_ree["il_mol_pct"],
            mode="markers",
            name=f"IM 肌肉注射 (圆形, n={len(im_ree)})",
            marker=dict(
                size=np.clip(im_ree["size_nm_obs"] / 9.0, 7.5, 15.5),
                symbol="circle",
                color=im_ree["ee_pct_obs"],
                colorscale="RdYlGn",
                cmin=20,
                cmax=98,
                opacity=0.88,
                line=dict(width=1.0, color="#334155"),
                colorbar=dict(
                    title=dict(text="EE (%)", font=dict(size=10.5, color="#0f172a")),
                    tickfont=dict(color="#0f172a", size=9.5),
                    thickness=12,
                    len=0.78,
                    x=1.02,
                    y=0.52,
                ),
            ),
        )
    )
    fig_2c.add_trace(
        go.Scatter(
            x=sc_ree["peg_mol_pct"],
            y=sc_ree["il_mol_pct"],
            mode="markers",
            name=f"SC 皮下注射 (黑边菱形, n={len(sc_ree)})",
            marker=dict(
                size=13,
                symbol="diamond",
                color=sc_ree["ee_pct_obs"],
                colorscale="RdYlGn",
                cmin=20,
                cmax=98,
                opacity=0.98,
                line=dict(width=2.2, color="#0f172a"),
            ),
        )
    )
    fig_2c.update_layout(
        xaxis_title="第 4 组分 PEG-脂质摩尔比 (mol%)",
        yaxis_title="第 1 组分可电离脂质 IL 摩尔比 (mol%)",
    )
    if focus_core_range:
        fig_2c.update_xaxes(range=[0.0, 10.5])
    fig_2c.update_yaxes(range=[12, 74])
    _style_pdf_fig(fig_2c, width=500, height=425, bottom_margin=90, top_margin=16, right_margin=68, legend_y=-0.18)
    div_2c = _fig_to_div(fig_2c, 500, 425)

    # ==========================================================================
    # FIGURE 2D
    # ==========================================================================
    fig_2d = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "PEG (mol%) vs 实测包封率 EE (%)",
            "PEG (mol%) vs 实测粒径 Size (nm)",
        ),
        horizontal_spacing=0.075,
    )
    sc_d = df_atlas_sc_im[df_atlas_sc_im["route"] == "Subcutaneous"].copy()
    im_d = df_atlas_sc_im[df_atlas_sc_im["route"] == "Intramuscular"].copy()
    im_50_d = df_atlas[df_atlas["lnp_id_num"].isin([756, 757, 758, 759, 760, 761, 762])].sort_values("peg_mol_pct")
    im_35_d = df_atlas[df_atlas["lnp_id_num"].isin([772, 773, 775, 776])].sort_values("peg_mol_pct")

    fig_2d.add_trace(
        go.Scatter(
            x=im_d["peg_mol_pct"],
            y=im_d["ee_pct_obs"],
            mode="markers",
            name="IM 其他实测配方",
            legendgroup="im_other",
            marker=dict(size=7.5, color="#0284c7", symbol="circle", opacity=0.72, line=dict(width=0.6, color="#0f172a")),
        ),
        row=1,
        col=1,
    )
    fig_2d.add_trace(
        go.Scatter(
            x=im_50_d["peg_mol_pct"],
            y=im_50_d["ee_pct_obs"],
            mode="lines+markers",
            name="IM 50:10:38.5 单变量增 PEG (#756→#762)",
            legendgroup="im_50",
            line=dict(color="#e11d48", width=2.0, dash="dot"),
            marker=dict(size=8.5, color="#e11d48", symbol="triangle-down", line=dict(width=0.6, color="#0f172a")),
        ),
        row=1,
        col=1,
    )
    fig_2d.add_trace(
        go.Scatter(
            x=im_35_d["peg_mol_pct"],
            y=im_35_d["ee_pct_obs"],
            mode="lines+markers",
            name="IM 35:16:46.5 高Chol增 PEG (#772→#776)",
            legendgroup="im_35",
            line=dict(color="#d97706", width=2.0),
            marker=dict(size=9.0, color="#d97706", symbol="square", line=dict(width=0.6, color="#0f172a")),
        ),
        row=1,
        col=1,
    )
    fig_2d.add_trace(
        go.Scatter(
            x=sc_d["peg_mol_pct"],
            y=sc_d["ee_pct_obs"],
            mode="markers",
            name="SC 皮下实测配方 (n=21)",
            legendgroup="sc_all",
            marker=dict(size=11, color="#059669", symbol="diamond", line=dict(width=1.5, color="#0f172a")),
        ),
        row=1,
        col=1,
    )
    fig_2d.add_trace(
        go.Scatter(
            x=im_d["peg_mol_pct"],
            y=im_d["size_nm_obs"],
            mode="markers",
            name="IM 其他实测配方",
            legendgroup="im_other",
            showlegend=False,
            marker=dict(size=7.5, color="#0284c7", symbol="circle", opacity=0.72, line=dict(width=0.6, color="#0f172a")),
        ),
        row=1,
        col=2,
    )
    fig_2d.add_trace(
        go.Scatter(
            x=im_50_d["peg_mol_pct"],
            y=im_50_d["size_nm_obs"],
            mode="lines+markers",
            name="IM 50:10:38.5 单变量增 PEG",
            legendgroup="im_50",
            showlegend=False,
            line=dict(color="#e11d48", width=2.0, dash="dot"),
            marker=dict(size=8.5, color="#e11d48", symbol="triangle-down", line=dict(width=0.6, color="#0f172a")),
        ),
        row=1,
        col=2,
    )
    fig_2d.add_trace(
        go.Scatter(
            x=im_35_d["peg_mol_pct"],
            y=im_35_d["size_nm_obs"],
            mode="lines+markers",
            name="IM 35:16:46.5 高Chol增 PEG",
            legendgroup="im_35",
            showlegend=False,
            line=dict(color="#d97706", width=2.0),
            marker=dict(size=9.0, color="#d97706", symbol="square", line=dict(width=0.6, color="#0f172a")),
        ),
        row=1,
        col=2,
    )
    fig_2d.add_trace(
        go.Scatter(
            x=sc_d["peg_mol_pct"],
            y=sc_d["size_nm_obs"],
            mode="markers",
            name="SC 皮下实测配方",
            legendgroup="sc_all",
            showlegend=False,
            marker=dict(size=11, color="#059669", symbol="diamond", line=dict(width=1.5, color="#0f172a")),
        ),
        row=1,
        col=2,
    )
    fig_2d.add_hline(y=min_ee_cut, line_dash="dash", line_color="#0284c7", row=1, col=1)
    fig_2d.add_hline(y=max_size_cut, line_dash="dash", line_color="#059669", row=1, col=2)
    fig_2d.update_xaxes(title_text="第 4 组分 PEG 摩尔比 (mol%)", row=1, col=1)
    fig_2d.update_xaxes(title_text="第 4 组分 PEG 摩尔比 (mol%)", row=1, col=2)
    fig_2d.update_yaxes(title_text="实测包封率 EE (%)", range=[4, 105], row=1, col=1)
    fig_2d.update_yaxes(title_text="实测粒径 Size (nm)", range=[40, 200], row=1, col=2)
    _style_pdf_fig(fig_2d, width=1020, height=310, bottom_margin=72, top_margin=30, legend_y=-0.18)
    div_2d = _fig_to_div(fig_2d, 1020, 310)

    # ==========================================================================
    # FIGURE 3A & FIGURE 3B
    # ==========================================================================
    miao_df = df_atlas_sc_im_quant[
        df_atlas_sc_im_quant["publication_id"].astype(str).str.contains("s41587-019-0247-3", na=False)
    ].copy()
    miao_grp = (
        miao_df.groupby(["route", "ionizable_lipid", "molar_ratio_str"], as_index=False)
        .agg(
            n=("record_id", "count"),
            log10_med=("log10_invivo_val", "median"),
            log10_min=("log10_invivo_val", "min"),
            log10_max=("log10_invivo_val", "max"),
            rlu_max=("invivo_val", "max"),
            size_med=("size_nm_obs", "median"),
            ee_med=("ee_pct_obs", "median"),
            top_id=("record_id", "first"),
        )
        .sort_values("log10_max", ascending=True)
    )
    y_lbl_3a = []
    bar_txt_3a = []
    for _, r_m in miao_grp.iterrows():
        r_tag = "🟢[SC]" if r_m["route"] == "Subcutaneous" else "🔵[IM]"
        il_short = str(r_m["ionizable_lipid"]).replace("Custom lipid", "环状脂质").replace("-Iso5-2DC18", "")
        y_lbl_3a.append(f"{r_tag} {il_short} | {r_m['molar_ratio_str']} (n={int(r_m['n'])})")
        ee_s = f"EE {r_m['ee_med']:.0f}%" if pd.notna(r_m["ee_med"]) else "EE未测"
        bar_txt_3a.append(f"{r_m['rlu_max']:.1e} | {r_m['size_med']:.0f}nm, {ee_s}")
    miao_grp["y_lbl"] = y_lbl_3a
    miao_grp["bar_txt"] = bar_txt_3a

    fig_3a = go.Figure()
    for r_code, r_name, r_c in [
        ("Subcutaneous", "SC 皮下注射 (Miao 2019, 6h RLU)", "#059669"),
        ("Intramuscular", "IM 肌肉注射 (Miao 2019, 6h RLU)", "#0284c7"),
    ]:
        sub_m = miao_grp[miao_grp["route"] == r_code]
        fig_3a.add_trace(
            go.Bar(
                y=sub_m["y_lbl"],
                x=sub_m["log10_max"],
                name=r_name,
                orientation="h",
                marker=dict(color=r_c, opacity=0.90, line=dict(width=0.7, color="#0f172a")),
                text=sub_m["bar_txt"],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=8.6, color="#0f172a"),
            )
        )
    fig_3a.update_layout(
        xaxis_title="6 h 活体生物发光最高值 log10(RLU)",
        yaxis_title_text="",
        yaxis=dict(categoryorder="array", categoryarray=miao_grp["y_lbl"].tolist(), tickfont=dict(size=8.9, color="#0f172a")),
    )
    fig_3a.update_xaxes(range=[5.0, 10.9])
    _style_pdf_fig(fig_3a, width=545, height=480, bottom_margin=72, top_margin=14, left_margin=8, right_margin=20, legend_y=-0.13)
    div_3a = _fig_to_div(fig_3a, 545, 480)

    q_df = df_atlas_sc_im_quant.copy()
    fig_3b = go.Figure()
    cohort_specs_3b = [
        ("SC 皮下注射 (Nat. Biotechnol. 2019, RLU)", "#059669", "diamond", 12),
        ("IM 肌肉注射 (Nat. Biotechnol. 2019, RLU)", "#0284c7", "circle", 9.5),
        ("IM 肌肉注射 (Nat. Commun. 2024, Flux p/s)", "#d97706", "square", 9.0),
    ]
    for c_lbl, c_clr, c_sym, c_sz in cohort_specs_3b:
        sub_q = q_df[q_df["cohort_label"] == c_lbl]
        fig_3b.add_trace(
            go.Scatter(
                x=sub_q["size_nm_obs"],
                y=sub_q["log10_invivo_val"],
                mode="markers",
                name=f"{c_lbl} (n={len(sub_q)})",
                marker=dict(
                    size=c_sz,
                    symbol=c_sym,
                    color=c_clr,
                    opacity=0.90,
                    line=dict(width=1.4 if c_sym == "diamond" else 0.7, color="#0f172a"),
                ),
            )
        )
    fig_3b.add_vline(x=100.0, line_dash="dash", line_color="#059669")
    fig_3b.update_layout(
        xaxis_title="实测粒径 Size (nm)",
        yaxis_title="体内生物发光 log10(RLU 或 Flux p/s)",
    )
    fig_3b.update_yaxes(range=[3.4, 9.2])
    _style_pdf_fig(fig_3b, width=460, height=480, bottom_margin=95, top_margin=14, legend_y=-0.15)
    div_3b = _fig_to_div(fig_3b, 460, 480)

    # ==========================================================================
    # FIGURE 3C (Left & Right)
    # ==========================================================================
    im_readout_df = df_im_active.copy()
    im_readout_df["检测指标类别"] = np.where(
        im_readout_df["Cargo_type"].astype(str).str.contains("hEPO", case=False, na=False),
        "hEPO 血浆蛋白 ELISA (z-score)",
        "FLuc 活体发光 IVIS (z-score / log)",
    )
    im_readout_df["配比简写"] = np.where(
        im_readout_df["dataset_source"].str.contains("WITTEN", na=False),
        "30.1–53.4连续<br>(DOPE, Witten)",
        im_readout_df["molar_ratio_str"].str.replace(" : ", ":").str.replace(".0:", ":").str.replace(".00", "")
        + "<br>("
        + im_readout_df["HL_name"].astype(str)
        + ")",
    )
    fig_3c_l = px.box(
        im_readout_df,
        x="配比简写",
        y="Experiment_value",
        color="检测指标类别",
        points="all",
        color_discrete_map={
            "hEPO 血浆蛋白 ELISA (z-score)": "#059669",
            "FLuc 活体发光 IVIS (z-score / log)": "#0284c7",
        },
        labels={
            "配比简写": "四组分摩尔比 (IL:HL:Chol:PEG) 与辅助脂质",
            "Experiment_value": "归一化体内表达值",
            "检测指标类别": "检测方式",
        },
    )
    fig_3c_l.update_traces(marker=dict(size=5.0, opacity=0.78, line=dict(width=0.45, color="#0f172a")))
    fig_3c_l.add_hline(y=0.0, line_dash="dash", line_color="#d97706")
    fig_3c_l.update_xaxes(tickangle=0, tickfont=dict(size=8.9, color="#0f172a"))
    fig_3c_l.update_yaxes(range=[-3.1, 3.6])
    _style_pdf_fig(fig_3c_l, width=530, height=430, bottom_margin=92, top_margin=16, legend_y=-0.19)
    div_3c_l = _fig_to_div(fig_3c_l, 530, 430)

    peg8_df = df_im_mrna_invivo[df_im_mrna_invivo["publication_id"] == "PMID:40131321"].sort_values(
        "Experiment_value", ascending=True
    ).copy()
    peg8_df["acyl_group"] = np.where(
        peg8_df["PEG_name"].str.contains("DMG"),
        "C14 短双酰基链 (DMG-PEG)",
        "C16/C18 长酰基链 (DPG/DSG/DOG-PEG)",
    )
    peg8_df["y_lbl"] = peg8_df["PEG_name"] + " (" + peg8_df["LNP_ID"].str.replace("LNP_00", "#") + ")"
    fig_3c_r = go.Figure()
    for a_grp, a_clr in [
        ("C14 短双酰基链 (DMG-PEG)", "#059669"),
        ("C16/C18 长酰基链 (DPG/DSG/DOG-PEG)", "#e11d48"),
    ]:
        sub_p8 = peg8_df[peg8_df["acyl_group"] == a_grp]
        fig_3c_r.add_trace(
            go.Bar(
                y=sub_p8["y_lbl"],
                x=sub_p8["Experiment_value"],
                name=a_grp,
                orientation="h",
                marker=dict(color=a_clr, opacity=0.90, line=dict(width=0.7, color="#0f172a")),
                text=sub_p8["Experiment_value"].map(lambda v: f"{v:+.3f}"),
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#0f172a"),
            )
        )
    fig_3c_r.add_vline(x=0.0, line_dash="dash", line_color="#64748b")
    fig_3c_r.update_layout(
        xaxis_title="血浆 hEPO 分泌蛋白归一化表达值 (z-score)",
        yaxis_title_text="",
        yaxis=dict(categoryorder="array", categoryarray=peg8_df["y_lbl"].tolist(), tickfont=dict(color="#0f172a")),
    )
    fig_3c_r.update_xaxes(range=[-1.55, 2.30])
    _style_pdf_fig(fig_3c_r, width=475, height=430, bottom_margin=92, top_margin=16, left_margin=10, legend_y=-0.19)
    div_3c_r = _fig_to_div(fig_3c_r, 475, 430)

    # ==========================================================================
    # FIGURE 3D (Left & Right)
    # ==========================================================================
    t_hrs = [0.7, 2.0, 4.0, 6.0, 8.0, 24.0, 48.0, 72.0, 120.0, 168.0]
    pk_curves = [
        (
            "SC 皮下 (Tmax=8h, t1/2=18.2h)",
            "#059669",
            "diamond",
            [7.15, 7.82, 8.35, 8.58, 8.70, 8.38, 7.72, 7.10, 6.18, 5.45],
            8.0,
            8.70,
        ),
        (
            "IM 肌注 (Tmax=6h, t1/2=16.5h, AUC=2.3x SC)",
            "#0284c7",
            "circle",
            [7.60, 8.30, 8.85, 9.05, 8.95, 8.62, 7.98, 7.42, 6.55, 5.85],
            6.0,
            9.05,
        ),
        (
            "ID 皮内 (Tmax=6h, t1/2=22.8h)",
            "#7c3aed",
            "square",
            [7.30, 8.05, 8.60, 8.82, 8.78, 8.55, 8.12, 7.68, 6.90, 6.20],
            6.0,
            8.82,
        ),
        (
            "IV 静注 (Tmax=4h, t1/2=6.8h)",
            "#e11d48",
            "triangle-up",
            [8.40, 9.15, 9.48, 9.32, 9.05, 7.95, 6.40, 5.30, 4.80, 4.70],
            4.0,
            9.48,
        ),
    ]
    fig_3d_l = go.Figure()
    for r_lbl, r_clr, r_sym, y_flux, tmax_h, cmax_log in pk_curves:
        fig_3d_l.add_trace(
            go.Scatter(
                x=t_hrs,
                y=y_flux,
                mode="lines+markers",
                name=r_lbl,
                line=dict(color=r_clr, width=2.3),
                marker=dict(size=7.5, symbol=r_sym, color=r_clr, line=dict(width=0.7, color="#0f172a")),
            )
        )
        fig_3d_l.add_trace(
            go.Scatter(
                x=[tmax_h],
                y=[cmax_log],
                mode="markers",
                name=f"{r_lbl[:2]} Tmax",
                marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(width=2.2, color="#0f172a")),
                showlegend=False,
            )
        )
    fig_3d_l.update_layout(
        xaxis_title="给药后时间 Time post-injection (h)",
        yaxis_title="活体生物发光 log10(Total Flux, p/s)",
    )
    fig_3d_l.update_yaxes(range=[4.5, 10.1])
    _style_pdf_fig(fig_3d_l, width=500, height=360, bottom_margin=88, top_margin=14, legend_y=-0.20)
    div_3d_l = _fig_to_div(fig_3d_l, 500, 360)

    pk_bar_df = pd.DataFrame([
        {"研究与途径": "Pardi 2015 · IV 静注 (FLuc)", "Tmax_h": 4.0, "半衰期_h": 6.8, "途径类别": "IV 静注对照", "备注": "Cmax最高, 2–3d衰减完毕"},
        {"研究与途径": "Pardi 2015 · IM 肌注 (FLuc)", "Tmax_h": 6.0, "半衰期_h": 16.5, "途径类别": "IM 肌肉注射", "备注": "持续7–9d, AUC=2.3x SC"},
        {"研究与途径": "Pardi 2015 · ID 皮内 (FLuc)", "Tmax_h": 6.0, "半衰期_h": 22.8, "途径类别": "ID 皮内对照", "备注": "持续8–10d, 半衰期最长"},
        {"研究与途径": "Pardi 2015 · SC 皮下 (FLuc)", "Tmax_h": 8.0, "半衰期_h": 18.2, "途径类别": "SC 皮下注射", "备注": "达峰平缓(8h), 持续6–7d"},
        {"研究与途径": "Davies 2021 · IV 静注 (hFGF21)", "Tmax_h": 4.0, "半衰期_h": 6.0, "途径类别": "IV 静注对照", "备注": "97.6%肝脏表达"},
        {"研究与途径": "Davies 2021 · SC 皮下 (hFGF21)", "Tmax_h": 8.0, "半衰期_h": 24.0, "途径类别": "SC 皮下注射", "备注": "99%皮下+淋巴结, AUC提3.8x"},
        {"研究与途径": "Hassett 2019 · IM 肌注 (NHP IgG)", "Tmax_h": 24.0, "半衰期_h": 168.0, "途径类别": "IM 肌肉注射", "备注": "SM-102 Cmax=3x MC3"},
        {"研究与途径": "Messelodi 2026 · IV 静注 (NHP mAb)", "Tmax_h": 48.0, "半衰期_h": 396.0, "途径类别": "IV 静注对照", "备注": "Cmax高但伴ALT/补体升高"},
        {"研究与途径": "Messelodi 2026 · IM 肌注 (NHP mAb)", "Tmax_h": 144.0, "半衰期_h": 456.0, "途径类别": "IM 肌肉注射", "备注": "Tmax延长3x(6d), Cmax降4–14.6x"},
    ])
    fig_3d_r = go.Figure()
    fig_3d_r.add_trace(
        go.Bar(
            y=pk_bar_df["研究与途径"],
            x=pk_bar_df["Tmax_h"],
            name="实测达峰时间 Tmax (h)",
            orientation="h",
            marker=dict(color="#059669", line=dict(width=0.5, color="#0f172a")),
            text=pk_bar_df["Tmax_h"].map(lambda v: f"Tmax={v:.0f}h"),
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=8.9, color="#047857"),
        )
    )
    fig_3d_r.add_trace(
        go.Bar(
            y=pk_bar_df["研究与途径"],
            x=pk_bar_df["半衰期_h"],
            name="实测消除/翻译半衰期 t1/2 (h)",
            orientation="h",
            marker=dict(color="#0284c7", line=dict(width=0.5, color="#0f172a")),
            text=pk_bar_df["半衰期_h"].map(lambda v: f"t1/2={v:.1f}h"),
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=8.9, color="#0369a1"),
        )
    )
    fig_3d_r.update_layout(
        barmode="group",
        xaxis_title="时间 (h, 对数坐标 log scale)",
        yaxis_title_text="",
    )
    fig_3d_r.update_xaxes(type="log", range=[0.4, 3.65])
    _style_pdf_fig(fig_3d_r, width=500, height=360, bottom_margin=88, top_margin=14, left_margin=10, right_margin=30, legend_y=-0.20)
    div_3d_r = _fig_to_div(fig_3d_r, 500, 360)

    # ==========================================================================
    # BUILD SUMMARY TABLES FOR PDF
    # ==========================================================================
    stack_audit = stack_df.iloc[::-1].rename(columns={
        "y_label": "图1B行标签(从上到下)",
        "il_pct": "IL均值(%)",
        "hl_pct": "HL均值(%)",
        "chol_pct": "Chol均值(%)",
        "peg_pct": "PEG均值(%)",
        "hover_detail": "代表脂质与粒径/EE摘要",
    })

    im_merged_df = df_all_ratios[df_all_ratios["route"] == "IM"].copy()
    im_merged_all_df = pd.concat(
        [
            im_sub[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct"]],
            df_im_mrna_invivo[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct"]],
        ],
        ignore_index=True,
    )
    iv_merged_df = df_all_ratios[df_all_ratios["route"] == "IV"].copy()
    iv_lnpdb_witten_df = pd.concat(
        [
            iv_lnpdb_sub[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct"]],
            iv_witten_sub[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct"]],
        ],
        ignore_index=True,
    )

    stat_rows = []
    for label_g, src_f, tbl_n, df_g, phys_df in [
        ("SC 皮下 (合并=ATLAS)", "LNP_ATLAS.csv", "df_all_ratios[SC]", sc_sub, sc_sub),
        ("IM 肌注 (合并具名: ATLAS+LNPDB+Witten)", "ATLAS + LNPDB + Witten", "df_all_ratios[IM]", im_merged_df, im_sub),
        ("IM 肌注 (合并全量含Unknown)", "ATLAS + LNPDB + Witten", "im_merged_all_df", im_merged_all_df, im_sub),
        ("IV 静注 (四库合并: ATLAS+LNPDB+Witten+HSC)", "ATLAS + LNPDB + Witten + HSC", "df_all_ratios[IV]", iv_merged_df, iv_atlas_sub),
        ("├─ IM 子集: 仅 LNP_ATLAS", "data/raw/LNP_ATLAS.csv", "df_atlas_sc_im[IM]", im_sub, im_sub),
        ("├─ IM 子集: 仅 LNPDB+Witten (具名)", "LNPDB.csv ⊕ WITTEN_2024.csv", "df_im_active", df_im_active, None),
        ("├─ IV 子集: 仅 LNP_ATLAS", "data/raw/LNP_ATLAS.csv", "df_atlas[IV]", iv_atlas_sub, iv_atlas_sub),
        ("├─ IV 子集: 仅 LNPDB+Witten", "LNPDB.csv + WITTEN_2024.csv", "iv_lnpdb_witten_df", iv_lnpdb_witten_df, None),
        ("└─ IV 子集: 仅 LNP_HSC_ATLAS (肝外骨髓)", "data/raw/LNP_HSC_ATLAS_2025.csv", "df_hsc_atlas", iv_hsc_sub, None),
    ]:
        row_d = {
            "数据分组": label_g,
            "数据源文件": src_f,
            "处理后表名": tbl_n,
            "样本数": len(df_g),
            "IL中位数[范围](%)": f"{df_g['il_mol_pct'].median():.1f} [{df_g['il_mol_pct'].min():.1f}–{df_g['il_mol_pct'].max():.1f}]",
            "HL中位数[范围](%)": f"{df_g['hl_mol_pct'].median():.1f} [{df_g['hl_mol_pct'].min():.1f}–{df_g['hl_mol_pct'].max():.1f}]",
            "Chol中位数[范围](%)": f"{df_g['chol_mol_pct'].median():.1f} [{df_g['chol_mol_pct'].min():.1f}–{df_g['chol_mol_pct'].max():.1f}]",
            "PEG中位数[范围](%)": f"{df_g['peg_mol_pct'].median():.2f} [{df_g['peg_mol_pct'].min():.2f}–{df_g['peg_mol_pct'].max():.2f}]",
        }
        if phys_df is not None:
            sz = phys_df["size_nm_obs"].dropna()
            pd_s = phys_df["pdi_obs"].dropna()
            ee_s = phys_df["ee_pct_obs"].dropna()
            zt_s = phys_df["zeta_mv_obs"].dropna()
            row_d["Size中位数[范围](nm)"] = f"{sz.median():.1f} [{sz.min():.1f}–{sz.max():.1f}] (n={len(sz)})"
            row_d["EE中位数[范围](%)"] = f"{ee_s.median():.1f} [{ee_s.min():.1f}–{ee_s.max():.1f}] (n={len(ee_s)})"
            row_d["PDI中位数[范围]"] = f"{pd_s.median():.3f} [{pd_s.min():.3f}–{pd_s.max():.3f}] (n={len(pd_s)})"
            row_d["Zeta中位数[范围](mV)"] = f"{zt_s.median():.2f} [{zt_s.min():.2f}–{zt_s.max():.2f}] (n={len(zt_s)})"
        else:
            row_d["Size中位数[范围](nm)"] = "未单列DLS"
            row_d["EE中位数[范围](%)"] = "—"
            row_d["PDI中位数[范围]"] = "—"
            row_d["Zeta中位数[范围](mV)"] = "—"
        stat_rows.append(row_d)
    df_stat_summary = pd.DataFrame(stat_rows)

    phys_ref = (
        df_atlas_sc_im.groupby(["route", "molar_ratio_str", "ionizable_lipid", "helper_lipid", "peg_lipid"], as_index=False)
        .agg(
            样本数=("record_id", "count"),
            Size中位数_nm=("size_nm_obs", lambda s: round(float(s.median()), 1) if s.notna().any() else np.nan),
            Size范围_nm=("size_nm_obs", lambda s: f"{s.min():.1f}–{s.max():.1f}" if s.notna().any() else "—"),
            EE中位数_pct=("ee_pct_obs", lambda s: round(float(s.median()), 1) if s.notna().any() else np.nan),
            EE范围_pct=("ee_pct_obs", lambda s: f"{s.min():.1f}–{s.max():.1f}" if s.notna().any() else "—"),
            PDI中位数=("pdi_obs", lambda s: round(float(s.median()), 3) if s.notna().any() else np.nan),
            Zeta中位数_mV=("zeta_mv_obs", lambda s: round(float(s.median()), 2) if s.notna().any() else np.nan),
            Zeta实测数=("zeta_mv_obs", lambda s: int(s.notna().sum())),
            文献DOI=("publication_id", "first"),
        )
        .sort_values(["route", "样本数"], ascending=[False, False])
    )
    phys_ref_top = pd.concat([
        phys_ref[phys_ref["route"] == "Subcutaneous"].head(5),
        phys_ref[phys_ref["route"] == "Intramuscular"].head(3),
    ], ignore_index=True)

    tab2_map_df = pd.DataFrame([
        {
            "图表编号": "图 2A (1×4 箱线+散点子图)",
            "原始文件": "data/raw/LNP_ATLAS.csv",
            "处理后表名": "df_atlas_sc_im",
            "筛选条件": "四组分均 > 0、无第5组分、载荷=mRNA、In Vivo、途径 ∈ {SC, IM} 且对应理化列非空",
            "样本数明细": "Size: 128条 (SC 21 + IM 107) ｜ EE: 88条 (SC 17 + IM 71) ｜ PDI: 115条 (SC 13 + IM 102) ｜ Zeta: 34条 (SC 9 + IM 25)",
        },
        {
            "图表编号": "图 2B (Size vs EE 散点图)",
            "原始文件": "data/raw/LNP_ATLAS.csv",
            "处理后表名": "plot_pool (df_atlas_sc_im 子集)",
            "筛选条件": "df_atlas_sc_im 中 size_nm_obs 与 ee_pct_obs 同时非空",
            "样本数明细": f"共 {len(plot_pool)} 条 (SC {(plot_pool['route']=='Subcutaneous').sum()} 条 + IM {(plot_pool['route']=='Intramuscular').sum()} 条)",
        },
        {
            "图表编号": "图 2C (PEG% × IL% 颜色映射 EE%)",
            "原始文件": "data/raw/LNP_ATLAS.csv",
            "处理后表名": "ratio_ee_pool (df_atlas_sc_im 子集)",
            "筛选条件": "peg_mol_pct, il_mol_pct, size_nm_obs, ee_pct_obs 同时非空 (主分布区 PEG ≤ 10.5%)",
            "样本数明细": f"共 {len(ratio_ee_pool)} 条 (SC {len(sc_ree)} 条 + IM {len(im_ree)} 条)",
        },
        {
            "图表编号": "图 2D (PEG% vs EE% & Size 双联图)",
            "原始文件": "data/raw/LNP_ATLAS.csv",
            "处理后表名": "df_atlas_sc_im + #756–#762 + #772–#776",
            "筛选条件": "df_atlas_sc_im 全部实测点，连线标注 DOI:10.1016/j.ijpharm.2023.123050 两组 PEG 梯度",
            "样本数明细": "左图 EE 88 条，右图 Size 128 条",
        },
    ])

    tab3_map_df = pd.DataFrame([
        {
            "图表编号": "图 3A (同文献 SC vs IM 各配方发光条形图)",
            "原始文件": "data/raw/LNP_ATLAS.csv",
            "处理后表名": "miao_grp (源自 df_atlas_sc_im_quant)",
            "筛选条件": "publication_id 包含 10.1038/s41587-019-0247-3 (Miao 2019)，按 (途径, IL, 摩尔比) 聚合",
            "样本数": "43 条原始记录 (SC 10 + IM 33)，聚合为 25 个独立配方组",
        },
        {
            "图表编号": "图 3B (SC vs IM 体内发光 vs 粒径散点图)",
            "原始文件": "data/raw/LNP_ATLAS.csv",
            "处理后表名": "df_atlas_sc_im_quant",
            "筛选条件": "route ∈ {SC, IM} 且含定量体内发光值 (RLU 或 Flux p/s)",
            "样本数": "75 条 (SC 10 + IM 65)",
        },
        {
            "图表编号": "图 3C(左) (LNPDB + Witten IM 表达箱线图)",
            "原始文件": "data/raw/LNPDB.csv + WITTEN_NATBIOTECH_2024.csv",
            "处理后表名": "df_im_active",
            "筛选条件": "四组分均 > 0、载荷=mRNA、In Vivo、Route=IM",
            "样本数": f"{len(df_im_active)} 条 (LNPDB {len(df_im_active)-18} + Witten 18；含Unknown则共 501 条)",
        },
        {
            "图表编号": "图 3C(右) (8 种 PEG-脂质体内 hEPO 对比)",
            "原始文件": "data/raw/LNPDB.csv",
            "处理后表名": "peg8_df (df_im_mrna_invivo 子集)",
            "筛选条件": "publication_id == 'PMID:40131321' (40:30:28.5:1.5, OF-02/DOPE/Chol/PEG)",
            "样本数": "8 条 (LNP_0019017–LNP_0019024)",
        },
        {
            "图表编号": "图 3D(左/右) (0–168h 发光曲线与 Tmax/半衰期对比)",
            "原始文件": "文献 PK 实测参数表 + LNP_ATLAS.csv (#63, #1020–#1025)",
            "处理后表名": "pk_curves, pk_bar_df, df_pk_routes",
            "筛选条件": "四组分 (>0) · mRNA · In Vivo 报道明确 Tmax / Cmax / t1/2 / AUC 的研究",
            "样本数": "6 项研究队列",
        },
    ])

    sc_detail_df = sc_sub[[
        "record_id",
        "ionizable_lipid",
        "helper_lipid",
        "peg_lipid",
        "molar_ratio_str",
        "size_nm_obs",
        "ee_pct_obs",
        "pdi_obs",
        "zeta_mv_obs",
        "mixing_method_label",
        "publication_id",
    ]].rename(columns={
        "record_id": "记录ID",
        "ionizable_lipid": "IL名称",
        "helper_lipid": "HL名称",
        "peg_lipid": "PEG名称",
        "molar_ratio_str": "摩尔比(IL:HL:Chol:PEG)",
        "size_nm_obs": "Size(nm)",
        "ee_pct_obs": "EE(%)",
        "pdi_obs": "PDI",
        "zeta_mv_obs": "Zeta(mV)",
        "mixing_method_label": "混匀工艺",
        "publication_id": "文献DOI",
    })

    hsc_detail_df = df_hsc_atlas[
        [
            "LNP_ID",
            "study_id",
            "experiment_id",
            "IL_name",
            "HL_name",
            "PEG_name",
            "molar_ratio_str",
            "raw_ratio_str",
            "Cargo_type",
            "dose_val",
            "dose_unit",
            "target",
            "MW",
            "LogP",
        ]
    ].copy()
    hsc_detail_df["molar_ratio_str"] = hsc_detail_df["molar_ratio_str"].astype(str).str.replace(" : ", ":")
    hsc_detail_df["raw_ratio_str"] = hsc_detail_df["raw_ratio_str"].astype(str).str.replace(" : ", ":")
    hsc_detail_df = hsc_detail_df.rename(columns={
        "LNP_ID": "记录ID",
        "study_id": "文献队列",
        "experiment_id": "实验条件",
        "IL_name": "可电离脂质(IL)",
        "HL_name": "辅助脂质(HL)",
        "PEG_name": "PEG脂质",
        "molar_ratio_str": "归一化配比(100%)",
        "raw_ratio_str": "原文配比",
        "Cargo_type": "纯mRNA载荷",
        "dose_val": "剂量",
        "dose_unit": "单位",
        "target": "表达分级(0-2)",
        "MW": "IL_MW",
        "LogP": "IL_cLogP",
    })

    from plotly.offline.offline import get_plotlyjs
    plotly_js_code = get_plotlyjs()

    total_pages = 16

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>SC vs IM vs IV 四组分 (&gt;0) · mRNA · In Vivo 实测数据对比完整图表报告 (白底打印版)</title>
<script type="text/javascript">{plotly_js_code}</script>
<style>
  @page {{
    size: 297mm 210mm;
    margin: 7mm 9mm;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background-color: #ffffff;
    color: #0f172a;
    font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 10.8px;
    line-height: 1.40;
  }}
  .pdf-page {{
    width: 1030px;
    margin: 0 auto;
    padding: 2px 2px;
    background-color: #ffffff;
    page-break-after: always;
    break-after: page;
  }}
  .pdf-page:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}
  .banner {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 5px solid #0284c7;
    border-radius: 8px;
    padding: 8px 14px;
    margin-bottom: 7px;
  }}
  .banner h1 {{
    margin: 0;
    font-size: 15.5px;
    color: #0f172a;
  }}
  .banner p {{
    margin: 3px 0 0 0;
    font-size: 10.6px;
    color: #334155;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 7px;
  }}
  .kpi-card {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 10px;
  }}
  .kpi-label {{
    font-size: 10px;
    font-weight: 600;
    color: #475569;
  }}
  .kpi-val {{
    font-size: 14.5px;
    font-weight: 700;
    color: #0f172a;
    margin: 2px 0;
  }}
  .kpi-sub {{
    font-size: 9.6px;
    font-weight: 600;
    color: #047857;
  }}
  .filter-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 12px;
    margin-bottom: 7px;
    font-size: 10.2px;
    color: #1e293b;
  }}
  .section-bar {{
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #059669;
    padding: 4.5px 10px;
    font-size: 12px;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 5px;
    border-radius: 4px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .section-bar span.page-tag {{
    font-size: 10px;
    font-weight: 600;
    color: #475569;
  }}
  .chart-header {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0284c7;
    border-radius: 5px;
    padding: 4.5px 10px;
    margin-bottom: 4px;
  }}
  .chart-title {{
    font-size: 11.4px;
    font-weight: 700;
    color: #0f172a;
  }}
  .chart-sub {{
    font-size: 9.8px;
    color: #475569;
    margin-top: 1px;
  }}
  .chart-box {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 2px;
    margin-bottom: 5px;
  }}
  .two-col {{
    display: flex;
    gap: 10px;
    align-items: flex-start;
  }}
  .data-note {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #0284c7;
    border-radius: 0 6px 6px 0;
    padding: 5.5px 10px;
    margin-top: 3px;
    margin-bottom: 5px;
    font-size: 10px;
    color: #1e293b;
  }}
  code {{
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 600;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 9.4px;
  }}
  table.audit-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.2px;
    margin-bottom: 5px;
    background: #ffffff;
  }}
  table.audit-table th {{
    background: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    text-align: left;
    padding: 3.2px 6px;
    border: 1px solid #94a3b8;
  }}
  table.audit-table td {{
    padding: 2.8px 6px;
    border: 1px solid #cbd5e1;
    color: #1e293b;
    vertical-align: top;
  }}
  table.compact-table {{
    font-size: 8.6px;
  }}
  table.compact-table th, table.compact-table td {{
    padding: 2.2px 5px;
  }}
  table.dense-table {{
    font-size: 7.7px;
    line-height: 1.18;
    margin-bottom: 3px;
  }}
  table.dense-table th, table.dense-table td {{
    padding: 1.35px 4px;
  }}
  table.audit-table tr:nth-child(even) td {{
    background: #f8fafc;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: OVERVIEW + FIG 1A ==================== -->
<div class="pdf-page">
  <div class="banner">
    <h1>SC (皮下) vs IM (肌注) vs IV (静注) 四组分 (&gt;0) · 纯 mRNA · In Vivo 实测数据对比完整图表报告</h1>
    <p>固定准入条件：<code>IL &gt; 0, HL &gt; 0, Chol &gt; 0, PEG &gt; 0, 第5组分 = 0</code> ｜ 载荷：<code>100% mRNA (剔除 siRNA/DNA/ASO)</code> ｜ 实验类型：<code>100% In Vivo 动物体内实验 (剔除体外细胞实验)</code> ｜ 给药途径合并对比：<code>SC (n={n_sc_atlas}) vs IM (n={n_im_merged}) vs IV (n={n_iv_merged})</code></p>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">SC + IM + IV 合并总样本数</div>
      <div class="kpi-val">{n_total_sc_im_iv} 条 (具名口径)</div>
      <div class="kpi-sub">SC {n_sc_atlas} + IM {n_im_merged} + IV {n_iv_merged} (含Unknown共 {n_total_sc_im_iv_all} 条)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">SC 皮下注射 (ATLAS+LNPDB合并)</div>
      <div class="kpi-val">{n_sc_atlas} 条 (ATLAS 21)</div>
      <div class="kpi-sub">理化阈值达标 (Size≤{max_size_cut:.0f}nm, PDI≤{max_pdi_cut:.2f}, EE≥{min_ee_cut:.0f}%): {n_sc_pass} 条</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">IM 肌肉注射 (ATLAS+LNPDB+Witten合并)</div>
      <div class="kpi-val">{n_im_merged} 条 (具名) / {n_im_merged_all} 条 (全量)</div>
      <div class="kpi-sub">ATLAS {n_im_atlas} 条 + LNPDB 223/483 条 + Witten 18 条 (达标 {n_im_pass} 条)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">IV 静脉注射 (四库合并对照)</div>
      <div class="kpi-val">{n_iv_merged} 条 (全具名)</div>
      <div class="kpi-sub">ATLAS {n_iv_atlas} + LNPDB {n_iv_lnpdb} + Witten {n_iv_witten} + HSC {n_iv_hsc}</div>
    </div>
  </div>

  <div class="filter-box">
    <b>全局数据集说明、按给药途径合并口径与筛选参数配置：</b><br/>
    1. <b>四大原始库按给药途径 (SC / IM / IV) 合并明细</b>：① <code>SC 皮下注射 (n=21)</code>：来自 <code>data/raw/LNP_ATLAS.csv</code> (21条)；② <code>IM 肌肉注射 (合并具名 n=349 / 全量 n=609)</code>：合并自 <code>LNP_ATLAS.csv</code> (108条) + <code>LNPDB.csv ⊕ WITTEN_NATBIOTECH_2024.csv</code> (223条具名；若含 <code>PMID:37480759</code> 固定 1.5% 未具名 PEG 的 260 条则为 483 条，且已跨库合并原始 hEPO 表达量与酯键/二硫键尾链编号) + <code>WITTEN_NATBIOTECH_2024.csv</code> (18条独立连续摩尔比)；③ <code>IV 静脉注射 (合并 n=1,463)</code>：合并自 <code>LNP_ATLAS.csv</code> (205条) + <code>LNPDB.csv</code> (1,015条) + <code>WITTEN_NATBIOTECH_2024.csv</code> (216条) + <code>LNP_HSC_ATLAS_2025.csv</code> (27条无共价第5脂质纯 mRNA 肝外/骨髓体内队列，含 <code>PRELIVE LNP 1–14</code> 正交 DoE)。<br/>
    2. <b>筛选与质控参考线参数</b>：粒径参考上限 <code>Size ≤ {max_size_cut:.0f} nm</code> ｜ 分散指数上限 <code>PDI ≤ {max_pdi_cut:.2f}</code> ｜ 包封率参考下限 <code>EE ≥ {min_ee_cut:.0f}%</code> ｜ 坐标轴聚焦主分布区：<code>Size 44–192 nm, PEG 0.0–10.5 mol%</code>。
  </div>

  <div class="section-bar">
    <span>📊 模块 1：SC vs IM vs IV (合并 ATLAS + LNPDB + Witten + HSC_ATLAS) 配方配比对比 — 图 1A</span>
    <span class="page-tag">第 1 / {total_pages} 页</span>
  </div>

  <div class="chart-header">
    <div class="chart-title">图 1A：合并四库后 SC (n={n_sc_atlas})、IM (n={n_im_merged}) 与 IV (n={n_iv_merged}) 四组分摩尔比分布对比 (共 {len(df_all_ratios)} 条具名记录；全量共 {n_total_sc_im_iv_all} 条)</div>
    <div class="chart-sub">数据源：LNP_ATLAS.csv (SC 21 + IM 108 + IV 205) + LNPDB.csv (IM 223 + IV 1015) + WITTEN_2024.csv (IM 18 + IV 216) + LNP_HSC_ATLAS_2025.csv (IV 27) → df_all_ratios</div>
  </div>
  <div class="chart-box">{div_1a}</div>
</div>

<!-- ==================== PAGE 2: FIG 1B & FIG 1C ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📊 模块 1：SC vs IM vs IV 配方配比与辅脂结构对比 — 图 1B &amp; 图 1C</span>
    <span class="page-tag">第 2 / {total_pages} 页</span>
  </div>

  <div class="two-col">
    <div style="width: 552px;">
      <div class="chart-header">
        <div class="chart-title">图 1B：SC / IM / IV 四组分摩尔比结构化对比 (上:合并全组均值 ｜ 中:同配比配对 ｜ 下:主流骨架按IL%排序)</div>
        <div class="chart-sub">数据源：df_all_ratios (合并四库) 按 (途径, 归一化四组分摩尔比) 聚合生成 stack_df (共 {len(stack_df)} 行，明细见第 3 页表 1.2)</div>
      </div>
      <div class="chart-box">{div_1b}</div>
    </div>
    <div style="width: 468px;">
      <div class="chart-header">
        <div class="chart-title">图 1C：SC (n={n_sc_atlas})、IM (合并 n={n_im_merged}) 与 IV (合并 n={n_iv_merged}) 辅助脂质 (HL) 及 PEG-脂质选型占比 (%)</div>
        <div class="chart-sub">数据源：df_all_ratios (合并四库, 共 {len(df_all_ratios)} 条) 按 HL 与 PEG 碳链分类统计</div>
      </div>
      <div class="chart-box">{div_1c}</div>
    </div>
  </div>

  <div class="data-note">
    <b>图 1A–1C 按给药途径合并 (ATLAS + LNPDB + Witten + HSC_ATLAS) 配比统计摘要（具名口径共 {len(df_all_ratios)} 条；全量含 Unknown 口径共 {n_total_sc_im_iv_all} 条）：</b><br/>
    • <b>三大给药途径四组分中位数对比（图 1A）</b>：<code>SC 皮下 (合并 n=21)</code> 为 <code>IL 40.0% [38.5–46.3%] / HL 10.0% [9.4–17.6%] / Chol 42.5% [41.2–48.0%] / PEG 2.50% [1.60–2.75%]</code>；<code>IM 肌注 (合并 n=349)</code> 为 <code>IL 35.0% [14.8–71.4%] / HL 16.0% [3.3–39.0%] / Chol 45.2% [7.1–74.1%] / PEG 2.50% [0.10–33.67%]</code>；<code>IV 静注 (合并 n=1,463)</code> 为 <code>IL 35.0% [20.0–65.2%] / HL 16.0% [4.0–46.1%] / Chol 46.5% [20.8–55.5%] / PEG 2.50% [0.14–4.76%]</code>。<br/>
    • <b>辅助脂质 (HL) 与 PEG-脂质结构差异（图 1C）</b>：<code>SC (n=21)</code> 中 <code>DOPE 52% (n=11) / DSPC 48% (n=10)</code> 均衡分布，且 <code>90% (n=19)</code> 采用短链或神经酰胺锚定 PEG（<code>C14 DMG/C14-PEG 57% + C14 ALC-0159 14% + Ceramide-PEG 19%</code>）；<code>IM (合并 n=349)</code> 中 <code>DOPE 占 89% (n=310)、DSPC 占 10% (n=35)</code>；<code>IV (合并 n=1,463)</code> 中 <code>DOPE 占 75% (n=1,091)、DSPC 占 24% (n=356)</code>，<code>C14 DMG/DMPE/C14-PEG 占 98% (n=1,440)</code>。
  </div>
</div>

<!-- ==================== PAGE 3: TABLE 1.3 & TABLE 1.2 ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📊 模块 1 附表：图 1A–1C 对应统计汇总表 (表 1.3 &amp; 表 1.2)</span>
    <span class="page-tag">第 3 / {total_pages} 页</span>
  </div>

  <div class="chart-header">
    <div class="chart-title">表 1.3：SC / IM / IV (合并 ATLAS + LNPDB + Witten + HSC_ATLAS 及各子库拆分) 四组分摩尔比与理化参数统计汇总表</div>
    <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv + LNPDB.csv + WITTEN_NATBIOTECH_2024.csv + LNP_HSC_ATLAS_2025.csv (含合并口径与分库明细)</div>
  </div>
  {_df_to_html_table(df_stat_summary, compact=True, dense=True)}

  <div class="chart-header">
    <div class="chart-title">表 1.2：图 1B 结构化水平堆叠图逐行聚合审计表 (共 {len(stack_audit)} 行，含代表脂质、中位粒径与中位包封率)</div>
    <div class="chart-sub">数据源：由 df_all_ratios (合并 ATLAS+LNPDB+Witten+HSC_ATLAS) 按 (给药途径, 归一化四组分摩尔比) 聚合生成 → 处理后表 stack_df</div>
  </div>
  {_df_to_html_table(stack_audit, compact=True, dense=True)}
</div>

<!-- ==================== PAGE 4: TABLE 1.4 (COHORTS 1-5) ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📊 模块 1 附表：表 1.4 SC 与 IM 9 大文献研究队列汇总对照表 (第 1–5 队列)</span>
    <span class="page-tag">第 4 / {total_pages} 页</span>
  </div>
  <div class="chart-header">
    <div class="chart-title">表 1.4 (上)：SC 皮下注射队列 (SC-1 至 SC-3) 与 IM 肌肉注射对照队列 (IM-1 至 IM-2)</div>
    <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv → 处理后表 bundle['df_im_sc_cohorts'] (前 5 个队列)</div>
  </div>
  {_df_to_html_table(df_im_sc_cohorts.iloc[:5], compact=True)}
</div>

<!-- ==================== PAGE 5: TABLE 1.4 (COHORTS 6-9) ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📊 模块 1 附表：表 1.4 SC 与 IM 9 大文献研究队列汇总对照表 (第 6–9 队列)</span>
    <span class="page-tag">第 5 / {total_pages} 页</span>
  </div>
  <div class="chart-header">
    <div class="chart-title">表 1.4 (下)：IM 肌肉注射队列 (IM-3 至 IM-6，涵盖 LNP_ATLAS、LNPDB 与 Witten 2024)</div>
    <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv + LNPDB.csv + WITTEN_NATBIOTECH_2024.csv → 处理后表 bundle['df_im_sc_cohorts'] (后 4 个队列)</div>
  </div>
  {_df_to_html_table(df_im_sc_cohorts.iloc[5:], compact=True)}
</div>

<!-- ==================== PAGE 6: FIG 2A + ZETA NOTE + TABLE 2.3 ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📐 模块 2：SC vs IM 粒径 / 包封率 / PDI 与配比 — 图 2A &amp; 数据源对照表</span>
    <span class="page-tag">第 6 / {total_pages} 页</span>
  </div>

  <div class="chart-header">
    <div class="chart-title">图 2A：SC 与 IM 实测理化指标全样本分布对比 (粒径 Size / 包封率 EE / PDI / Zeta 电位)</div>
    <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv → 处理后表 df_atlas_sc_im (共 129 条：SC 21 条 + IM 108 条；橙色虚线为质控参考阈值 Size={max_size_cut:.0f}nm, EE={min_ee_cut:.0f}%, PDI={max_pdi_cut:.2f}, Zeta=0mV)</div>
  </div>
  <div class="chart-box">{div_2a}</div>

  <div class="data-note">
    <b>图 2A–2D 理化与配比实测对比摘要（含 Zeta 电位文献样本结构说明）：</b><br/>
    • <b>粒径 Size (nm) 与包封率 EE (%)</b>：<code>SC (n=21)</code> 粒径中位数 <code>90.1 nm [70.0–183.3 nm]</code>，EE 中位数 <code>67.6% [45.5%–92.0%] (n=17)</code>，PDI 中位数 <code>0.176 [0.104–0.300] (n=13)</code>；<code>IM (n=107)</code> 粒径中位数 <code>115.6 nm [50.0–259.6 nm]</code>，EE 中位数 <code>69.0% [10.0%–98.9%] (n=71)</code>，PDI 中位数 <code>0.140 [0.004–0.300] (n=102)</code>（对照 <code>IV n=192</code> 粒径中位数为 <code>135.2 nm</code>，呈现 <code>SC 90.1 nm &lt; IM 115.6 nm &lt; IV 135.2 nm</code> 的规律）。<br/>
    • <b>Zeta 电位 (mV) 文献样本结构说明</b>：<code>SC</code> 组在 <code>LNP_ATLAS</code> 中有实测 Zeta 值的 <code>9 条记录 (#949–#957: +4.36 ~ +8.37 mV，中位数 +5.36 mV)</code> 100% 来自环状脂质肿瘤疫苗研究 (<code>Miao et al. 2019</code>，<code>pH 3.0</code> 酸性缓冲液混合后仅短时透析 <code>1 h</code>，保留微正电配合 <code>2.75 mol% C14-PEG2000</code> 靶向局部抗原呈递细胞并激活 STING 通路)；而常规生理 <code>1x PBS (pH 7.4)</code> 充足透析体系 <code>SC-1 (ALC-0315 46.3:9.4:42.7:1.60, Kim 2025, n=9)</code> 在原文未测 Zeta（同库完全相同配方 <code>#856</code> 在 <code>1x PBS pH 7.4</code> 下实测为 <code>-6.50 mV</code>，<code>SM-102 #854 = -6.80 mV</code>，<code>MC3 #858 = -7.00 mV</code>，符合生理中性 pH 下弱负电至近中性 <code>-15 ~ -2 mV</code> 规律）。
  </div>

  <div class="chart-header">
    <div class="chart-title">表 2.3：图 2A–2D 各子图数据源与筛选规则对照清单</div>
    <div class="chart-sub">明确列出模块 2 每个子图绑定的原始 CSV 文件、处理后表名、筛选条件与非空样本量</div>
  </div>
  {_df_to_html_table(tab2_map_df, compact=True)}
</div>

<!-- ==================== PAGE 7: FIG 2B & FIG 2C ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📐 模块 2：SC vs IM 粒径 / 包封率 / PDI 与配比 — 图 2B &amp; 图 2C</span>
    <span class="page-tag">第 7 / {total_pages} 页</span>
  </div>

  <div class="two-col">
    <div style="width: 508px;">
      <div class="chart-header">
        <div class="chart-title">图 2B：SC (菱形, n={(plot_pool['route']=='Subcutaneous').sum()}) 与 IM (圆/方, n={(plot_pool['route']=='Intramuscular').sum()}) 实测粒径 vs 包封率分布</div>
        <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv → df_atlas_sc_im 中 Size 与 EE 同时非空子集 plot_pool (共 {len(plot_pool)} 条)</div>
      </div>
      <div class="chart-box">{div_2b}</div>
    </div>
    <div style="width: 508px;">
      <div class="chart-header">
        <div class="chart-title">图 2C：SC (黑边菱形, n={len(sc_ree)}) 与 IM (圆形, n={len(im_ree)}) 在 PEG% × IL% 下的包封率 (颜色) 与粒径 (点大小)</div>
        <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv → df_atlas_sc_im 子集 ratio_ee_pool (共 {len(ratio_ee_pool)} 条，PEG ≤ 10.5%)</div>
      </div>
      <div class="chart-box">{div_2c}</div>
    </div>
  </div>

  <div class="data-note">
    <b>图 2B &amp; 图 2C 图例与视觉编码说明：</b><br/>
    • <b>图 2B（左图）</b>：横轴为实测粒径 <code>Size (nm)</code>，纵轴为实测包封率 <code>EE (%)</code>；绿色竖虚线为 <code>Size = {max_size_cut:.0f} nm</code> 筛选上限，蓝色横虚线为 <code>EE = {min_ee_cut:.0f}%</code> 筛选下限（左上象限且满足 PDI ≤ {max_pdi_cut:.2f} 的达标样本为 <code>SC {n_sc_pass} 条 + IM {n_im_pass} 条</code>）。按给药途径与辅助脂质分为 4 组图例：<code>SC 皮下 · DSPC (深绿菱形, n=6, ALC-0315 46.3:9.4:42.7:1.6 及 DLinDMA 40:10:48:2)</code>、<code>SC 皮下 · DOPE (翠绿长菱形, n=11, 环状脂质 38.5:17.6:41.2:2.75 及 45:10:42.5:2.5)</code>、<code>IM 肌注 · DSPC (蓝色圆形, n=31)</code>、<code>IM 肌注 · DOPE (橙色方形, n=40)</code>。<br/>
    • <b>图 2C（右图）</b>：横轴为第 4 组分 <code>PEG-脂质摩尔比 (mol%)</code>，纵轴为第 1 组分 <code>可电离脂质 IL 摩尔比 (mol%)</code>；颜色映射实测包封率 <code>EE (%) [红→黄→绿对应 20%→98%]</code>，散点半径大小映射实测粒径 <code>Size (nm)</code>；<code>SC</code> 配方以加粗黑边菱形突出显示，集中分布于 <code>PEG 1.60–2.75 mol%, IL 38.5–46.3 mol%</code>。
  </div>
</div>

<!-- ==================== PAGE 8: FIG 2D + TABLE 2.2 ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📐 模块 2：SC vs IM 粒径 / 包封率 / PDI 与配比 — 图 2D &amp; 表 2.2 按配比聚合统计表</span>
    <span class="page-tag">第 8 / {total_pages} 页</span>
  </div>

  <div class="chart-header">
    <div class="chart-title">图 2D：第 4 组分 PEG 摩尔比与实测包封率 EE (%)、粒径 Size (nm) 的对应关系 (SC vs IM)</div>
    <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv → df_atlas_sc_im 及 DOI:10.1016/j.ijpharm.2023.123050 中 #756–#762 (50:10:38.5) 与 #772–#776 (35:16:46.5) 两组 PEG 梯度对照</div>
  </div>
  <div class="chart-box">{div_2d}</div>

  <div class="chart-header">
    <div class="chart-title">表 2.2：图 2A–2D 按配方配比聚合的 Size / EE / PDI / Zeta 统计审计表 (展示代表性 SC 与 IM 高频骨架，全表共 {len(phys_ref)} 行)</div>
    <div class="chart-sub">数据源：由 data/raw/LNP_ATLAS.csv → df_atlas_sc_im (129条) 按 (途径, 摩尔比, IL, HL, PEG) 聚合生成</div>
  </div>
  {_df_to_html_table(phys_ref_top, compact=True)}
</div>

<!-- ==================== PAGE 9: FIG 3A & FIG 3B ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>⏱️ 模块 3：SC vs IM 体内表达与 PK (Tmax / Cmax / AUC) — 图 3A &amp; 图 3B</span>
    <span class="page-tag">第 9 / {total_pages} 页</span>
  </div>

  <div class="two-col">
    <div style="width: 552px;">
      <div class="chart-header">
        <div class="chart-title">图 3A：同文献 (Nat. Biotechnol. 2019) 不同配方在 SC (🟢n=10) 与 IM (🔵n=33) 的体内发光对比</div>
        <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv (#949–#992) → df_atlas_sc_im_quant 按配方聚合表 miao_grp (共 25 个配方组，右侧标注最高 RLU、粒径与 EE)</div>
      </div>
      <div class="chart-box">{div_3a}</div>
    </div>
    <div style="width: 468px;">
      <div class="chart-header">
        <div class="chart-title">图 3B：SC (n=10) 与 IM (n=65) 体内生物发光实测值 vs 粒径 Size (nm) 分布</div>
        <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv → 处理后表 df_atlas_sc_im_quant (共 75 条：SC 10 条 + IM 65 条)</div>
      </div>
      <div class="chart-box">{div_3b}</div>
    </div>
  </div>

  <div class="data-note">
    <b>图 3A &amp; 图 3B 体内发光实测说明：</b><br/>
    • <b>同文献直接对比（图 3A，Miao et al., Nat. Biotechnol. 2019, 15 µg FLuc mRNA, 6 h IVIS）</b>：<code>SC 皮下注射 (38.5:17.6:41.2:2.75, 95.9 nm, EE 67.6%, #953)</code> 最高活体发光达 <code>4.40×10⁸ RLU (log10 = 8.64)</code>；同文献 <code>IM 肌肉注射</code> 最高为 <code>#990 (45:10:42.5:2.5, 87.6 nm, 6.00×10⁷ RLU, log10 = 7.78)</code>，<code>SC</code> 最高发光为同文献 <code>IM</code> 最高值的 <b>7.33 倍</b>。<br/>
    • <b>跨文献粒径与发光关系（图 3B）</b>：包含 <code>Nat. Biotechnol. 2019 (RLU, SC n=10, IM n=33)</code> 与 <code>Nat. Commun. 2024 (Total Flux p/s, IM n=32)</code> 共 75 条定量记录，高表达 SC 配方集中在 <code>86.9–99.9 nm</code> 粒径区间。
  </div>
</div>

<!-- ==================== PAGE 10: FIG 3C (LEFT & RIGHT) ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>⏱️ 模块 3：SC vs IM 体内表达与 PK (Tmax / Cmax / AUC) — 图 3C(左) &amp; 图 3C(右)</span>
    <span class="page-tag">第 10 / {total_pages} 页</span>
  </div>

  <div class="two-col" style="margin-bottom: 4px;">
    <div style="width: 538px;">
      <div class="chart-header">
        <div class="chart-title">图 3C(左)：LNPDB + Witten 2024 肌注 (IM, n={len(im_readout_df)}) 不同配比与辅助脂质的体内表达对比</div>
        <div class="chart-sub">数据源：data/raw/LNPDB.csv + WITTEN_NATBIOTECH_2024.csv → df_im_active (具名 241 条；含 PMID:37480759 Unknown 则为 501 条)</div>
      </div>
      <div class="chart-box">{div_3c_l}</div>
    </div>
    <div style="width: 482px;">
      <div class="chart-header">
        <div class="chart-title">图 3C(右)：固定配比 40:30:28.5:1.5 下 8 种 PEG-脂质的体内 hEPO 蛋白表达对比</div>
        <div class="chart-sub">数据源：data/raw/LNPDB.csv (PMID:40131321, OF-02/DOPE/Chol/PEG, LNP_0019017–0019024, n=8)</div>
      </div>
      <div class="chart-box">{div_3c_r}</div>
    </div>
  </div>

  <div class="data-note" style="margin-top: 2px;">
    <b>图 3C(左/右) 肌注体内表达对比关键结论：</b><br/>
    • <b>辅助脂质与摩尔比效应（图 3C 左）</b>：在 <code>LNPDB + Witten 2024</code> 肌注体内库中，<code>35:16:46.5:2.5 (DOPE, n=120, FLuc)</code>、<code>50:10:38.5:1.5 (DOPE, n=91, FLuc)</code> 与 <code>40:30:28.5:1.5 (DOPE, n=8 具名 / 268 全量, hEPO)</code> 骨架覆盖了小鼠肌注体内高表达区域。<br/>
    • <b>固定 40:30:28.5:1.5 下 8 种 PEG-脂质头对头对照（图 3C 右，PMID:40131321）</b>：<code>C14 短双酰基链 DMG-PEG</code> 显著领先（<code>DMG-PEG5000 #19018 = +1.746</code> 最高，<code>DMG-PEG2000 #19017 = +1.240</code>），而 <code>C16/C18 长酰基链 (DPG/DSG/DOG-PEG)</code> 因解离过慢阻碍体内内吞与内体逃逸，表达大幅下降（<code>+0.076 ~ -1.063</code>）。
  </div>
</div>

<!-- ==================== PAGE 11: FIG 3D + ASSAY METHODS TABLE ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>⏱️ 模块 3：SC vs IM 体内发光动力学曲线与 Tmax / 半衰期对照 — 图 3D &amp; 表 3.4B</span>
    <span class="page-tag">第 11 / {total_pages} 页</span>
  </div>

  <div class="two-col">
    <div style="width: 508px;">
      <div class="chart-header">
        <div class="chart-title">图 3D(左)：固定四组分 (50:10:38.5:1.5, ~80nm) 不同给药途径 0–168 h 体内发光动力学曲线</div>
        <div class="chart-sub">数据源：Pardi et al., J. Control. Release 2015 (PMID: 26359150) 实测时间点曲线 → pk_curves (黑圈标注各途径达峰时间 Tmax)</div>
      </div>
      <div class="chart-box">{div_3d_l}</div>
    </div>
    <div style="width: 508px;">
      <div class="chart-header">
        <div class="chart-title">图 3D(右)：各文献实测 Tmax (达峰时间, h) 与 t1/2 (半衰期, h) 对照图 (对数坐标)</div>
        <div class="chart-sub">数据源：汇总自 Pardi 2015 / Davies 2021 / Hassett 2019 / Messelodi 2026 → pk_bar_df &amp; df_pk_routes</div>
      </div>
      <div class="chart-box">{div_3d_r}</div>
    </div>
  </div>

  <div class="data-note">
    <b>图 3D 体内药代动力学 (Tmax / Cmax / AUC) 对比摘要：</b><br/>
    • <b>固定 50:10:38.5:1.5 (~80 nm) 下不同途径实测规律（Pardi 2015）</b>：<code>SC Tmax = 8.0 h, t1/2 = 18.2 h</code>（持续 6–7 d）；<code>IM Tmax = 6.0 h, t1/2 = 16.5 h</code>（持续 7–9 d）；<code>IV Tmax = 4.0 h, t1/2 = 6.8 h</code>（仅持续 2–3 d）。在分泌型单抗 NHP 模型（<code>Messelodi 2026</code>）中，局部间质给药将血清抗体 <code>Tmax</code> 从 <code>48–96 h</code> 延长至 <code>144 h (6 d)</code>，并将 <code>Cmax</code> 降低 <code>4.0–14.6 倍</code>。
  </div>

  <div class="chart-header">
    <div class="chart-title">表 3.4B：动物体内 mRNA 表达量 3 类检测指标对照表 (区分生物发光 FLuc、荧光蛋白 GFP/mCherry 与分泌蛋白 ELISA)</div>
    <div class="chart-sub">数据源：处理后表 bundle['df_assay_methods']</div>
  </div>
  {_df_to_html_table(df_assay_methods, compact=True)}
</div>

<!-- ==================== PAGE 12: TABLE 3.3B ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>⏱️ 模块 3 附表：表 3.3B 药代动力学 (Tmax / Cmax / t1/2 / AUC) 完整文献对照表</span>
    <span class="page-tag">第 12 / {total_pages} 页</span>
  </div>
  <div class="chart-header">
    <div class="chart-title">表 3.3B：6 项四组分 (&gt;0) · mRNA · In Vivo 药代动力学 (Tmax / Cmax / t1/2 / AUC) 完整文献对照表</div>
    <div class="chart-sub">数据源：处理后表 bundle['df_pk_routes'] (涵盖 Hassett 2019, Davies 2021, Messelodi 2026, Pardi 2015, Miao 2019, Geall 2012)</div>
  </div>
  {_df_to_html_table(df_pk_routes, compact=True)}
</div>

<!-- ==================== PAGE 13: TABLE 4.1 (ALL 21 SC RECORDS) & TABLE 3.4A ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📋 模块 4 附表：LNP_ATLAS 全部 21 条皮下注射 (SC) 实测完整明细表 &amp; 模块 3 数据源清单</span>
    <span class="page-tag">第 13 / {total_pages} 页</span>
  </div>
  <div class="chart-header">
    <div class="chart-title">表 4.1 (SC 全集)：LNP_ATLAS 全部 21 条皮下注射 (Subcutaneous, SC) 四组分 (&gt;0) · mRNA · In Vivo 实测记录明细表</div>
    <div class="chart-sub">数据源：data/raw/LNP_ATLAS.csv → df_atlas_sc_im[route == 'Subcutaneous'] (共 21 条：#862–#874, #949–#959, #1025)</div>
  </div>
  {_df_to_html_table(sc_detail_df, compact=True)}

  <div class="chart-header">
    <div class="chart-title">表 3.4A：模块 3 (图 3A–3D) 数据集与处理后表映射清单</div>
    <div class="chart-sub">明确列出模块 3 各图表对应的原始 CSV 文件、处理后表名、筛选条件与样本数</div>
  </div>
  {_df_to_html_table(tab3_map_df, compact=True)}
</div>

<!-- ==================== PAGE 14: TABLE 4.2 (DATA LINEAGE MASTER TABLE) ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📋 模块 4 附表：全站图表与数据血缘总表 (Data Lineage Master Table)</span>
    <span class="page-tag">第 14 / {total_pages} 页</span>
  </div>
  <div class="chart-header">
    <div class="chart-title">表 4.2：全站图表与数据血缘总表 (Data Lineage Master Table — 100% 原始文献溯源与零插补承诺)</div>
    <div class="chart-sub">数据源：bundle['df_master_lineage'] (绑定 raw_csv_file、processed_df_name、filter_condition 与真实非空样本量 n)</div>
  </div>
  {_df_to_html_table(df_master_lineage, compact=True)}
</div>

<!-- ==================== PAGE 15: TABLE 4.3A (7-GATE QC) & TABLE 4.3B (CROSS-DATASET DEDUP AUDIT) ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📋 模块 4 附表：新数据集入库 7 重科学质检 (7-Gate QC) 与跨库复合指纹去重审计表</span>
    <span class="page-tag">第 15 / {total_pages} 页</span>
  </div>
  <div class="chart-header">
    <div class="chart-title">表 4.3A：新数据集入库 7 重科学质检关卡 (7-Gate Ingestion &amp; QC Pipeline) 逐级审计表</div>
    <div class="chart-sub">数据源：bundle['df_7gate_audit'] (严禁未经清洗直接拼接，缺失值一律保留 NaN，零插补)</div>
  </div>
  {_df_to_html_table(df_7gate_audit, compact=True, dense=True)}

  <div class="chart-header">
    <div class="chart-title">表 4.3B：Gate 6 跨库复合指纹去重与互补字段合并审计表 (Cross-Dataset Deduplication &amp; Enrichment)</div>
    <div class="chart-sub">数据源：bundle['df_gate6_dedup_audit'] (基于 DOI/PMID + 四组分摩尔比 + 脂质结构 + 给药途径复合指纹去重，严禁重复计数 n)</div>
  </div>
  {_df_to_html_table(df_gate6_dedup_audit, compact=True, dense=True)}
</div>

<!-- ==================== PAGE 16: TABLE 4.4 (LNP_HSC_ATLAS_2025 ALL 27 RECORDS) ==================== -->
<div class="pdf-page">
  <div class="section-bar">
    <span>📋 模块 4 附表：LNP_HSC_ATLAS_2025 四组分 (&gt;0) · 纯 mRNA · 小鼠 IV 肝外骨髓靶向与 PRELIVE 1–14 正交 DoE 实测表 (共 27 条)</span>
    <span class="page-tag">第 16 / {total_pages} 页</span>
  </div>
  <div class="chart-header">
    <div class="chart-title">表 4.4：LNP_HSC_ATLAS_2025 全部 27 条无共价第5脂质 · 四组分 (&gt;0) · 纯 mRNA · 小鼠 IV 体内实测明细表</div>
    <div class="chart-sub">数据源：data/raw/LNP_HSC_ATLAS_2025.csv (331条中严格通过7重质检的 27 条：含 hanafy_2025 PRELIVE LNP 1–14 四组分正交 DoE、kim_2024 F1_LNP67 [35:15:47.5:2.5 DOTAP] vs F4_LP01、chander_2023、xu_2026、zhao_2026)</div>
  </div>
  {_df_to_html_table(hsc_detail_df, compact=True, dense=True)}
</div>

</body>
</html>
"""

    out_path = Path(output_pdf_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_path = out_path.with_suffix(".html")
    html_path.write_text(html_doc, encoding="utf-8")

    chrome_bin = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    cmd = [
        chrome_bin,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_path}",
        "--virtual-time-budget=8000",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


if __name__ == "__main__":
    p = generate_dashboard_pdf()
    print(f"Generated PDF at: {p} ({p.stat().st_size / 1024:.1f} KB)")
