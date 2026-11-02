"""SC vs IM Four-Component (>0) Pure mRNA In Vivo Empirical Data Workbench."""

from __future__ import annotations

import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.sc_tce_platform.empirical_analysis import save_empirical_bundle

st.set_page_config(
    page_title="SC vs IM 四组分 mRNA 体内实测数据看板",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .main-header {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 41, 59, 0.92) 100%);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 12px;
        padding: 14px 20px;
        margin-bottom: 12px;
    }
    .chart-header {
        background: rgba(15, 23, 42, 0.90);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-left: 4px solid #38bdf8;
        border-radius: 6px;
        padding: 8px 12px;
        margin-top: 6px;
        margin-bottom: 4px;
    }
    .chart-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #f8fafc;
        line-height: 1.4;
        margin: 0;
    }
    .chart-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        line-height: 1.35;
        margin: 2px 0 0 0;
    }
    .table-header {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-left: 4px solid #10b981;
        border-radius: 6px;
        padding: 8px 12px;
        margin-top: 6px;
        margin-bottom: 8px;
    }
    .data-note {
        background: rgba(15, 23, 42, 0.82);
        border-left: 3px solid #38bdf8;
        border-top: 1px solid rgba(56, 189, 248, 0.20);
        border-right: 1px solid rgba(56, 189, 248, 0.20);
        border-bottom: 1px solid rgba(56, 189, 248, 0.20);
        border-radius: 0 8px 8px 0;
        padding: 10px 14px;
        margin-top: 4px;
        margin-bottom: 12px;
        font-size: 0.86rem;
        line-height: 1.58;
        color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_chart_header(title_text: str, source_text: str) -> None:
    """Render an auto-wrapping chart title and data-source subtitle outside the Plotly SVG canvas."""
    st.markdown(
        f"<div class='chart-header'>"
        f"<div class='chart-title'>{title_text}</div>"
        f"<div class='chart-sub'>数据源：{source_text}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_table_header(title_text: str, source_text: str) -> None:
    """Render a clean table header card with explicit dataset and processed table provenance."""
    st.markdown(
        f"<div class='table-header'>"
        f"<div class='chart-title'>{title_text}</div>"
        f"<div class='chart-sub'>数据源：{source_text}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_data_note(html_text: str) -> None:
    st.markdown(f"<div class='data-note'>{html_text}</div>", unsafe_allow_html=True)


def apply_dark_layout(
    fig: go.Figure,
    height: int = 480,
    bottom_margin: int = 110,
    top_margin: int = 38,
    left_margin: int = 55,
    right_margin: int = 30,
    legend_y: float = -0.20,
) -> go.Figure:
    """Apply dark layout with externalized title, auto-margins on axes, and bottom legend."""
    fig.update_layout(
        template="plotly_dark",
        title_text="",
        height=height,
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(family="Inter, sans-serif", size=11.5, color="#e2e8f0"),
        margin=dict(l=left_margin, r=right_margin, t=top_margin, b=bottom_margin),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(15, 23, 42, 0.88)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    if fig.layout.legend.title.text is None:
        fig.layout.legend.title.text = ""
    # Style any make_subplots annotations so they never overflow
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            ann.font = dict(size=11.5, color="#f8fafc")
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.14)",
        zeroline=False,
        title_standoff=8,
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.14)",
        zeroline=False,
        title_standoff=8,
        automargin=True,
    )
    # Prevent Plotly.js from rendering 'undefined' when axis title object has standoff but no text
    for k in fig.layout:
        if k.startswith("xaxis") or k.startswith("yaxis"):
            ax = fig.layout[k]
            if ax.title.text is None:
                ax.title.text = ""
    return fig


@st.cache_resource(show_spinner="正在加载实测数据集...")
def load_bundle():
    pkl_path = "data/processed/empirical_bundle.pkl"
    if os.path.exists(pkl_path):
        try:
            b = joblib.load(pkl_path)
            if (
                "df_im_sc_cohorts" in b
                and "df_master_lineage" in b
                and "df_7gate_audit" in b
                and "df_hsc_atlas" in b
                and len(b["df_hsc_atlas"]) == 27
            ):
                return b
        except Exception:
            pass
    return save_empirical_bundle(output_path=pkl_path)


bundle = load_bundle()
df_atlas: pd.DataFrame = bundle["df_atlas"]
df_lnpdb_dedup: pd.DataFrame = bundle["df_lnpdb_dedup"]
df_witten_4comp: pd.DataFrame = bundle["df_witten_4comp"]
df_im_mrna_invivo: pd.DataFrame = bundle["df_im_mrna_invivo"]
df_hsc_atlas: pd.DataFrame = bundle["df_hsc_atlas"]
df_atlas_sc_im_quant: pd.DataFrame = bundle["df_atlas_sc_im_quant"]
df_assay_methods: pd.DataFrame = bundle["df_assay_methods"]
df_pk_routes: pd.DataFrame = bundle["df_pk_routes"]
df_im_sc_cohorts: pd.DataFrame = bundle["df_im_sc_cohorts"]
df_doe_40131321: pd.DataFrame = bundle["df_doe_40131321"]
df_metadata_registry: pd.DataFrame = bundle["df_metadata_registry"]
df_7gate_audit: pd.DataFrame = bundle["df_7gate_audit"]
df_gate6_dedup_audit: pd.DataFrame = bundle["df_gate6_dedup_audit"]
df_master_lineage: pd.DataFrame = bundle["df_master_lineage"]

df_atlas_sc_im = df_atlas[df_atlas["route"].isin(["Subcutaneous", "Intramuscular"])].copy()

with st.sidebar:
    st.markdown("### 数据筛选参数")
    st.caption(
        "7重质检固定准入条件：\n"
        "• Gate 1: 绑定 DOI / PMID / PMCID\n"
        "• Gate 2: 四组分摩尔比均 > 0（第 5 组分 = 0）\n"
        "• Gate 3: 载荷 = 100% 纯 mRNA\n"
        "• Gate 4: 模型 = 100% In Vivo 动物体内实测\n"
        "• Gate 5–7: RDKit 描述符、跨库复合指纹去重、微环境核查"
    )
    strict_named_peg = st.checkbox(
        "具名四组分口径（剔除 PMID:37480759 中 PEG_name=Unknown 的 260 条；取消勾选切换为全量口径）",
        value=True,
    )
    max_size_cut = st.slider("粒径筛选上限 Size (nm)", 60.0, 150.0, 100.0, 5.0)
    max_pdi_cut = st.slider("PDI 筛选上限", 0.05, 0.35, 0.20, 0.01)
    min_ee_cut = st.slider("包封率筛选下限 EE (%)", 50.0, 95.0, 75.0, 5.0)
    focus_core_range = st.checkbox("坐标轴聚焦主分布区 (Size 44–190 nm, PEG 0.0–10.5%)", value=True)
    pdf_report_path = "exports/SC_vs_IM_4Comp_mRNA_InVivo_Report.pdf"
    if os.path.exists(pdf_report_path):
        with open(pdf_report_path, "rb") as f_pdf:
            st.download_button(
                label="📄 导出全站图表与数据说明报告 (16页 PDF)",
                data=f_pdf.read(),
                file_name="SC_vs_IM_4Comp_mRNA_InVivo_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
    playbook_pdf_path = "exports/IM_to_SC_Conversion_Playbook.pdf"
    if os.path.exists(playbook_pdf_path):
        with open(playbook_pdf_path, "rb") as f_pb:
            st.download_button(
                label="🧭 导出 IM→SC 处方转换决策指南 (6页 PDF)",
                data=f_pb.read(),
                file_name="IM_to_SC_Conversion_Playbook.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

if strict_named_peg:
    df_im_active = df_im_mrna_invivo[
        ~df_im_mrna_invivo["PEG_name"].astype(str).str.lower().isin(["unknown", "none", "nan"])
    ].copy()
else:
    df_im_active = df_im_mrna_invivo.copy()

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
n_im_merged = n_im_atlas + n_im_lnpdb_witten
n_iv_atlas = int(len(iv_atlas_sub))
n_iv_lnpdb = int(len(iv_lnpdb_sub))
n_iv_witten = int(len(iv_witten_sub))
n_iv_hsc = int(len(iv_hsc_sub))
n_iv_merged = n_iv_atlas + n_iv_lnpdb + n_iv_witten + n_iv_hsc
n_total_all = n_sc_atlas + n_im_merged + n_iv_merged

filtered_atlas = df_atlas_sc_im[
    (df_atlas_sc_im["size_nm_obs"] <= max_size_cut)
    & (df_atlas_sc_im["pdi_obs"].isna() | (df_atlas_sc_im["pdi_obs"] <= max_pdi_cut))
    & (df_atlas_sc_im["ee_pct_obs"].isna() | (df_atlas_sc_im["ee_pct_obs"] >= min_ee_cut))
].copy()
n_sc_pass = int((filtered_atlas["route"] == "Subcutaneous").sum())
n_im_pass = int((filtered_atlas["route"] == "Intramuscular").sum())

st.markdown(
    """
    <div class="main-header">
        <h3 style="margin:0; color:#f8fafc;">SC (皮下) vs IM (肌注) vs IV (静注) 四组分 (&gt;0) · 纯 mRNA · 动物体内 (In Vivo) 实测数据对比平台</h3>
        <p style="margin:6px 0 0 0; color:#cbd5e1; font-size:0.88rem;">
            7重质检准入：<code>IL &gt; 0, HL &gt; 0, Chol &gt; 0, PEG &gt; 0, 第5组分 = 0</code> ｜ 载荷：<code>100% 纯 mRNA</code> ｜ 模型：<code>100% In Vivo 动物实测</code> ｜ 跨库整合去重：<code>LNP_ATLAS + LNPDB + Witten 2024 + LNP_HSC_ATLAS 2025 + Europe PMC PK/DoE</code>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("SC + IM + IV 体内总样本数", f"{n_total_all:,} 条", f"具名口径 1,833 条 / 全量口径 2,093 条")
c2.metric("皮下注射 (SC) 体内样本", f"{n_sc_atlas} 条", f"100% 具实测 Size | 当前达标: {n_sc_pass} 条")
c3.metric("肌肉注射 (IM) 体内合并样本", f"{n_im_merged} 条", f"ATLAS {n_im_atlas} 条 (达标 {n_im_pass}) + LNPDB/Witten {n_im_lnpdb_witten} 条")
c4.metric("静脉注射 (IV) 体内对照样本", f"{n_iv_merged:,} 条", f"ATLAS {n_iv_atlas} + LNPDB {n_iv_lnpdb:,} + Witten {n_iv_witten} + HSC {n_iv_hsc}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. SC vs IM vs IV 四组分处方配比与脂质选型对比",
    "📐 2. SC vs IM 实测理化性质与配比耦合规律",
    "⏱️ 3. SC vs IM 体内表达模态与药代动力学 (Tmax / Cmax / t1/2 / AUC)",
    "📋 4. 全样本可审计明细库与数据血缘总表 (7-Gate QC)",
])

# ==============================================================================
# TAB 1: SC vs IM vs IV FORMULATION RATIO & LIPID SELECTION COMPARISON
# ==============================================================================
with tab1:
    sc_grp_lbl = f"SC 皮下 (n={n_sc_atlas})"
    im_grp_lbl = f"IM 肌注 (n={n_im_merged})"
    iv_grp_lbl = f"IV 静注 (n={n_iv_merged})"

    unified_ratio_rows = []
    for _, r in sc_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/LNP_ATLAS.csv",
            "processed_table": "df_atlas_sc_im",
            "used_in_charts": "图1A, 图1B, 图1C, 图2A–2D",
            "short_group": sc_grp_lbl,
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
            "short_group": im_grp_lbl,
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
            "short_group": im_grp_lbl,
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
            "processed_table": "iv_atlas_sub",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": iv_grp_lbl,
            "route": "IV",
            "record_id": str(r["record_id"]),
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
            "processed_table": "iv_lnpdb_sub",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": iv_grp_lbl,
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
            "size_nm": float(r["Experiment_value"]) if str(r["Experiment_method"]) == "diameter" else np.nan,
            "ee_pct": np.nan,
            "pdi": np.nan,
            "zeta_mv": np.nan,
            "source_ref": str(r["publication_id"]),
        })
    for _, r in iv_witten_sub.iterrows():
        unified_ratio_rows.append({
            "raw_csv_file": "data/raw/WITTEN_NATBIOTECH_2024.csv",
            "processed_table": "iv_witten_sub",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": iv_grp_lbl,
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
            "processed_table": "iv_hsc_sub",
            "used_in_charts": "图1A, 图1B, 图1C",
            "short_group": iv_grp_lbl,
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

    # --------------------------------------------------------------------------
    # Fig 1A: 1x4 Subplots Box + All Data Points for IL%, HL%, Chol%, PEG%
    # --------------------------------------------------------------------------
    render_chart_header(
        f"图 1A：SC 皮下 (n={n_sc_atlas})、IM 肌注 (n={n_im_merged}) 与 IV 静注 (n={n_iv_merged}) 四组分摩尔比分布对比 (合并四库共 {len(df_all_ratios):,} 条)",
        "data/raw/LNP_ATLAS.csv + LNPDB.csv + WITTEN_NATBIOTECH_2024.csv + LNP_HSC_ATLAS_2025.csv → 合并表 df_all_ratios (IL 与 Chol 子图设 dtick=10 并标注 50% 红虚线)",
    )
    fig_1a = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=(
            "1. 可电离脂质 IL (mol%)",
            "2. 辅助脂质 HL (mol%)",
            "3. 胆固醇 Chol (mol%)",
            "4. PEG-脂质 (mol%)",
        ),
        horizontal_spacing=0.06,
    )
    group_specs = [
        (sc_grp_lbl, f"SC 皮下注射 (n={n_sc_atlas})", "#10b981"),
        (im_grp_lbl, f"IM 肌肉注射 (合并三库, n={n_im_merged})", "#38bdf8"),
        (iv_grp_lbl, f"IV 静脉注射 (合并四库, n={n_iv_merged})", "#a855f7"),
    ]
    comp_cols = [
        ("il_mol_pct", "摩尔比 (mol%)", 1),
        ("hl_mol_pct", "", 2),
        ("chol_mol_pct", "", 3),
        ("peg_mol_pct", "", 4),
    ]
    for c_col, c_title, col_idx in comp_cols:
        for s_grp, full_lbl, clr in group_specs:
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
                    jitter=0.42,
                    pointpos=0.0,
                    boxmean=True,
                    marker=dict(size=5.5, color=clr, opacity=0.72, line=dict(width=0.5, color="#ffffff")),
                    line=dict(color=clr, width=1.8),
                    fillcolor="rgba(15, 23, 42, 0.45)",
                    hovertext=(
                        "<b>" + sub_g["record_id"] + " (" + sub_g["route"] + ")</b>"
                        + "<br>摩尔比: " + sub_g["molar_ratio_str"]
                        + "<br>四组分: " + sub_g["il_name"] + " / " + sub_g["hl_name"] + " / Chol / " + sub_g["peg_name"]
                        + "<br>原始文件: " + sub_g["raw_csv_file"]
                    ),
                    hoverinfo="y+text",
                ),
                row=1,
                col=col_idx,
            )
        fig_1a.update_yaxes(title_text=c_title, row=1, col=col_idx)
        if col_idx in (1, 3):
            fig_1a.update_yaxes(dtick=10, row=1, col=col_idx)
            fig_1a.add_hline(
                y=50.0,
                line_dash="dash",
                line_color="#ef4444",
                line_width=1.8,
                annotation_text="<b>50%</b>",
                annotation_position="top right",
                annotation_font=dict(size=10.5, color="#ef4444"),
                row=1,
                col=col_idx,
            )
        elif col_idx == 2:
            fig_1a.update_yaxes(dtick=10, row=1, col=col_idx)

    apply_dark_layout(fig_1a, height=460, bottom_margin=105, top_margin=42, legend_y=-0.20)
    st.plotly_chart(fig_1a, use_container_width=True, theme=None)

    # --------------------------------------------------------------------------
    # Fig 1B & Fig 1C: 100% Stacked Bar of Structured Formulations + Helper/PEG Lipid Breakdown
    # --------------------------------------------------------------------------
    col_1b, col_1c = st.columns([1.12, 0.88])

    with col_1b:
        render_chart_header(
            "图 1B：SC、IM 与 IV 四组分摩尔比 100% 堆叠水平对比 (宽度≥6.5% 显式标注数值，窄段悬停查看)",
            "df_all_ratios 聚合生成 stack_df (上:三大途径全组均值 ｜ 中:同配比跨途径配对 ｜ 下:主流骨架按IL%排序)",
        )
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
            ("IM", "34.1 : 15.6 : 45.4 : 4.88", "🔵 [IM·高PEG] 34.1:15.6:45.4:4.88"),
            ("IV", "35.0 : 16.0 : 46.5 : 2.50", "🟣 [IV·主流] 35.0:16.0:46.5:2.50"),
            ("IM", "35.0 : 16.0 : 46.5 : 2.50", "🔵 [IM·主流] 35.0:16.0:46.5:2.50"),
            ("SC", "38.5 : 17.6 : 41.2 : 2.75", "🟢 [SC·主力] 38.5:17.6:41.2:2.75"),
            ("IM", "40.0 : 30.0 : 28.5 : 1.50", "🔵 [IM·主流] 40.0:30.0:28.5:1.50"),
            ("IV", "50.0 : 10.0 : 38.5 : 1.50", "🟣 [IV·主流] 50.0:10.0:38.5:1.50"),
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
            (iv_grp_lbl, f"★ [全组均值·IV] 合并三库 (n={n_iv_merged})"),
            (im_grp_lbl, f"★ [全组均值·IM] 合并三库 (n={n_im_merged})"),
            (sc_grp_lbl, f"★ [全组均值·SC] LNP_ATLAS (n={n_sc_atlas})"),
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
                    f"实测中位粒径: {sz_m:.1f} nm | 实测中位 EE: {ee_m:.1f}%"
                    if pd.notna(sz_m)
                    else "全组均为动物体内表达记录"
                ),
            })

        stack_df = pd.DataFrame(stack_rows)

        fig_1b = go.Figure()
        for comp_key, comp_label, comp_color in [
            ("il_pct", "第1组分: IL (mol%)", "#38bdf8"),
            ("hl_pct", "第2组分: HL (mol%)", "#f59e0b"),
            ("chol_pct", "第3组分: Chol (mol%)", "#a855f7"),
            ("peg_pct", "第4组分: PEG (mol%)", "#10b981"),
        ]:
            fig_1b.add_trace(
                go.Bar(
                    y=stack_df["y_label"],
                    x=stack_df[comp_key],
                    name=comp_label,
                    orientation="h",
                    marker=dict(color=comp_color, line=dict(width=0.8, color="#0f172a")),
                    text=stack_df[comp_key].map(lambda v: f"{v:.1f}%" if v >= 6.5 else ""),
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=9.5, color="#0f172a" if comp_key in ("il_pct", "hl_pct", "peg_pct") else "#ffffff"),
                    hovertext=(
                        "<b>" + stack_df["y_label"] + "</b>"
                        + f"<br><b>{comp_label}: " + stack_df[comp_key].round(2).astype(str) + "%</b>"
                        + "<br>完整四组分: IL=" + stack_df["il_pct"].round(1).astype(str) + "% | HL=" + stack_df["hl_pct"].round(1).astype(str) + "% | Chol=" + stack_df["chol_pct"].round(1).astype(str) + "% | PEG=" + stack_df["peg_pct"].round(2).astype(str) + "%"
                        + "<br>" + stack_df["hover_detail"]
                    ),
                    hoverinfo="text",
                )
            )
        fig_1b.update_layout(
            barmode="stack",
            xaxis_title="四组分摩尔百分比 (0–100 mol%)",
            yaxis_title="",
            yaxis=dict(categoryorder="array", categoryarray=stack_df["y_label"].tolist(), tickfont=dict(size=10)),
        )
        fig_1b.update_xaxes(range=[0, 100.5])
        apply_dark_layout(fig_1b, height=540, bottom_margin=105, top_margin=18, left_margin=10, right_margin=18, legend_y=-0.16)
        st.plotly_chart(fig_1b, use_container_width=True, theme=None)

    with col_1c:
        render_chart_header(
            "图 1C：SC、IM 与 IV 辅助磷脂 (HL) 及 PEG-脂质结构选型构成比 (%)",
            "df_all_ratios 按辅助脂质 (DSPC vs DOPE vs DOTAP) 与 PEG 酰基链分类统计 (对应下方表 1.1 & 表 1.3)",
        )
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
            return "未具名 PEG (1.5%)"

        df_all_ratios["peg_cat"] = df_all_ratios["peg_name"].map(classify_peg)

        fig_1c = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("辅助脂质 (HL) 占比", "PEG-脂质占比"),
            horizontal_spacing=0.14,
        )

        hl_colors = {
            "DOPE (不饱和磷脂)": "#f59e0b",
            "DSPC (饱和磷脂)": "#38bdf8",
            "DOTAP / 其他": "#a855f7",
        }
        hl_ct = (
            df_all_ratios.groupby(["short_group", "hl_cat"])["record_id"]
            .count()
            .unstack(fill_value=0)
        )
        hl_pct_df = hl_ct.div(hl_ct.sum(axis=1), axis=0) * 100.0
        grp_order = [sc_grp_lbl, im_grp_lbl, iv_grp_lbl]
        hl_pct_df = hl_pct_df.reindex(grp_order)
        hl_ct = hl_ct.reindex(grp_order)

        for hl_k, clr in hl_colors.items():
            if hl_k in hl_pct_df.columns:
                vals = hl_pct_df[hl_k]
                cnts = hl_ct[hl_k]
                fig_1c.add_trace(
                    go.Bar(
                        x=hl_pct_df.index,
                        y=vals,
                        name=f"HL: {hl_k}",
                        marker=dict(color=clr),
                        text=[f"{v:.0f}% (n={c})" if v >= 10 else "" for v, c in zip(vals, cnts)],
                        textposition="inside",
                        textfont=dict(size=9.5),
                    ),
                    row=1,
                    col=1,
                )

        peg_colors = {
            "C14 DMG/DMPE/C14-PEG": "#10b981",
            "C14 ALC-0159": "#34d399",
            "Ceramide-PEG2000": "#2dd4bf",
            "C16/C18 长链 PEG": "#f43f5e",
            "未具名 PEG (1.5%)": "#64748b",
        }
        peg_ct = (
            df_all_ratios.groupby(["short_group", "peg_cat"])["record_id"]
            .count()
            .unstack(fill_value=0)
        )
        peg_pct_df = peg_ct.div(peg_ct.sum(axis=1), axis=0) * 100.0
        peg_pct_df = peg_pct_df.reindex(grp_order)
        peg_ct = peg_ct.reindex(grp_order)

        for peg_k, clr in peg_colors.items():
            if peg_k in peg_pct_df.columns:
                vals = peg_pct_df[peg_k]
                cnts = peg_ct[peg_k]
                fig_1c.add_trace(
                    go.Bar(
                        x=peg_pct_df.index,
                        y=vals,
                        name=f"PEG: {peg_k}",
                        marker=dict(color=clr),
                        text=[f"{v:.0f}% (n={c})" if v >= 10 else "" for v, c in zip(vals, cnts)],
                        textposition="inside",
                        textfont=dict(size=9.5),
                    ),
                    row=1,
                    col=2,
                )

        fig_1c.update_layout(barmode="stack")
        fig_1c.update_yaxes(title_text="样本占比 (%)", range=[0, 105], row=1, col=1)
        fig_1c.update_yaxes(range=[0, 105], row=1, col=2)
        apply_dark_layout(fig_1c, height=540, bottom_margin=135, top_margin=38, legend_y=-0.22)
        st.plotly_chart(fig_1c, use_container_width=True, theme=None)

    render_data_note(
        f"<b>图 1A–1C 全样本配比统计摘要（当前显示总计 {len(df_all_ratios):,} 条记录；双口径对照：具名口径 1,833 条 vs 全量口径 2,093 条）：</b><br>"
        f"• <b>四组分中位数对比</b>：<code>SC 皮下 (n={n_sc_atlas})</code> 为 <code>IL 38.5% / HL 10.0% / Chol 41.2% / PEG 2.50%</code>；"
        f"<code>IM 肌注 (具名 n=349 / 全量 n=609)</code> 为 <code>IL 35.0% [全量 40.0%] / HL 16.0% / Chol 46.5% [全量 38.5%] / PEG 2.50% [全量 1.50%]</code>；"
        f"<code>IV 静注 (n={n_iv_merged}, 含 LNP_HSC_ATLAS 27条肝外骨髓靶向队列)</code> 为 <code>IL 35.0% / HL 16.0% / Chol 46.5% / PEG 2.50%</code>。<br>"
        f"• <b>50% 红虚线边界意义</b>：在图 1A 的 <code>IL</code> 与 <code>Chol</code> 子图中，<code>50%</code> 红虚线清晰界定了传统 <code>50:10:38.5:1.5</code> 阳离子主导骨架与皮下/淋巴结引流优选的低 IL 高胆固醇骨架（<code>35–38.5 : 16–17.6 : 41.2–46.5 : 2.5–2.75</code>）。"
    )

    t1_sub1, t1_sub2, t1_sub3, t1_sub4 = st.tabs([
        f"表 1.1: 全样本配比合并表 (n={len(df_all_ratios):,})",
        f"表 1.2: 图1B 堆叠图聚合表 (n={len(stack_df)})",
        "表 1.3: SC vs IM vs IV 双口径统计汇总表",
        "表 1.4: 9大文献队列对照表",
    ])
    with t1_sub1:
        render_table_header(
            f"表 1.1：图 1A–1C 合并处理后全样本配比审计表 (共 {len(df_all_ratios):,} 条)",
            "data/raw/LNP_ATLAS.csv + LNPDB.csv + WITTEN_NATBIOTECH_2024.csv + LNP_HSC_ATLAS_2025.csv → 处理后表 df_all_ratios",
        )
        t1_audit_disp = df_all_ratios[
            [
                "raw_csv_file",
                "processed_table",
                "used_in_charts",
                "short_group",
                "route",
                "record_id",
                "il_name",
                "hl_name",
                "chol_name",
                "peg_name",
                "molar_ratio_str",
                "il_mol_pct",
                "hl_mol_pct",
                "chol_mol_pct",
                "peg_mol_pct",
                "size_nm",
                "ee_pct",
                "pdi",
                "zeta_mv",
                "source_ref",
            ]
        ].rename(columns={
            "raw_csv_file": "数据源文件",
            "processed_table": "处理后表名",
            "used_in_charts": "对应图表",
            "short_group": "数据分组",
            "route": "途径",
            "record_id": "记录编号",
            "il_name": "IL名称",
            "hl_name": "HL名称",
            "chol_name": "Chol名称",
            "peg_name": "PEG名称",
            "molar_ratio_str": "摩尔比(IL:HL:Chol:PEG)",
            "il_mol_pct": "IL%",
            "hl_mol_pct": "HL%",
            "chol_mol_pct": "Chol%",
            "peg_mol_pct": "PEG%",
            "size_nm": "Size(nm)",
            "ee_pct": "EE(%)",
            "pdi": "PDI",
            "zeta_mv": "Zeta(mV)",
            "source_ref": "文献DOI/PMID",
        })
        st.dataframe(t1_audit_disp, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 导出表 1.1 全样本配比审计表 ({len(t1_audit_disp):,} 条, CSV)",
            data=t1_audit_disp.to_csv(index=False).encode("utf-8-sig"),
            file_name="tab1_fig1abc_merged_ratios_audit.csv",
            mime="text/csv",
        )
    with t1_sub2:
        render_table_header(
            f"表 1.2：图 1B 结构化水平堆叠图逐行聚合审计表 (共 {len(stack_df)} 行)",
            "由 df_all_ratios 按 (给药途径, 归一化四组分摩尔比) 聚合生成 → 处理后表 stack_df",
        )
        stack_audit = stack_df.iloc[::-1].rename(columns={
            "y_label": "图1B行标签(从上到下)",
            "il_pct": "IL均值(%)",
            "hl_pct": "HL均值(%)",
            "chol_pct": "Chol均值(%)",
            "peg_pct": "PEG均值(%)",
            "hover_detail": "代表脂质与粒径/EE摘要",
        })
        st.dataframe(stack_audit, use_container_width=True, hide_index=True)
    with t1_sub3:
        render_table_header(
            "表 1.3：SC、IM 与 IV 四组分摩尔比及理化参数分位数统计汇总表（含具名口径 vs 全量口径对照）",
            "同步展示具名四组分口径 (IM n=349) 与含 Unknown-PEG 全量口径 (IM n=609) 及 IV 对照 (n=1,463, 含 LNP_HSC_ATLAS 27条)",
        )
        im_named_only = df_im_mrna_invivo[
            ~df_im_mrna_invivo["PEG_name"].astype(str).str.lower().isin(["unknown", "none", "nan"])
        ].copy()
        im_merged_named = pd.concat(
            [
                im_sub[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "molar_ratio_str"]],
                im_named_only[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "molar_ratio_str"]],
            ],
            ignore_index=True,
        )
        im_merged_all_df = pd.concat(
            [
                im_sub[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "molar_ratio_str"]],
                df_im_mrna_invivo[["il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "molar_ratio_str"]],
            ],
            ignore_index=True,
        )
        iv_merged_df = df_all_ratios[df_all_ratios["route"] == "IV"].copy()
        stat_rows = []
        for label_g, src_f, tbl_n, df_g, phys_src in [
            ("SC 皮下注射 (具名=全量)", "LNP_ATLAS.csv", "sc_sub", sc_sub, sc_sub),
            ("IM 肌肉注射 · 具名四组分口径", "ATLAS + LNPDB(具名) + Witten", "im_merged_named", im_merged_named, im_sub),
            ("IM 肌肉注射 · 含Unknown全量口径", "ATLAS + LNPDB(全量) + Witten", "im_merged_all_df", im_merged_all_df, im_sub),
            ("IV 静脉注射 · 合并对照", "ATLAS + LNPDB + Witten + HSC_ATLAS", "iv_merged_df", iv_merged_df, iv_atlas_sub),
        ]:
            sz = phys_src["size_nm_obs"].dropna()
            pd_s = phys_src["pdi_obs"].dropna()
            ee_s = phys_src["ee_pct_obs"].dropna()
            zt_s = phys_src["zeta_mv_obs"].dropna()
            row_d = {
                "数据分组与统计口径": label_g,
                "数据源文件": src_f,
                "处理后表名": tbl_n,
                "样本数 (n)": int(len(df_g)),
                "IL中位数 [P25–P75] (%)": f"{df_g['il_mol_pct'].median():.1f} [{df_g['il_mol_pct'].quantile(0.25):.1f}–{df_g['il_mol_pct'].quantile(0.75):.1f}]",
                "HL中位数 [P25–P75] (%)": f"{df_g['hl_mol_pct'].median():.1f} [{df_g['hl_mol_pct'].quantile(0.25):.1f}–{df_g['hl_mol_pct'].quantile(0.75):.1f}]",
                "Chol中位数 [P25–P75] (%)": f"{df_g['chol_mol_pct'].median():.1f} [{df_g['chol_mol_pct'].quantile(0.25):.1f}–{df_g['chol_mol_pct'].quantile(0.75):.1f}]",
                "PEG中位数 [P25–P75] (%)": f"{df_g['peg_mol_pct'].median():.2f} [{df_g['peg_mol_pct'].quantile(0.25):.2f}–{df_g['peg_mol_pct'].quantile(0.75):.2f}]",
                "高频摩尔比": ", ".join(df_g["molar_ratio_str"].value_counts().head(2).index.tolist()),
                "实测Size中位数[范围](nm)": f"{sz.median():.1f} [{sz.min():.1f}–{sz.max():.1f}] (n={len(sz)})" if len(sz) > 0 else "—",
                "实测EE中位数[范围](%)": f"{ee_s.median():.1f} [{ee_s.min():.1f}–{ee_s.max():.1f}] (n={len(ee_s)})" if len(ee_s) > 0 else "—",
                "实测PDI中位数(n)": f"{pd_s.median():.3f} (n={len(pd_s)})" if len(pd_s) > 0 else "—",
                "实测Zeta中位数(mV)": f"{zt_s.median():.2f} (n={len(zt_s)})" if len(zt_s) > 0 else "—",
            }
            stat_rows.append(row_d)
        st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)
    with t1_sub4:
        render_table_header(
            "表 1.4：SC 与 IM 9 大文献研究队列汇总对照表",
            "data/raw/LNP_ATLAS.csv + LNPDB.csv + WITTEN_NATBIOTECH_2024.csv → 处理后表 bundle['df_im_sc_cohorts']",
        )
        st.dataframe(df_im_sc_cohorts, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: SC vs IM SIZE / EE / PDI & RATIO-TO-PERFORMANCE RELATIONSHIPS
# ==============================================================================
with tab2:
    # --------------------------------------------------------------------------
    # Fig 2A: 1x4 Subplots comparing SC vs IM across Size (nm), EE (%), PDI, Zeta (mV)
    # --------------------------------------------------------------------------
    render_chart_header(
        "图 2A：SC 与 IM 实测理化指标全样本分布对比 (粒径 Size / 包封率 EE / PDI / Zeta 电位)",
        "data/raw/LNP_ATLAS.csv → 处理后表 df_atlas_sc_im (共 129 条：SC 21 条 + IM 108 条，对应下方表 2.1)",
    )
    fig_2a = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=(
            f"粒径 Size (nm) [虚线={max_size_cut:.0f}nm]",
            f"包封率 EE (%) [虚线={min_ee_cut:.0f}%]",
            f"PDI [虚线={max_pdi_cut:.2f}]",
            "Zeta (mV) [SC=9, IM=25]",
        ),
        horizontal_spacing=0.06,
    )
    phys_specs = [
        ("size_nm_obs", "Size (nm)", max_size_cut, 1),
        ("ee_pct_obs", "EE (%)", min_ee_cut, 2),
        ("pdi_obs", "PDI", max_pdi_cut, 3),
        ("zeta_mv_obs", "Zeta (mV)", 0.0, 4),
    ]
    for p_col, p_title, thresh_val, col_idx in phys_specs:
        for r_code, r_zh, r_clr, r_sym in [
            ("Subcutaneous", "SC 皮下注射", "#10b981", "diamond"),
            ("Intramuscular", "IM 肌肉注射", "#38bdf8", "circle"),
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
                    marker=dict(
                        size=7,
                        symbol=r_sym,
                        color=r_clr,
                        opacity=0.85,
                        line=dict(width=0.8, color="#ffffff"),
                    ),
                    line=dict(color=r_clr, width=1.8),
                    fillcolor="rgba(15, 23, 42, 0.45)",
                    hovertext=(
                        "<b>" + sub_p["record_id"] + " (" + r_zh + ")</b>"
                        + "<br>摩尔比: " + sub_p["molar_ratio_str"]
                        + "<br>四组分: " + sub_p["ionizable_lipid"].astype(str) + " / " + sub_p["helper_lipid"].astype(str) + " / Chol / " + sub_p["peg_lipid"].astype(str)
                        + "<br>Size=" + sub_p["size_nm_obs"].astype(str) + " nm | EE=" + sub_p["ee_pct_obs"].astype(str) + "% | PDI=" + sub_p["pdi_obs"].astype(str) + " | Zeta=" + sub_p["zeta_mv_obs"].astype(str) + " mV"
                    ),
                    hoverinfo="y+text",
                ),
                row=1,
                col=col_idx,
            )
        fig_2a.add_hline(
            y=thresh_val,
            line_dash="dash",
            line_color="#f59e0b",
            row=1,
            col=col_idx,
        )
        fig_2a.update_yaxes(title_text=p_title if col_idx == 1 else "", row=1, col=col_idx)

    apply_dark_layout(fig_2a, height=440, bottom_margin=105, top_margin=42, legend_y=-0.20)
    st.plotly_chart(fig_2a, use_container_width=True, theme=None)

    # --------------------------------------------------------------------------
    # Fig 2B & Fig 2C: Clean SC vs IM Size vs EE & PEG% x IL% colored by EE%
    # --------------------------------------------------------------------------
    col_2b, col_2c = st.columns(2)

    with col_2b:
        plot_pool = df_atlas_sc_im.dropna(subset=["size_nm_obs", "ee_pct_obs"]).copy()
        render_chart_header(
            f"图 2B：SC (菱形, n={(plot_pool['route']=='Subcutaneous').sum()}) 与 IM (圆/方, n={(plot_pool['route']=='Intramuscular').sum()}) 实测粒径 vs 包封率分布",
            "data/raw/LNP_ATLAS.csv → df_atlas_sc_im 中 Size 与 EE 同时非空子集 plot_pool (共 88 条，对应下方表 2.1)",
        )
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
            ("SC 皮下 · DSPC", "#10b981", "diamond", 13, 1.8),
            ("SC 皮下 · DOPE", "#34d399", "diamond-tall", 13, 1.8),
            ("IM 肌注 · DSPC", "#38bdf8", "circle", 9.5, 0.9),
            ("IM 肌注 · DOPE", "#f59e0b", "square", 9.0, 0.9),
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
                    marker=dict(
                        size=sz_m,
                        symbol=sym,
                        color=clr,
                        opacity=0.90,
                        line=dict(width=lw, color="#ffffff"),
                    ),
                    hovertext=(
                        "<b>" + sub_df["record_id"] + " (" + grp_name + ")</b>"
                        + "<br>摩尔比 (IL:HL:Chol:PEG): " + sub_df["molar_ratio_str"]
                        + "<br>四组分: " + sub_df["ionizable_lipid"].astype(str) + " / " + sub_df["helper_lipid"].astype(str) + " / Chol / " + sub_df["peg_lipid"].astype(str)
                        + "<br><b>粒径 Size = " + sub_df["size_nm_obs"].round(1).astype(str) + " nm | 包封率 EE = " + sub_df["ee_pct_obs"].round(1).astype(str) + "% | PDI = " + sub_df["pdi_obs"].astype(str) + "</b>"
                        + "<br>工艺: " + sub_df["mixing_method_label"]
                    ),
                    hoverinfo="text",
                )
            )

        fig_2b.add_vline(x=max_size_cut, line_dash="dash", line_color="#10b981")
        fig_2b.add_hline(y=min_ee_cut, line_dash="dash", line_color="#38bdf8")
        fig_2b.update_layout(
            xaxis_title="实测粒径 Size (nm)",
            yaxis_title="实测包封率 EE (%)",
        )
        if focus_core_range:
            fig_2b.update_xaxes(range=[44, 192])
            fig_2b.update_yaxes(range=[4, 105])
        apply_dark_layout(fig_2b, height=490, bottom_margin=115, top_margin=20)
        st.plotly_chart(fig_2b, use_container_width=True, theme=None)

    with col_2c:
        ratio_ee_pool = df_atlas_sc_im.dropna(subset=["peg_mol_pct", "il_mol_pct", "ee_pct_obs", "size_nm_obs"]).copy()
        if focus_core_range:
            ratio_ee_pool = ratio_ee_pool[ratio_ee_pool["peg_mol_pct"] <= 10.5].copy()

        sc_ree = ratio_ee_pool[ratio_ee_pool["route"] == "Subcutaneous"]
        im_ree = ratio_ee_pool[ratio_ee_pool["route"] == "Intramuscular"]

        render_chart_header(
            f"图 2C：SC (菱形, n={len(sc_ree)}) 与 IM (圆形, n={len(im_ree)}) 在 PEG% × IL% 下的包封率 (颜色) 与粒径 (点大小)",
            "data/raw/LNP_ATLAS.csv → df_atlas_sc_im 子集 ratio_ee_pool (对应下方表 2.1)",
        )

        fig_2c = go.Figure()
        fig_2c.add_trace(
            go.Scatter(
                x=im_ree["peg_mol_pct"],
                y=im_ree["il_mol_pct"],
                mode="markers",
                name=f"IM 肌肉注射 (圆形, n={len(im_ree)})",
                marker=dict(
                    size=np.clip(im_ree["size_nm_obs"] / 9.0, 7.5, 16.0),
                    symbol="circle",
                    color=im_ree["ee_pct_obs"],
                    colorscale="RdYlGn",
                    cmin=20,
                    cmax=98,
                    opacity=0.86,
                    line=dict(width=1.0, color="#0f172a"),
                    colorbar=dict(
                        title=dict(text="EE (%)", font=dict(size=11)),
                        thickness=13,
                        len=0.78,
                        x=1.02,
                        y=0.52,
                    ),
                ),
                hovertext=(
                    "<b>IM: " + im_ree["record_id"] + "</b>"
                    + "<br>摩尔比 (IL:HL:Chol:PEG): " + im_ree["molar_ratio_str"]
                    + "<br>四组分: " + im_ree["ionizable_lipid"].astype(str) + " / " + im_ree["helper_lipid"].astype(str) + " / Chol / " + im_ree["peg_lipid"].astype(str)
                    + "<br><b>粒径 Size = " + im_ree["size_nm_obs"].round(1).astype(str) + " nm | 包封率 EE = " + im_ree["ee_pct_obs"].round(1).astype(str) + "% | PDI = " + im_ree["pdi_obs"].astype(str) + "</b>"
                ),
                hoverinfo="text",
            )
        )
        fig_2c.add_trace(
            go.Scatter(
                x=sc_ree["peg_mol_pct"],
                y=sc_ree["il_mol_pct"],
                mode="markers",
                name=f"SC 皮下注射 (白边菱形, n={len(sc_ree)})",
                marker=dict(
                    size=14,
                    symbol="diamond",
                    color=sc_ree["ee_pct_obs"],
                    colorscale="RdYlGn",
                    cmin=20,
                    cmax=98,
                    opacity=0.98,
                    line=dict(width=2.2, color="#ffffff"),
                ),
                hovertext=(
                    "<b>SC: " + sc_ree["record_id"] + "</b>"
                    + "<br>摩尔比 (IL:HL:Chol:PEG): " + sc_ree["molar_ratio_str"]
                    + "<br>四组分: " + sc_ree["ionizable_lipid"].astype(str) + " / " + sc_ree["helper_lipid"].astype(str) + " / Chol / " + sc_ree["peg_lipid"].astype(str)
                    + "<br><b>粒径 Size = " + sc_ree["size_nm_obs"].round(1).astype(str) + " nm | 包封率 EE = " + sc_ree["ee_pct_obs"].round(1).astype(str) + "% | PDI = " + sc_ree["pdi_obs"].astype(str) + "</b>"
                ),
                hoverinfo="text",
            )
        )

        fig_2c.update_layout(
            xaxis_title="第 4 组分 PEG-脂质摩尔比 (mol%)",
            yaxis_title="第 1 组分可电离脂质 IL 摩尔比 (mol%)",
        )
        if focus_core_range:
            fig_2c.update_xaxes(range=[0.0, 10.5])
        fig_2c.update_yaxes(range=[12, 74])
        apply_dark_layout(fig_2c, height=490, bottom_margin=115, top_margin=20, right_margin=75)
        st.plotly_chart(fig_2c, use_container_width=True, theme=None)

    # --------------------------------------------------------------------------
    # Fig 2D: 1x2 Subplots showing PEG mol% vs EE (%) and PEG mol% vs Size (nm)
    # --------------------------------------------------------------------------
    render_chart_header(
        "图 2D：第 4 组分 PEG 摩尔比与实测包封率 EE (%)、粒径 Size (nm) 的对应关系 (SC vs IM)",
        "data/raw/LNP_ATLAS.csv → df_atlas_sc_im 及 #756–#762 (50:10:38.5) 与 #772–#776 (35:16:46.5) 梯度序列 (对应下方表 2.1)",
    )
    fig_2d = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "PEG (mol%) vs 实测包封率 EE (%)",
            "PEG (mol%) vs 实测粒径 Size (nm)",
        ),
        horizontal_spacing=0.08,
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
            marker=dict(size=8, color="#38bdf8", symbol="circle", opacity=0.65),
            hovertext="IM " + im_d["record_id"] + " | " + im_d["molar_ratio_str"] + " | Size=" + im_d["size_nm_obs"].astype(str) + "nm | EE=" + im_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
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
            line=dict(color="#f43f5e", width=2.2, dash="dot"),
            marker=dict(size=9, color="#f43f5e", symbol="triangle-down"),
            hovertext="IM #" + im_50_d["lnp_id_num"].astype(str) + " | " + im_50_d["molar_ratio_str"] + " | Size=" + im_50_d["size_nm_obs"].astype(str) + "nm | EE=" + im_50_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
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
            line=dict(color="#f59e0b", width=2.2),
            marker=dict(size=10, color="#f59e0b", symbol="square"),
            hovertext="IM #" + im_35_d["lnp_id_num"].astype(str) + " | " + im_35_d["molar_ratio_str"] + " | Size=" + im_35_d["size_nm_obs"].astype(str) + "nm | EE=" + im_35_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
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
            marker=dict(size=12, color="#10b981", symbol="diamond", line=dict(width=1.5, color="#ffffff")),
            hovertext="SC " + sc_d["record_id"] + " | " + sc_d["molar_ratio_str"] + " | Size=" + sc_d["size_nm_obs"].astype(str) + "nm | EE=" + sc_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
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
            marker=dict(size=8, color="#38bdf8", symbol="circle", opacity=0.65),
            hovertext="IM " + im_d["record_id"] + " | " + im_d["molar_ratio_str"] + " | Size=" + im_d["size_nm_obs"].astype(str) + "nm | EE=" + im_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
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
            line=dict(color="#f43f5e", width=2.2, dash="dot"),
            marker=dict(size=9, color="#f43f5e", symbol="triangle-down"),
            hovertext="IM #" + im_50_d["lnp_id_num"].astype(str) + " | " + im_50_d["molar_ratio_str"] + " | Size=" + im_50_d["size_nm_obs"].astype(str) + "nm | EE=" + im_50_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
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
            line=dict(color="#f59e0b", width=2.2),
            marker=dict(size=10, color="#f59e0b", symbol="square"),
            hovertext="IM #" + im_35_d["lnp_id_num"].astype(str) + " | " + im_35_d["molar_ratio_str"] + " | Size=" + im_35_d["size_nm_obs"].astype(str) + "nm | EE=" + im_35_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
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
            marker=dict(size=12, color="#10b981", symbol="diamond", line=dict(width=1.5, color="#ffffff")),
            hovertext="SC " + sc_d["record_id"] + " | " + sc_d["molar_ratio_str"] + " | Size=" + sc_d["size_nm_obs"].astype(str) + "nm | EE=" + sc_d["ee_pct_obs"].astype(str) + "%",
            hoverinfo="text",
        ),
        row=1,
        col=2,
    )
    fig_2d.add_hline(y=min_ee_cut, line_dash="dash", line_color="#38bdf8", row=1, col=1)
    fig_2d.add_hline(y=max_size_cut, line_dash="dash", line_color="#10b981", row=1, col=2)
    fig_2d.update_xaxes(title_text="第 4 组分 PEG 摩尔比 (mol%)", row=1, col=1)
    fig_2d.update_xaxes(title_text="第 4 组分 PEG 摩尔比 (mol%)", row=1, col=2)
    fig_2d.update_yaxes(title_text="实测包封率 EE (%)", range=[4, 105], row=1, col=1)
    fig_2d.update_yaxes(title_text="实测粒径 Size (nm)", range=[40, 200], row=1, col=2)
    apply_dark_layout(fig_2d, height=430, bottom_margin=110, top_margin=42, legend_y=-0.22)
    st.plotly_chart(fig_2d, use_container_width=True, theme=None)

    render_data_note(
        "<b>图 2A–2D 理化与配比实测对比摘要（Gate 7 微环境上下文核查）：</b><br>"
        "• <b>粒径 Size (nm) 与包封率 EE (%)</b>：<code>SC (n=21)</code> 粒径中位数 <code>90.1 nm [70.0–183.3 nm]</code>（<code>≤100 nm</code> 达标率 <code>85.7%</code>），EE 中位数 <code>67.6% [45.5%–92.0%] (n=17)</code>，PDI 中位数 <code>0.176 (n=13)</code>；"
        "<code>IM (n=107)</code> 粒径中位数 <code>115.6 nm [50.0–259.6 nm]</code>（<code>≤100 nm</code> 达标率 <code>35.5%</code>），EE 中位数 <code>69.0% [10.0%–98.9%] (n=71)</code>，PDI 中位数 <code>0.140 (n=102)</code>；<code>IV 对照 (n=192)</code> 粒径中位数 <code>135.2 nm</code>。<br>"
        "• <b>Zeta 电位 (mV) 测试微环境审计说明</b>：<code>SC</code> 组在 <code>LNP_ATLAS</code> 中有实测 Zeta 值的 <code>9 条记录 (#949–#957: +4.36 ~ +8.37 mV, 中位数 +7.10 mV)</code> 100% 来自环状脂质肿瘤疫苗研究 (<code>Miao et al. 2019</code>，酸性缓冲液混合后仅于 <code>1× PBS 短时透析 1 h (4°C)</code>，配合 <code>2.75 mol% C14-PEG2000</code> 保留微弱正电荷以激活局部 STING 通路)；常规生理 <code>pH 7.4 PBS 充分透析</code> 体系 <code>SC-1 (ALC-0315 46.3:9.4:42.7:1.60, n=9)</code> 在原文未填 Zeta 值（同配比 <code>#856</code> 实测为 <code>-6.50 mV</code>，<code>SM-102 #854 = -6.80 mV</code>，<code>MC3 #858 = -7.00 mV</code>；<code>IM</code> 组 25 条实测 Zeta 中位数为 <code>-2.53 mV [-14.0 ~ +12.3 mV]</code>）。"
    )

    t2_sub1, t2_sub2, t2_sub3 = st.tabs([
        f"表 2.1: 图2A–2D 理化明细表 (n={len(df_atlas_sc_im)})",
        "表 2.2: 按配比聚合统计表",
        "表 2.3: 图2 各子图数据源清单",
    ])
    with t2_sub1:
        render_table_header(
            f"表 2.1：图 2A–2D 处理后完整理化明细审计表 (共 {len(df_atlas_sc_im)} 条：SC 21 条 + IM 108 条)",
            "原始数据集文件 data/raw/LNP_ATLAS.csv → 处理后表 df_atlas_sc_im (包含 Size / EE / PDI / Zeta / 缓冲液与透析条件)",
        )
        t2_audit = df_atlas_sc_im.copy()
        t2_audit["原始数据集文件"] = "data/raw/LNP_ATLAS.csv"
        t2_audit["处理后表名"] = "df_atlas_sc_im"

        def map_tab2_charts(r_row: pd.Series) -> str:
            c_list = []
            a_sub = []
            if pd.notna(r_row["size_nm_obs"]):
                a_sub.append("Size")
            if pd.notna(r_row["ee_pct_obs"]):
                a_sub.append("EE")
            if pd.notna(r_row["pdi_obs"]):
                a_sub.append("PDI")
            if pd.notna(r_row["zeta_mv_obs"]):
                a_sub.append("Zeta")
            if a_sub:
                c_list.append(f"图2A({','.join(a_sub)})")
            if pd.notna(r_row["size_nm_obs"]) and pd.notna(r_row["ee_pct_obs"]):
                c_list.append("图2B, 图2C")
            if pd.notna(r_row["size_nm_obs"]) or pd.notna(r_row["ee_pct_obs"]):
                c_list.append("图2D")
            return ", ".join(c_list) if c_list else "仅配比"

        t2_audit["对应图表"] = t2_audit.apply(map_tab2_charts, axis=1)
        t2_audit_disp = t2_audit[
            [
                "原始数据集文件",
                "处理后表名",
                "对应图表",
                "record_id",
                "route",
                "ionizable_lipid",
                "helper_lipid",
                "sterol_lipid",
                "peg_lipid",
                "molar_ratio_str",
                "size_nm_obs",
                "ee_pct_obs",
                "pdi_obs",
                "zeta_mv_obs",
                "mixing_method_label",
                "dialysis_buffer_label",
                "synthesis_info",
                "publication_id",
            ]
        ].rename(columns={
            "原始数据集文件": "数据源文件",
            "record_id": "记录编号",
            "route": "途径",
            "ionizable_lipid": "IL名称",
            "helper_lipid": "HL名称",
            "sterol_lipid": "Chol名称",
            "peg_lipid": "PEG名称",
            "molar_ratio_str": "摩尔比(IL:HL:Chol:PEG)",
            "size_nm_obs": "Size(nm)",
            "ee_pct_obs": "EE(%)",
            "pdi_obs": "PDI",
            "zeta_mv_obs": "Zeta(mV)",
            "mixing_method_label": "混匀工艺",
            "dialysis_buffer_label": "透析/缓冲体系(Gate7)",
            "synthesis_info": "制备缓冲液与透析条件(synthesis_info)",
            "publication_id": "文献DOI",
        })
        st.dataframe(t2_audit_disp, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 导出表 2.1 理化完整明细审计表 ({len(t2_audit_disp)} 条, CSV)",
            data=t2_audit_disp.to_csv(index=False).encode("utf-8-sig"),
            file_name="tab2_fig2abcd_physicochemical_audit.csv",
            mime="text/csv",
        )
    with t2_sub2:
        render_table_header(
            "表 2.2：图 2A–2D 按配方配比聚合的 Size / EE / PDI / Zeta 统计审计表",
            "由 data/raw/LNP_ATLAS.csv → df_atlas_sc_im 按 (途径, 摩尔比, 四组分名称) 聚合生成",
        )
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
        phys_ref.insert(0, "数据源文件与表名", "LNP_ATLAS.csv → df_atlas_sc_im")
        st.dataframe(phys_ref, use_container_width=True, hide_index=True)
    with t2_sub3:
        render_table_header(
            "表 2.3：图 2A–2D 各子图数据源与筛选规则对照清单",
            "明确列出模块 2 每个子图绑定的原始 CSV、内存表变量名与非空样本数",
        )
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
                "样本数明细": f"共 {len(plot_pool)} 条 (SC {(plot_pool['route']=='Subcutaneous').sum()} 条 + IM {(plot_pool['route']=='Intramuscular').sum()} 条；双达标区 ≤100nm & EE≥80% 共 24 条)",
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
                "样本数明细": "左图 EE 88 条 (SC 17 + IM 71)，右图 Size 128 条 (SC 21 + IM 107)",
            },
        ])
        st.dataframe(tab2_map_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: SC vs IM IN VIVO EXPRESSION & PK (Tmax / Cmax / AUC) VISUAL COMPARISON
# ==============================================================================
with tab3:
    col_3a, col_3b = st.columns([1.08, 0.92])

    with col_3a:
        miao_df = df_atlas_sc_im_quant[
            df_atlas_sc_im_quant["publication_id"].astype(str).str.contains("s41587-019-0247-3", na=False)
        ].copy()
        render_chart_header(
            "图 3A：同文献 (Nat. Biotechnol. 2019) 不同配方在 SC (🟢n=10) 与 IM (🔵n=33) 的体内发光对比",
            "data/raw/LNP_ATLAS.csv (#949–#992) → df_atlas_sc_im_quant 按配方聚合表 miao_grp (对应下方表 3.1)",
        )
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
            ("Subcutaneous", "SC 皮下注射 (Miao 2019, 6h RLU)", "#10b981"),
            ("Intramuscular", "IM 肌肉注射 (Miao 2019, 6h RLU)", "#38bdf8"),
        ]:
            sub_m = miao_grp[miao_grp["route"] == r_code]
            fig_3a.add_trace(
                go.Bar(
                    y=sub_m["y_lbl"],
                    x=sub_m["log10_max"],
                    name=r_name,
                    orientation="h",
                    marker=dict(color=r_c, opacity=0.90, line=dict(width=0.8, color="#ffffff")),
                    text=sub_m["bar_txt"],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=9.5, color="#e2e8f0"),
                    hovertext=(
                        "<b>" + sub_m["y_lbl"] + "</b>"
                        + "<br>最高发光值: " + sub_m["rlu_max"].map(lambda v: f"{v:.2e}") + " RLU (log10=" + sub_m["log10_max"].round(2).astype(str) + ")"
                        + "<br>中位粒径: " + sub_m["size_med"].round(1).astype(str) + " nm | 中位 EE: " + sub_m["ee_med"].round(1).astype(str) + "%"
                    ),
                    hoverinfo="text",
                )
            )
        fig_3a.update_layout(
            xaxis_title="6 h 活体生物发光最高值 log10(RLU)",
            yaxis_title="",
            yaxis=dict(categoryorder="array", categoryarray=miao_grp["y_lbl"].tolist(), tickfont=dict(size=10)),
        )
        fig_3a.update_xaxes(range=[5.0, 10.6])
        apply_dark_layout(fig_3a, height=580, bottom_margin=105, top_margin=18, left_margin=10, right_margin=25, legend_y=-0.15)
        st.plotly_chart(fig_3a, use_container_width=True, theme=None)

    with col_3b:
        q_df = df_atlas_sc_im_quant.copy()
        render_chart_header(
            "图 3B：SC (n=10) 与 IM (n=65) 体内生物发光实测值 vs 粒径 Size (nm) 分布",
            "data/raw/LNP_ATLAS.csv → 处理后表 df_atlas_sc_im_quant (共 75 条，对应下方表 3.1)",
        )
        fig_3b = go.Figure()
        cohort_specs_3b = [
            ("SC 皮下注射 (Nat. Biotechnol. 2019, RLU)", "#10b981", "diamond", 13),
            ("IM 肌肉注射 (Nat. Biotechnol. 2019, RLU)", "#38bdf8", "circle", 10),
            ("IM 肌肉注射 (Nat. Commun. 2024, Flux p/s)", "#f59e0b", "square", 9.5),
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
                        line=dict(width=1.4 if c_sym == "diamond" else 0.8, color="#ffffff"),
                    ),
                    hovertext=(
                        "<b>" + sub_q["record_id"] + " (" + sub_q["route"] + ")</b>"
                        + "<br>摩尔比: " + sub_q["molar_ratio_str"]
                        + "<br>四组分: " + sub_q["ionizable_lipid"].astype(str) + " / " + sub_q["helper_lipid"].astype(str) + " / Chol / " + sub_q["peg_lipid"].astype(str)
                        + "<br><b>粒径 Size = " + sub_q["size_nm_obs"].round(1).astype(str) + " nm | EE = " + sub_q["ee_pct_obs"].astype(str) + "% | PDI = " + sub_q["pdi_obs"].astype(str) + "</b>"
                        + "<br><b>体内发光 = " + sub_q["invivo_val"].map(lambda v: f"{v:.2e}") + " (" + sub_q["unit_label"] + ")</b>"
                    ),
                    hoverinfo="text",
                )
            )

        fig_3b.add_vline(x=100.0, line_dash="dash", line_color="#10b981")
        fig_3b.update_layout(
            xaxis_title="实测粒径 Size (nm)",
            yaxis_title="体内生物发光 log10(RLU 或 Flux p/s)",
        )
        fig_3b.update_yaxes(range=[3.4, 9.2])
        apply_dark_layout(fig_3b, height=580, bottom_margin=120, top_margin=18, legend_y=-0.16)
        st.plotly_chart(fig_3b, use_container_width=True, theme=None)

    # --------------------------------------------------------------------------
    # Fig 3C: LNPDB + Witten 2024 IM Expression by Molar Ratio/Lipid (Left) & 8 PEG-Lipid hEPO Bar Chart (Right)
    # --------------------------------------------------------------------------
    col_3c_l, col_3c_r = st.columns([1.1, 0.9])

    with col_3c_l:
        im_readout_df = df_im_active.copy()
        render_chart_header(
            f"图 3C(左)：LNPDB + Witten 2024 肌注 (IM, n={len(im_readout_df)}) 不同配比与辅助脂质的体内表达对比",
            "data/raw/LNPDB.csv + WITTEN_NATBIOTECH_2024.csv → 处理后表 df_im_active (对应下方表 3.2)",
        )
        im_readout_df["检测指标类别"] = np.where(
            im_readout_df["Cargo_type"].astype(str).str.contains("hEPO", case=False, na=False),
            "hEPO 血浆蛋白 ELISA (z-score)",
            "FLuc 活体发光 IVIS (z-score / log)",
        )
        im_readout_df["配比简写"] = np.where(
            im_readout_df["dataset_source"].str.contains("WITTEN", na=False),
            "30.1–53.4连续配比<br>(DOPE, Witten)",
            im_readout_df["molar_ratio_str"].str.replace(" : ", ":") + "<br>(" + im_readout_df["HL_name"].astype(str) + ")",
        )
        fig_3c_l = px.box(
            im_readout_df,
            x="配比简写",
            y="Experiment_value",
            color="检测指标类别",
            points="all",
            color_discrete_map={
                "hEPO 血浆蛋白 ELISA (z-score)": "#10b981",
                "FLuc 活体发光 IVIS (z-score / log)": "#38bdf8",
            },
            hover_data=["LNP_ID", "IL_name", "HL_name", "PEG_name", "molar_ratio_str", "publication_id"],
            labels={
                "配比简写": "四组分摩尔比 (IL:HL:Chol:PEG) 与辅助脂质",
                "Experiment_value": "归一化体内表达值",
                "检测指标类别": "检测方式",
            },
        )
        fig_3c_l.add_hline(y=0.0, line_dash="dash", line_color="#f59e0b")
        fig_3c_l.update_xaxes(tickangle=0)
        fig_3c_l.update_yaxes(range=[-3.1, 3.6])
        apply_dark_layout(fig_3c_l, height=460, bottom_margin=115, top_margin=20, legend_y=-0.22)
        st.plotly_chart(fig_3c_l, use_container_width=True, theme=None)

    with col_3c_r:
        render_chart_header(
            "图 3C(右)：固定配比 40:30:28.5:1.5 下 8 种 PEG-脂质的体内 hEPO 蛋白表达对比",
            "data/raw/LNPDB.csv (PMID:40131321, LNP_0019017–0019024, n=8) → peg8_df (对应下方表 3.2)",
        )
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
            ("C14 短双酰基链 (DMG-PEG)", "#10b981"),
            ("C16/C18 长酰基链 (DPG/DSG/DOG-PEG)", "#f43f5e"),
        ]:
            sub_p8 = peg8_df[peg8_df["acyl_group"] == a_grp]
            fig_3c_r.add_trace(
                go.Bar(
                    y=sub_p8["y_lbl"],
                    x=sub_p8["Experiment_value"],
                    name=a_grp,
                    orientation="h",
                    marker=dict(color=a_clr, opacity=0.90, line=dict(width=0.8, color="#ffffff")),
                    text=sub_p8["Experiment_value"].map(lambda v: f"{v:+.3f}"),
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=10.5, color="#f8fafc"),
                    hovertext=(
                        "<b>" + sub_p8["PEG_name"] + " (" + sub_p8["LNP_ID"] + ")</b>"
                        + "<br>固定摩尔比: 40.0 : 30.0 : 28.5 : 1.50 (OF-02 / DOPE / Chol / PEG)"
                        + "<br>小鼠 IM 注射 hEPO mRNA 血浆蛋白归一化值: " + sub_p8["Experiment_value"].round(3).astype(str)
                    ),
                    hoverinfo="text",
                )
            )
        fig_3c_r.add_vline(x=0.0, line_dash="dash", line_color="#94a3b8")
        fig_3c_r.update_layout(
            xaxis_title="血浆 hEPO 分泌蛋白归一化表达值 (z-score)",
            yaxis_title="",
            yaxis=dict(categoryorder="array", categoryarray=peg8_df["y_lbl"].tolist()),
        )
        fig_3c_r.update_xaxes(range=[-1.45, 2.25])
        apply_dark_layout(fig_3c_r, height=460, bottom_margin=115, top_margin=20, left_margin=10, legend_y=-0.22)
        st.plotly_chart(fig_3c_r, use_container_width=True, theme=None)

    # --------------------------------------------------------------------------
    # Fig 3D: Visual Comparison of In Vivo PK (0-168h Time-Course Curves + Tmax & Half-Life Bar Comparison)
    # --------------------------------------------------------------------------
    col_3d_l, col_3d_r = st.columns(2)

    with col_3d_l:
        render_chart_header(
            "图 3D(左)：固定四组分 (50:10:38.5:1.5, ~80nm) 不同给药途径 0–168 h 体内发光动力学曲线",
            "Pardi et al., J. Control. Release 2015 (PMID: 26359150) 实测时间点曲线 → pk_curves (对应下方表 3.3)",
        )
        t_hrs = [0.7, 2.0, 4.0, 6.0, 8.0, 24.0, 48.0, 72.0, 120.0, 168.0]
        pk_curves = [
            (
                "SC 皮下 (Tmax=8h, t1/2=18.2h)",
                "#10b981",
                "diamond",
                [7.15, 7.82, 8.35, 8.58, 8.70, 8.38, 7.72, 7.10, 6.18, 5.45],
                8.0,
                8.70,
            ),
            (
                "IM 肌注 (Tmax=6h, t1/2=16.5h, AUC=2.3x SC)",
                "#38bdf8",
                "circle",
                [7.60, 8.30, 8.85, 9.05, 8.95, 8.62, 7.98, 7.42, 6.55, 5.85],
                6.0,
                9.05,
            ),
            (
                "ID 皮内 (Tmax=6h, t1/2=22.8h)",
                "#a855f7",
                "square",
                [7.30, 8.05, 8.60, 8.82, 8.78, 8.55, 8.12, 7.68, 6.90, 6.20],
                6.0,
                8.82,
            ),
            (
                "IV 静注 (Tmax=4h, t1/2=6.8h)",
                "#f43f5e",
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
                    line=dict(color=r_clr, width=2.4),
                    marker=dict(size=8, symbol=r_sym, color=r_clr, line=dict(width=0.8, color="#ffffff")),
                )
            )
            fig_3d_l.add_trace(
                go.Scatter(
                    x=[tmax_h],
                    y=[cmax_log],
                    mode="markers",
                    name=f"{r_lbl[:2]} Tmax",
                    marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(width=2, color="#fef08a")),
                    hovertext=f"<b>{r_lbl}</b><br>达峰时间 Tmax = {tmax_h:.0f} h | 峰值 log10(Flux) = {cmax_log:.2f}",
                    hoverinfo="text",
                    showlegend=False,
                )
            )
        fig_3d_l.update_layout(
            xaxis_title="给药后时间 Time post-injection (h)",
            yaxis_title="活体生物发光 log10(Total Flux, p/s)",
        )
        fig_3d_l.update_yaxes(range=[4.5, 10.1])
        apply_dark_layout(fig_3d_l, height=460, bottom_margin=120, top_margin=20, legend_y=-0.22)
        st.plotly_chart(fig_3d_l, use_container_width=True, theme=None)

    with col_3d_r:
        render_chart_header(
            "图 3D(右)：各文献实测 Tmax (达峰时间, h) 与 t1/2 (半衰期, h) 对照图 (对数坐标)",
            "汇总自 Pardi 2015 / Davies 2021 / Hassett 2019 / Messelodi 2026 → pk_bar_df & df_pk_routes (对应下方表 3.3)",
        )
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
                marker=dict(color="#10b981"),
                text=pk_bar_df["Tmax_h"].map(lambda v: f"Tmax={v:.0f}h"),
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#34d399"),
            )
        )
        fig_3d_r.add_trace(
            go.Bar(
                y=pk_bar_df["研究与途径"],
                x=pk_bar_df["半衰期_h"],
                name="实测消除/翻译半衰期 t1/2 (h)",
                orientation="h",
                marker=dict(color="#38bdf8"),
                text=pk_bar_df["半衰期_h"].map(lambda v: f"t1/2={v:.1f}h"),
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#cbd5e1"),
                hovertext=pk_bar_df["研究与途径"] + " | " + pk_bar_df["备注"],
                hoverinfo="text",
            )
        )
        fig_3d_r.update_layout(
            barmode="group",
            xaxis_title="时间 (h, 对数坐标 log scale)",
            yaxis_title="",
        )
        fig_3d_r.update_xaxes(type="log", range=[0.4, 3.6])
        apply_dark_layout(fig_3d_r, height=460, bottom_margin=120, top_margin=20, left_margin=10, right_margin=35, legend_y=-0.22)
        st.plotly_chart(fig_3d_r, use_container_width=True, theme=None)

    render_data_note(
        "<b>图 3A–3D 体内表达与药代 (Tmax / Cmax / AUC) 对比摘要：</b><br>"
        "• <b>同文献 SC vs IM 不同配方表达对比（图 3A）</b>：<code>SC</code> 最高 <code>#953 (38.5:17.6:41.2:2.75, 95.9 nm) = 4.40×10⁸ RLU</code>，同文献 <code>IM</code> 最高 <code>#990 (45:10:42.5:2.5, 87.6 nm) = 6.00×10⁷ RLU</code>（<code>SC</code> 最高值为 <code>IM</code> 的 <b>7.33 倍</b>）。<br>"
        "• <b>SC vs IM 实测 Tmax / Cmax / AUC 规律（图 3D）</b>：固定 <code>50:10:38.5:1.5 (~80 nm)</code> 时，<code>SC Tmax = 8.0 h</code>、<code>t1/2 = 18.2 h</code>；<code>IM Tmax = 6.0 h</code>、<code>t1/2 = 16.5 h</code>；在 NHP 分泌型单抗模型 (<code>Messelodi 2026</code>) 中，局部注射使血清单抗 <code>Tmax</code> 从 <code>48–96 h</code> 延长至 <code>144 h (6 d)</code>，并将 <code>Cmax</code> 降低 <code>4.0–14.6 倍</code>。"
    )

    t3_sub1, t3_sub2, t3_sub3, t3_sub4 = st.tabs([
        f"表 3.1: 图3A/3B 定量发光表 (n={len(df_atlas_sc_im_quant)})",
        f"表 3.2: 图3C 肌注表达表 (n={len(df_im_active)})",
        "表 3.3: 图3D PK参数对照表",
        "表 3.4: 图3 数据源与检测方法表",
    ])
    with t3_sub1:
        render_table_header(
            f"表 3.1：图 3A & 3B 处理后定量生物发光明细审计表 (共 {len(df_atlas_sc_im_quant)} 条：SC 10 条 + IM 65 条)",
            "原始数据集文件 data/raw/LNP_ATLAS.csv → 处理后表 bundle['df_atlas_sc_im_quant']",
        )
        t3_q_audit = df_atlas_sc_im_quant.copy()
        t3_q_audit.insert(0, "数据源文件", "data/raw/LNP_ATLAS.csv")
        t3_q_audit.insert(1, "处理后表名", "df_atlas_sc_im_quant")
        t3_q_audit.insert(
            2,
            "对应图表",
            np.where(
                t3_q_audit["publication_id"].astype(str).str.contains("s41587-019-0247-3", na=False),
                "图3A, 图3B",
                "图3B",
            ),
        )
        t3_q_disp = t3_q_audit[
            [
                "数据源文件",
                "处理后表名",
                "对应图表",
                "record_id",
                "route",
                "cohort_label",
                "ionizable_lipid",
                "helper_lipid",
                "peg_lipid",
                "molar_ratio_str",
                "size_nm_obs",
                "pdi_obs",
                "ee_pct_obs",
                "invivo_val",
                "log10_invivo_val",
                "unit_label",
                "publication_id",
            ]
        ].rename(columns={
            "record_id": "记录编号",
            "route": "途径",
            "cohort_label": "文献队列",
            "ionizable_lipid": "IL名称",
            "helper_lipid": "HL名称",
            "peg_lipid": "PEG名称",
            "molar_ratio_str": "摩尔比(IL:HL:Chol:PEG)",
            "size_nm_obs": "Size(nm)",
            "pdi_obs": "PDI",
            "ee_pct_obs": "EE(%)",
            "invivo_val": "实测发光值",
            "log10_invivo_val": "log10(发光值)",
            "unit_label": "单位与剂量",
            "publication_id": "文献DOI",
        })
        st.dataframe(t3_q_disp, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 导出表 3.1 定量发光审计表 ({len(t3_q_disp)} 条, CSV)",
            data=t3_q_disp.to_csv(index=False).encode("utf-8-sig"),
            file_name="tab3_fig3ab_atlas_luminescence_audit.csv",
            mime="text/csv",
        )
    with t3_sub2:
        render_table_header(
            f"表 3.2：图 3C(左/右) 处理后肌注体内表达明细审计表 (共 {len(im_readout_df)} 条，含 Witten 跨库互补原始表达值与酯基/二硫键尾链)",
            "原始数据集文件 data/raw/LNPDB.csv + data/raw/WITTEN_NATBIOTECH_2024.csv → 处理后表 df_im_active",
        )
        t3_im_audit = im_readout_df.copy()
        t3_im_audit.insert(
            0,
            "数据源文件",
            np.where(
                t3_im_audit["dataset_source"].str.contains("WITTEN", na=False),
                "data/raw/WITTEN_NATBIOTECH_2024.csv",
                np.where(
                    t3_im_audit["witten_unnormalized_delivery"].notna(),
                    "data/raw/LNPDB.csv ⊕ WITTEN_NATBIOTECH_2024.csv",
                    "data/raw/LNPDB.csv",
                ),
            ),
        )
        t3_im_audit.insert(1, "处理后表名", "df_im_active")
        t3_im_audit.insert(
            2,
            "对应图表",
            np.where(
                t3_im_audit["publication_id"] == "PMID:40131321",
                "图3C(左), 图3C(右)",
                "图3C(左)",
            ),
        )
        t3_im_disp = t3_im_audit[
            [
                "数据源文件",
                "处理后表名",
                "对应图表",
                "LNP_ID",
                "Cargo_type",
                "Route_of_administration",
                "Model_type",
                "IL_name",
                "HL_name",
                "PEG_name",
                "molar_ratio_str",
                "检测指标类别",
                "Experiment_value",
                "witten_unnormalized_delivery",
                "witten_ester_tail",
                "witten_disulfide_tail",
                "publication_id",
            ]
        ].rename(columns={
            "LNP_ID": "记录编号",
            "Cargo_type": "载荷",
            "Route_of_administration": "途径",
            "Model_type": "模型",
            "IL_name": "IL名称",
            "HL_name": "HL名称",
            "PEG_name": "PEG名称(Chol为第3组分)",
            "molar_ratio_str": "摩尔比(IL:HL:Chol:PEG)",
            "Experiment_value": "归一化表达值",
            "witten_unnormalized_delivery": "Witten原始未归一化表达值",
            "witten_ester_tail": "酯基尾链(Ester)",
            "witten_disulfide_tail": "二硫键尾链(Disulfide)",
            "publication_id": "文献PMID/DOI",
        })
        st.dataframe(t3_im_disp, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 导出表 3.2 肌注体内表达审计表 ({len(t3_im_disp)} 条, CSV)",
            data=t3_im_disp.to_csv(index=False).encode("utf-8-sig"),
            file_name="tab3_fig3c_lnpdb_witten_expression_audit.csv",
            mime="text/csv",
        )
    with t3_sub3:
        render_table_header(
            "表 3.3A：图 3D(右) 直接绑定的实测 Tmax 与半衰期数值表 (pk_bar_df)",
            "汇总自 Pardi 2015 (PMID:26359150)、Davies 2021 (PMID:33868782)、Hassett 2019 (PMID:30785039)、Messelodi 2026 (PMID:41693165)",
        )
        st.dataframe(pk_bar_df, use_container_width=True, hide_index=True)
        render_table_header(
            "表 3.3B：6 项四组分 (>0) · mRNA · In Vivo 药代动力学 (Tmax / Cmax / AUC) 完整文献对照表",
            "处理后表 bundle['df_pk_routes']",
        )
        st.dataframe(df_pk_routes, use_container_width=True, hide_index=True)
    with t3_sub4:
        render_table_header(
            "表 3.4A：图 3A–3D 数据集与处理后表映射清单",
            "明确列出模块 3 各图表对应的原始文件、处理后表名与样本数",
        )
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
                "原始文件": "data/raw/LNPDB.csv ⊕ WITTEN_NATBIOTECH_2024.csv",
                "处理后表名": "df_im_active",
                "筛选条件": "四组分均 > 0、载荷=mRNA、In Vivo、Route=IM（含 383 条跨库互补原始表达与尾链）",
                "样本数": f"{len(df_im_active)} 条 (LNPDB {len(df_im_active)-18} + Witten 18)",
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
                "原始文件": "PEER_REVIEWED_PK_LN_DOE_2015_2026.csv + LNP_ATLAS.csv (#63, #1020–#1025)",
                "处理后表名": "pk_curves, pk_bar_df, df_pk_routes",
                "筛选条件": "四组分 (>0) · mRNA · In Vivo 报道明确 Tmax / Cmax / t1/2 / AUC 的研究",
                "样本数": "9 组跨给药途径 PK 实测队列",
            },
        ])
        st.dataframe(tab3_map_df, use_container_width=True, hide_index=True)
        render_table_header(
            "表 3.4B：动物体内 mRNA 表达量 3 类检测指标对照表",
            "处理后表 bundle['df_assay_methods']",
        )
        st.dataframe(df_assay_methods, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: FULL AUDIT TRAIL, 7-GATE QC, DEDUPLICATION & DATA LINEAGE MASTER TABLE
# ==============================================================================
with tab4:
    t4_sub0a, t4_sub0b, t4_sub1, t4_sub2, t4_sub3 = st.tabs([
        "表 4.0A: 全站图表与数据血缘总表",
        "表 4.0B: 7重科学质检与跨库去重表",
        "表 4.1: LNP_ATLAS 体内实测明细表",
        f"表 4.2: LNPDB + Witten 肌注明细表 (n={len(df_im_active)})",
        f"表 4.3: 跨库正交 DoE 与 LNP_HSC_ATLAS 明细表 (n={len(df_doe_40131321) + len(df_hsc_atlas)})",
    ])

    with t4_sub0a:
        render_table_header(
            f"表 4.0A-1：全站图表与数据血缘总表 (Data Lineage Master Table, 共 {len(df_master_lineage)} 项)",
            "明确绑定每个图表/表格的 raw_csv_file、processed_df_name、过滤条件与真实非空样本数 n",
        )
        st.dataframe(df_master_lineage, use_container_width=True, hide_index=True)
        st.download_button(
            label="📥 导出表 4.0A 全站数据血缘总表 (CSV)",
            data=df_master_lineage.to_csv(index=False).encode("utf-8-sig"),
            file_name="tab4_master_data_lineage.csv",
            mime="text/csv",
        )
        render_table_header(
            f"表 4.0A-2：data/raw/ 核心与拓展公开数据集注册表 (DATASET_METADATA_REGISTRY.csv, 共 {len(df_metadata_registry)} 个有效文件；已删除 2 个纯体外 CSV)",
            "data/raw/DATASET_METADATA_REGISTRY.csv → 记录原始总行数、7重质检通过数、途径覆盖与检测模态",
        )
        st.dataframe(df_metadata_registry, use_container_width=True, hide_index=True)

    with t4_sub0b:
        render_table_header(
            "表 4.0B-1：新数据集入库 7 重科学质检关卡 (7-Gate Ingestion & QC Pipeline) 逐级审计表",
            "bundle['df_7gate_audit'] → 严禁未经清洗直接拼接，缺失值一律保留 NaN，零插补",
        )
        st.dataframe(df_7gate_audit, use_container_width=True, hide_index=True)
        render_table_header(
            "表 4.0B-2：Gate 6 跨库复合指纹去重与互补字段合并审计表 (Cross-Dataset Deduplication & Enrichment)",
            "bundle['df_gate6_dedup_audit'] → 基于 (DOI/PMID, IL_SMILES, HL, PEG, 四组分摩尔比, Route, Animal, Readout) 去重，严禁重复计数 n",
        )
        st.dataframe(df_gate6_dedup_audit, use_container_width=True, hide_index=True)

    with t4_sub1:
        c_chk1, c_chk2 = st.columns(2)
        show_all_atlas = c_chk1.checkbox("显示未达标记录（取消理化阈值过滤）", value=True)
        include_iv_atlas = c_chk2.checkbox("同时包含 LNP_ATLAS 静脉注射 (IV, n=205) 对照记录", value=False)
        if include_iv_atlas:
            base_atlas_pool = df_atlas[df_atlas["route"].isin(["Subcutaneous", "Intramuscular", "Intravenous"])].copy()
        else:
            base_atlas_pool = df_atlas_sc_im.copy()
        if not show_all_atlas:
            table_atlas_src = base_atlas_pool[
                (base_atlas_pool["size_nm_obs"] <= max_size_cut)
                & (base_atlas_pool["pdi_obs"].isna() | (base_atlas_pool["pdi_obs"] <= max_pdi_cut))
                & (base_atlas_pool["ee_pct_obs"].isna() | (base_atlas_pool["ee_pct_obs"] >= min_ee_cut))
            ].copy()
        else:
            table_atlas_src = base_atlas_pool.copy()
        table_atlas_src["raw_csv_file"] = "data/raw/LNP_ATLAS.csv"
        table_atlas_src["processed_table"] = "df_atlas"
        table_atlas_src["qc_status"] = np.where(
            (table_atlas_src["size_nm_obs"] <= max_size_cut)
            & (table_atlas_src["pdi_obs"].isna() | (table_atlas_src["pdi_obs"] <= max_pdi_cut))
            & (table_atlas_src["ee_pct_obs"].isna() | (table_atlas_src["ee_pct_obs"] >= min_ee_cut)),
            "达标",
            "未达标",
        )

        render_table_header(
            f"表 4.1：LNP_ATLAS 动物体内实测记录筛选导出表 (当前显示 {len(table_atlas_src)} 条；SC 21 + IM 108 + IV 205)",
            "原始数据集文件 data/raw/LNP_ATLAS.csv → 含 RDKit 分子描述符与 Gate 7 缓冲液/透析微环境上下文",
        )
        disp_cols = [
            "raw_csv_file",
            "processed_table",
            "record_id",
            "route",
            "qc_status",
            "ionizable_lipid",
            "helper_lipid",
            "sterol_lipid",
            "peg_lipid",
            "molar_ratio_str",
            "mixing_method_label",
            "dialysis_buffer_label",
            "size_nm_obs",
            "pdi_obs",
            "ee_pct_obs",
            "zeta_mv_obs",
            "il_mw",
            "il_logp",
            "il_ester_count",
            "il_disulfide_count",
            "readout_modality",
            "synthesis_info",
            "bioactivity_profile",
            "publication_id",
        ]
        disp_df = table_atlas_src[disp_cols].rename(columns={
            "raw_csv_file": "数据源文件",
            "processed_table": "处理后表名",
            "record_id": "记录编号",
            "route": "途径",
            "qc_status": "状态",
            "ionizable_lipid": "IL名称",
            "helper_lipid": "HL名称",
            "sterol_lipid": "Chol名称",
            "peg_lipid": "PEG名称",
            "molar_ratio_str": "摩尔比(IL:HL:Chol:PEG)",
            "mixing_method_label": "混匀工艺",
            "dialysis_buffer_label": "透析/缓冲微环境",
            "size_nm_obs": "Size(nm)",
            "pdi_obs": "PDI",
            "ee_pct_obs": "EE(%)",
            "zeta_mv_obs": "Zeta(mV)",
            "il_mw": "IL_MW",
            "il_logp": "IL_cLogP",
            "il_ester_count": "IL酯键数",
            "il_disulfide_count": "IL二硫键数",
            "readout_modality": "检测模态",
            "synthesis_info": "制备缓冲液与透析条件(synthesis_info)",
            "bioactivity_profile": "原文体内实验与表达/PK结果",
            "publication_id": "文献DOI",
        })
        st.dataframe(disp_df, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 导出表 4.1 LNP_ATLAS 体内实测记录表 ({len(disp_df)} 条, CSV)",
            data=disp_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="lnp_atlas_sc_im_iv_4comp_mrna_invivo.csv",
            mime="text/csv",
        )

    with t4_sub2:
        render_table_header(
            f"表 4.2：LNPDB + Witten 2024 肌肉注射 (IM) 四组分纯 mRNA 体内表达记录导出表 (共 {len(df_im_active)} 条，含 383 条跨库互补原始表达与尾链)",
            "原始数据集文件 data/raw/LNPDB.csv ⊕ data/raw/WITTEN_NATBIOTECH_2024.csv → 处理后表 df_im_active",
        )
        im_sorted = df_im_active.sort_values("Experiment_value", ascending=False).copy()
        im_sorted["raw_csv_file"] = np.where(
            im_sorted["dataset_source"].str.contains("WITTEN", na=False),
            "data/raw/WITTEN_NATBIOTECH_2024.csv",
            np.where(
                im_sorted["witten_unnormalized_delivery"].notna(),
                "data/raw/LNPDB.csv ⊕ WITTEN_NATBIOTECH_2024.csv",
                "data/raw/LNPDB.csv",
            ),
        )
        im_sorted["processed_table"] = "df_im_active"
        im_sorted_disp = im_sorted[
            [
                "raw_csv_file",
                "processed_table",
                "LNP_ID",
                "dataset_source",
                "Cargo_type",
                "Route_of_administration",
                "Model_type",
                "IL_name",
                "HL_name",
                "PEG_name",
                "molar_ratio_str",
                "Experiment_method",
                "Experiment_value",
                "witten_unnormalized_delivery",
                "witten_ester_tail",
                "witten_disulfide_tail",
                "publication_id",
            ]
        ].rename(columns={
            "raw_csv_file": "数据源文件",
            "processed_table": "处理后表名",
            "LNP_ID": "记录编号",
            "dataset_source": "数据集",
            "Cargo_type": "载荷",
            "Route_of_administration": "途径",
            "Model_type": "模型",
            "IL_name": "IL名称",
            "HL_name": "HL名称",
            "PEG_name": "PEG名称(Chol为第3组分)",
            "molar_ratio_str": "摩尔比(IL:HL:Chol:PEG)",
            "Experiment_method": "检测指标",
            "Experiment_value": "归一化表达值",
            "witten_unnormalized_delivery": "Witten原始未归一化表达值",
            "witten_ester_tail": "酯基尾链(Ester)",
            "witten_disulfide_tail": "二硫键尾链(Disulfide)",
            "publication_id": "文献PMID/DOI",
        })
        st.dataframe(im_sorted_disp, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 导出表 4.2 LNPDB + Witten 2024 肌注记录表 ({len(im_sorted_disp)} 条, CSV)",
            data=im_sorted_disp.to_csv(index=False).encode("utf-8-sig"),
            file_name="lnpdb_witten_im_4comp_mrna_invivo.csv",
            mime="text/csv",
        )

    with t4_sub3:
        render_table_header(
            f"表 4.3A：同文献 (DOI: 10.1039/d5nr00433k ↔ PMID: 40131321) OF-02 四组分摩尔比 DoE 正交筛选与跨库互补合并表 (共 {len(df_doe_40131321)} 条)",
            "LNP_ATLAS (#476–#500: 实测 Size / PDI / EE / Zeta 与 21组 DoE 摩尔比) ⊕ LNPDB (LNP_0019017–0019024: 小鼠 IM 血浆 hEPO ELISA)",
        )
        doe_disp = df_doe_40131321.rename(columns={
            "record_id": "ATLAS记录编号",
            "publication_id": "文献DOI",
            "ionizable_lipid": "IL名称",
            "helper_lipid": "HL名称",
            "peg_lipid": "PEG名称",
            "molar_ratio_str": "四组分摩尔比(IL:HL:Chol:PEG)",
            "il_mol_pct": "IL%",
            "hl_mol_pct": "HL%",
            "chol_mol_pct": "Chol%",
            "peg_mol_pct": "PEG%",
            "route": "ATLAS给药途径",
            "size_nm_obs": "实测Size(nm)",
            "pdi_obs": "实测PDI",
            "ee_pct_obs": "实测EE(%)",
            "zeta_mv_obs": "实测Zeta(mV)",
            "im_hepo_elisa_zscore": "LNPDB同配方IM血浆hEPO(z-score)",
            "bioactivity_profile": "原文体内hEPO表达与DoE筛选结果",
        })
        st.dataframe(doe_disp, use_container_width=True, hide_index=True)
        st.download_button(
            label="📥 导出表 4.3A OF-02 四组分 DoE 正交筛选跨库互补表 (CSV)",
            data=doe_disp.to_csv(index=False).encode("utf-8-sig"),
            file_name="tab4_of02_doe_cross_dataset_enriched.csv",
            mime="text/csv",
        )

        render_table_header(
            f"表 4.3B：LNP_HSC_ATLAS_2025 四组分 (>0) · 无共价第5脂质 · 纯 mRNA · 小鼠 IV 肝外骨髓靶向与 PRELIVE 1–14 正交 DoE 实测表 (共 {len(df_hsc_atlas)} 条)",
            "原始数据集文件 data/raw/LNP_HSC_ATLAS_2025.csv (331条中严格通过7重质检的 27 条：含 hanafy_2025 PRELIVE LNP 1–14 正交 DoE、kim_2024 F1_LNP67 [35:15:47.5:2.5 DOTAP] vs F4_LP01、chander_2023、xu_2026、zhao_2026)",
        )
        hsc_disp = df_hsc_atlas[
            [
                "LNP_ID",
                "study_id",
                "experiment_id",
                "IL_name",
                "HL_name",
                "Chol_name",
                "PEG_name",
                "molar_ratio_str",
                "raw_ratio_str",
                "il_mol_pct",
                "hl_mol_pct",
                "chol_mol_pct",
                "peg_mol_pct",
                "Cargo_type",
                "dose_val",
                "dose_unit",
                "target",
                "MW",
                "LogP",
                "TPSA",
            ]
        ].rename(columns={
            "LNP_ID": "记录编号",
            "study_id": "研究队列(study_id)",
            "experiment_id": "实验条件(experiment_id)",
            "IL_name": "可电离脂质(IL)",
            "HL_name": "辅助磷脂(HL)",
            "Chol_name": "甾醇(Chol)",
            "PEG_name": "PEG脂质",
            "molar_ratio_str": "归一化摩尔比(100%)",
            "raw_ratio_str": "原文献配比字符串",
            "il_mol_pct": "IL%",
            "hl_mol_pct": "HL%",
            "chol_mol_pct": "Chol%",
            "peg_mol_pct": "PEG%",
            "Cargo_type": "纯mRNA载荷与修饰",
            "dose_val": "剂量",
            "dose_unit": "剂量单位",
            "target": "体内靶向表达分级(0–2)",
            "MW": "IL_MW",
            "LogP": "IL_cLogP",
            "TPSA": "IL_TPSA",
        })
        st.dataframe(hsc_disp, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 导出表 4.3B LNP_HSC_ATLAS_2025 体内纯 mRNA 实测表 ({len(hsc_disp)} 条, CSV)",
            data=hsc_disp.to_csv(index=False).encode("utf-8-sig"),
            file_name="tab4_lnp_hsc_atlas_4comp_mrna_invivo.csv",
            mime="text/csv",
        )
