"""LNP 公开实测数据集可视化、SHAP 规律挖掘与皮下注射（SC）潜在配方筛选系统.

100% 基于 `data/raw/LNP_ATLAS.csv` 与 `data/raw/LNPDB.csv` 原始实测记录，
界面仅展示实测数据图表、统计表格以及客观的图表读法与皮下配方选型使用方法。
"""
import os
from typing import Tuple, List
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.sc_tce_platform.empirical_analysis import save_empirical_bundle

st.set_page_config(
    page_title="LNP 实测数据分析与 SC 配方筛选",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Dark-Mode Scientific Theme & Non-Truncated Sidebar Cards
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #f8fafc;
    }
    .block-container {
        padding-top: 3.6rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1460px;
    }
    .header-bar {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        margin-top: 0.4rem;
        margin-bottom: 1.1rem;
        border: 1px solid #334155;
    }
    .header-title {
        font-size: 1.35rem;
        font-weight: 800;
        line-height: 1.4;
        margin-bottom: 0.35rem;
        color: #ffffff;
    }
    .header-sub {
        font-size: 0.90rem;
        color: #cbd5e1;
        line-height: 1.45;
    }
    .chart-title-bar {
        background: #162032;
        border: 1px solid #334155;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 0.55rem 0.95rem;
        margin-top: 0.35rem;
        margin-bottom: 0.25rem;
        font-size: 0.95rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.35;
    }
    .interp-card {
        background: #111827;
        border-left: 4px solid #38bdf8;
        border-top: 1px solid #1e293b;
        border-right: 1px solid #1e293b;
        border-bottom: 1px solid #1e293b;
        padding: 0.75rem 1.05rem;
        border-radius: 0 8px 8px 0;
        margin-top: 0.2rem;
        margin-bottom: 1.1rem;
        font-size: 0.87rem;
        line-height: 1.58;
        color: #e2e8f0;
    }
    .interp-card b, .interp-card strong {
        color: #7dd3fc;
    }
    .sidebar-stat-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 0.65rem 0.80rem;
        margin-bottom: 0.55rem;
        white-space: normal !important;
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
    }
    .sidebar-stat-label {
        font-size: 0.80rem;
        color: #cbd5e1;
        font-weight: 600;
        line-height: 1.35;
        margin-bottom: 0.2rem;
    }
    .sidebar-stat-val {
        font-size: 1.15rem;
        color: #f8fafc;
        font-weight: 800;
        line-height: 1.25;
        margin-bottom: 0.15rem;
    }
    .sidebar-stat-sub {
        font-size: 0.75rem;
        color: #34d399;
        line-height: 1.35;
    }
    [data-testid="stSidebar"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DARK_LEGEND_STYLE = dict(
    title=dict(text=""),
    orientation="h",
    yanchor="bottom",
    y=1.03,
    xanchor="left",
    x=0.0,
    bgcolor="rgba(15, 23, 42, 0.96)",
    bordercolor="#475569",
    borderwidth=1,
    font=dict(size=11.5, color="#f8fafc"),
)


def compute_ternary_polygon(
    a_range: Tuple[float, float],
    b_range: Tuple[float, float],
    c_range: Tuple[float, float],
) -> List[Tuple[float, float, float]]:
    """Compute exact 5- or 6-vertex closed polygon on ternary simplex a + b + c = 100.

    In ternary coordinates (a + b + c = 100), the intersection of three interval constraints
    (a_min <= a <= a_max, b_min <= b <= b_max, c_min <= c <= c_max) is a convex polygon with
    up to 6 vertices (edges strictly parallel to the 3 ternary grid directions).
    """
    amin, amax = a_range
    bmin, bmax = b_range
    cmin, cmax = c_range
    candidates = [
        (amin, bmin, 100.0 - amin - bmin),
        (amin, bmax, 100.0 - amin - bmax),
        (amax, bmin, 100.0 - amax - bmin),
        (amax, bmax, 100.0 - amax - bmax),
        (amin, 100.0 - amin - cmin, cmin),
        (amin, 100.0 - amin - cmax, cmax),
        (amax, 100.0 - amax - cmin, cmin),
        (amax, 100.0 - amax - cmax, cmax),
        (100.0 - bmin - cmin, bmin, cmin),
        (100.0 - bmin - cmax, bmin, cmax),
        (100.0 - bmax - cmin, bmax, cmin),
        (100.0 - bmax - cmax, bmax, cmax),
    ]
    eps = 1e-5
    valid: List[Tuple[float, float, float]] = []
    for a, b, c in candidates:
        if (amin - eps <= a <= amax + eps) and (bmin - eps <= b <= bmax + eps) and (cmin - eps <= c <= cmax + eps):
            if not any(np.allclose([a, b, c], v, atol=1e-2) for v in valid):
                valid.append((round(a, 2), round(b, 2), round(c, 2)))
    pts = np.array(valid)
    x = 0.5 * (2.0 * pts[:, 2] + pts[:, 0]) / 100.0
    y = (np.sqrt(3.0) / 2.0) * (pts[:, 0] / 100.0)
    cx, cy = x.mean(), y.mean()
    angles = np.arctan2(y - cy, x - cx)
    order = np.argsort(angles)
    ordered = [valid[i] for i in order]
    ordered.append(ordered[0])
    return ordered


def apply_dark_layout(fig: go.Figure, height: int = 440, show_legend: bool = True) -> go.Figure:
    """Apply consistent high-contrast dark theme to Plotly figures without legend/axis overlap."""
    top_margin = 78 if show_legend else 32
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#f8fafc"),
        margin=dict(l=65, r=80, t=top_margin, b=58),
        showlegend=show_legend,
        legend=DARK_LEGEND_STYLE,
        legend_title_text="",
        hoverlabel=dict(bgcolor="#1e293b", bordercolor="#64748b", font=dict(color="#f8fafc", size=12)),
    )
    fig.update_xaxes(
        gridcolor="#1e293b",
        zerolinecolor="#334155",
        linecolor="#475569",
        tickfont=dict(color="#e2e8f0", size=11),
        title_font=dict(color="#f8fafc", size=12),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#1e293b",
        zerolinecolor="#334155",
        linecolor="#475569",
        tickfont=dict(color="#e2e8f0", size=11),
        title_font=dict(color="#f8fafc", size=12),
        automargin=True,
    )
    return fig


def show_plotly_chart(fig: go.Figure) -> None:
    """Render chart title in a dedicated HTML bar above the figure and clear the internal SVG title string."""
    title_text = ""
    if fig.layout.title and fig.layout.title.text:
        title_text = str(fig.layout.title.text)
    if title_text and title_text.lower() != "undefined":
        st.markdown(f'<div class="chart-title-bar">{title_text}</div>', unsafe_allow_html=True)

    is_ternary = any(getattr(tr, "type", "") == "scatterternary" for tr in fig.data)
    if is_ternary:
        fig.update_layout(
            title=dict(text=""),
            height=550,
            margin=dict(l=90, r=90, t=42, b=22),
            ternary=dict(domain=dict(x=[0.14, 0.86], y=[0.27, 0.90])),
            legend=dict(
                title=dict(text=""),
                orientation="h",
                yanchor="bottom",
                y=0.0,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(15, 23, 42, 0.96)",
                bordercolor="#475569",
                borderwidth=1,
                font=dict(size=11, color="#f8fafc"),
            ),
        )
    else:
        cur_m = fig.layout.margin
        l_val = cur_m.l if (cur_m and cur_m.l is not None) else 65
        r_val = cur_m.r if (cur_m and cur_m.r is not None) else 80
        b_val = cur_m.b if (cur_m and cur_m.b is not None) else 58
        if fig.layout.showlegend is False:
            t_val = 28
        else:
            n_traces = len(fig.data)
            min_t = 104 if n_traces >= 4 else 76
            t_val = max(cur_m.t if (cur_m and cur_m.t is not None) else min_t, min_t)
        fig.update_layout(
            title=dict(text=""),
            legend_title_text="",
            legend=DARK_LEGEND_STYLE,
            margin=dict(l=l_val, r=r_val, t=t_val, b=b_val),
        )

    st.plotly_chart(fig, use_container_width=True)


def render_sidebar_stat(label: str, value: str, subtext: str = "") -> None:
    """Render auto-wrapping sidebar metric card without ellipsis truncation."""
    sub_html = f'<div class="sidebar-stat-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="sidebar-stat-card">
            <div class="sidebar-stat-label">{label}</div>
            <div class="sidebar-stat-val">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_interpretation(text_html: str) -> None:
    """Render objective chart/table usage and reading guide."""
    st.markdown(f'<div class="interp-card">{text_html}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载公开实测数据集 (LNP_ATLAS.csv + LNPDB.csv)...")
def load_empirical_bundle():
    bundle_path = "data/processed/empirical_bundle.pkl"
    if not os.path.exists(bundle_path):
        return save_empirical_bundle(output_path=bundle_path, raw_dir="data/raw")
    b = joblib.load(bundle_path)
    if "univariate_dict" not in b or "df_sc_candidates_atlas" not in b:
        return save_empirical_bundle(output_path=bundle_path, raw_dir="data/raw")
    return b


bundle = load_empirical_bundle()
df_atlas = bundle["df_atlas"]
df_lnpdb_focus = bundle["df_lnpdb_focus"]
df_lnpdb_dedup = bundle["df_lnpdb_dedup"]
df_empirical_space = bundle["df_empirical_space"]
df_quantiles = bundle["df_quantiles"]
top_ratios_vc = bundle["top_ratios_vc"]
df_route_stats = bundle["df_route_stats"]
df_mixing_stats = bundle["df_mixing_stats"]
df_sc_jconrel = bundle["df_sc_jconrel"]
df_repeat_bmr = bundle["df_repeat_bmr"]
df_mc3_mtna = bundle["df_mc3_mtna"]
df_sc_miao = bundle["df_sc_miao"]
df_lnpdb_peg8 = bundle["df_lnpdb_peg8"]
df_lnpdb_spikevax = bundle["df_lnpdb_spikevax"]
df_lnpdb_peg_sweeps = bundle["df_lnpdb_peg_sweeps"]
empirical_metrics_df = bundle["empirical_metrics_df"]
test_scatter_dict = bundle["test_scatter_dict"]
shap_dict = bundle["shap_dict"]
univariate_dict = bundle["univariate_dict"]
df_sc_candidates_atlas = bundle["df_sc_candidates_atlas"]

# ------------------------------------------------------------------------------
# Left Sidebar: Concise Dataset Summary & Global Reference Selector
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 实测数据集概览")
    render_sidebar_stat(
        "去重四组分实测配方总数",
        f"{len(df_empirical_space):,} 条",
        f"LNP_ATLAS: {len(df_atlas):,} 条 | LNPDB: {len(df_lnpdb_dedup):,} 条",
    )
    n_lnpdb_iv = int(empirical_metrics_df.loc[empirical_metrics_df["实测终点名称"].str.contains("LNPDB"), "真实非空总样本数 (n)"].iloc[0])
    render_sidebar_stat(
        "非空实测理化与动物体内样本数",
        f"粒径 {df_atlas['size_nm_obs'].notna().sum()} 条 | 包封率 (EE) {df_atlas['ee_pct_obs'].notna().sum()} 条",
        f"多分散指数 (PDI): {df_atlas['pdi_obs'].notna().sum()} 条 | LNPDB 动物体内实验: {n_lnpdb_iv:,} 条",
    )
    n_sc_cand = int((df_sc_candidates_atlas["route"] == "Subcutaneous").sum())
    n_im_cand = int((df_sc_candidates_atlas["route"] == "Intramuscular").sum())
    render_sidebar_stat(
        "局部注射 (SC/IM) 质控达标记录",
        f"{len(df_sc_candidates_atlas)} 条 (SC {n_sc_cand} 条 | IM {n_im_cand} 条)",
        "筛选条件: LNP_ATLAS 中 Size ≤ 100nm、PDI ≤ 0.20、EE ≥ 80%",
    )

    st.markdown("---")
    st.markdown("### 🎯 对照基准处方选择")
    ref_choice = st.selectbox(
        "在相图中高亮的公开实测基准：",
        options=[
            "SM-102 经典比例 (50 : 10 : 38.5 : 1.5, ATLAS #509 / #854)",
            "ALC-0315 经典比例 (46.3 : 9.4 : 42.7 : 1.6, ATLAS #856 / #863 SC)",
            "DLin-MC3-DMA 经典比例 (50 : 10 : 38.5 : 1.5, ATLAS #193 / #858)",
            "LNPDB 最高频实测比例 (35 : 16 : 46.5 : 2.5, n=5,827)",
        ],
        index=0,
    )
    if "SM-102" in ref_choice:
        ref_point = {"name": "SM-102 (50:10:38.5:1.5)", "il": 50.0, "hl": 10.0, "chol": 38.5, "peg": 1.5}
    elif "ALC-0315" in ref_choice:
        ref_point = {"name": "ALC-0315 (46.3:9.4:42.7:1.6)", "il": 46.3, "hl": 9.4, "chol": 42.7, "peg": 1.6}
    elif "MC3" in ref_choice:
        ref_point = {"name": "DLin-MC3-DMA (50:10:38.5:1.5)", "il": 50.0, "hl": 10.0, "chol": 38.5, "peg": 1.5}
    else:
        ref_point = {"name": "LNPDB 最高频处方 (35:16:46.5:2.5)", "il": 35.0, "hl": 16.0, "chol": 46.5, "peg": 2.5}

# ------------------------------------------------------------------------------
# Compact Header
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="header-bar">
        <div class="header-title">📊 LNP 公开实测数据集分析、SHAP 规律挖掘与皮下注射（SC）配方筛选</div>
        <div class="header-sub">
            数据源：<code>data/raw/LNP_ATLAS.csv</code>（978 条有效四组分文献湿实验记录）与 <code>data/raw/LNPDB.csv</code>（14,535 条去重高通量实验记录）。界面仅展示数据集实测值及其客观统计读法。
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📐 Tab 1: 配方摩尔比与理化实测分布",
    "🧪 Tab 2: 受控实验对比 (SC / PEG / 重复给药)",
    "🔍 Tab 3: SHAP 特征归因与单变量相关性挖掘",
    "🎯 Tab 4: 潜在适合皮下注射 (SC) 的实测配方筛选",
])

# ==============================================================================
# TAB 1: MOLAR RATIO & PHYSICOCHEMICAL EMPIRICAL DISTRIBUTIONS
# ==============================================================================
with tab1:
    col_t1_left, col_t1_right = st.columns([1.18, 1.02])

    with col_t1_left:
        # Merge nearby ternary coordinates into 5% grid bins so only ~90 merged density bubbles render (instantaneous)
        tern_df = df_empirical_space.copy()
        s3 = tern_df["il_mol_pct"] + tern_df["hl_mol_pct"] + tern_df["chol_mol_pct"]
        tern_df["a_norm"] = tern_df["il_mol_pct"] / s3 * 100.0
        tern_df["b_norm"] = tern_df["hl_mol_pct"] / s3 * 100.0
        tern_df["c_norm"] = tern_df["chol_mol_pct"] / s3 * 100.0
        tern_df["ratio_key"] = (
            tern_df["il_mol_pct"].round(1).astype(str)
            + " : " + tern_df["hl_mol_pct"].round(1).astype(str)
            + " : " + tern_df["chol_mol_pct"].round(1).astype(str)
            + " : " + tern_df["peg_mol_pct"].round(1).astype(str)
        )

        # Exact ternary-normalized quantiles (matching Plotly's a + b + c = 100 coordinate system)
        a_q = tern_df["a_norm"].quantile([0.05, 0.25, 0.75, 0.95]).to_dict()
        b_q = tern_df["b_norm"].quantile([0.05, 0.25, 0.75, 0.95]).to_dict()
        c_q = tern_df["c_norm"].quantile([0.05, 0.25, 0.75, 0.95]).to_dict()

        p5_95_pts = compute_ternary_polygon((a_q[0.05], a_q[0.95]), (b_q[0.05], b_q[0.95]), (c_q[0.05], c_q[0.95]))
        p25_75_pts = compute_ternary_polygon((a_q[0.25], a_q[0.75]), (b_q[0.25], b_q[0.75]), (c_q[0.25], c_q[0.75]))

        in_p25_75_cnt = int((
            tern_df["a_norm"].between(a_q[0.25] - 0.05, a_q[0.75] + 0.05)
            & tern_df["b_norm"].between(b_q[0.25] - 0.05, b_q[0.75] + 0.05)
            & tern_df["c_norm"].between(c_q[0.25] - 0.05, c_q[0.75] + 0.05)
        ).sum())
        in_p5_95_cnt = int((
            tern_df["a_norm"].between(a_q[0.05] - 0.05, a_q[0.95] + 0.05)
            & tern_df["b_norm"].between(b_q[0.05] - 0.05, b_q[0.95] + 0.05)
            & tern_df["c_norm"].between(c_q[0.05] - 0.05, c_q[0.95] + 0.05)
        ).sum())

        grid_step = 5.0
        tern_df["a_bin"] = (tern_df["a_norm"] / grid_step).round() * grid_step
        tern_df["b_bin"] = (tern_df["b_norm"] / grid_step).round() * grid_step

        agg_tern = (
            tern_df.groupby(["a_bin", "b_bin"], as_index=False)
            .agg(
                n_records=("record_id", "count"),
                a_norm=("a_norm", "mean"),
                b_norm=("b_norm", "mean"),
                c_norm=("c_norm", "mean"),
                il_mean=("il_mol_pct", "mean"),
                hl_mean=("hl_mol_pct", "mean"),
                chol_mean=("chol_mol_pct", "mean"),
                peg_mean=("peg_mol_pct", "mean"),
                top_ratio=("ratio_key", lambda s: s.value_counts().index[0]),
                n_atlas=("dataset_source", lambda s: int((s == "LNP_ATLAS (Literature)").sum())),
                n_lnpdb=("dataset_source", lambda s: int((s != "LNP_ATLAS (Literature)").sum())),
            )
        )
        # Scale marker size by log10(n_records): n=1 -> 6px, n=100 -> 18px, n=5827 -> 29px
        agg_tern["marker_size"] = 5.5 + 6.2 * np.log10(agg_tern["n_records"].clip(lower=1))
        agg_tern["cluster_label"] = np.where(
            agg_tern["n_records"] >= 300,
            "n=" + agg_tern["n_records"].astype(str),
            "",
        )

        fig_tern = go.Figure()
        fig_tern.add_trace(
            go.Scatterternary(
                a=[p[0] for p in p5_95_pts],
                b=[p[1] for p in p5_95_pts],
                c=[p[2] for p in p5_95_pts],
                mode="lines",
                line=dict(color="#94a3b8", width=1.6, dash="dot"),
                fill="toself",
                fillcolor="rgba(148, 163, 184, 0.06)",
                name=f"数据集 P5–P95 边界 (框内 {in_p5_95_cnt:,} 条, {in_p5_95_cnt/len(tern_df)*100:.1f}%)",
            )
        )
        fig_tern.add_trace(
            go.Scatterternary(
                a=[p[0] for p in p25_75_pts],
                b=[p[1] for p in p25_75_pts],
                c=[p[2] for p in p25_75_pts],
                mode="lines",
                line=dict(color="#10b981", width=2.4, dash="dash"),
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.18)",
                name=f"数据集 P25–P75 核心区 (框内 {in_p25_75_cnt:,} 条, {in_p25_75_cnt/len(tern_df)*100:.1f}%)",
            )
        )

        fig_tern.add_trace(
            go.Scatterternary(
                a=agg_tern["a_norm"],
                b=agg_tern["b_norm"],
                c=agg_tern["c_norm"],
                mode="markers+text",
                name=f"5%网格合并实测簇 (共 {len(agg_tern)} 个网格点汇总 15,513 条记录)",
                marker=dict(
                    size=agg_tern["marker_size"],
                    color=agg_tern["peg_mean"].clip(0.5, 5.0),
                    colorscale="Viridis",
                    cmin=0.5,
                    cmax=5.0,
                    colorbar=dict(
                        title=dict(text="第4组分 PEG<br>均值 (mol%)", font=dict(color="#e2e8f0", size=11)),
                        tickfont=dict(color="#cbd5e1", size=10),
                        thickness=12,
                        len=0.55,
                        x=1.02,
                    ),
                    opacity=0.88,
                    line=dict(width=1.2, color="#0f172a"),
                ),
                text=agg_tern["cluster_label"],
                textposition="middle right",
                textfont=dict(size=11, color="#ffffff"),
                hovertext=(
                    "<b>该网格合并实验总数: n = " + agg_tern["n_records"].astype(str) + " 条</b>"
                    + " (LNPDB: " + agg_tern["n_lnpdb"].astype(str) + " | ATLAS: " + agg_tern["n_atlas"].astype(str) + ")"
                    + "<br>代表四组分摩尔比: <b>" + agg_tern["top_ratio"] + "</b>"
                    + "<br>网格四组分均值: IL=" + agg_tern["il_mean"].round(1).astype(str)
                    + "% | HL=" + agg_tern["hl_mean"].round(1).astype(str)
                    + "% | Chol=" + agg_tern["chol_mean"].round(1).astype(str)
                    + "% | <b>PEG=" + agg_tern["peg_mean"].round(2).astype(str) + "%</b>"
                ),
                hoverinfo="text",
            )
        )

        ref_s3 = ref_point["il"] + ref_point["hl"] + ref_point["chol"]
        fig_tern.add_trace(
            go.Scatterternary(
                a=[ref_point["il"] / ref_s3 * 100.0],
                b=[ref_point["hl"] / ref_s3 * 100.0],
                c=[ref_point["chol"] / ref_s3 * 100.0],
                mode="markers",
                name=f"对照基准: {ref_point['name']}",
                marker=dict(size=16, color="#ef4444", symbol="star", line=dict(width=2, color="#ffffff")),
            )
        )
        fig_tern.update_layout(
            title="四组分三元网格聚合密度图 (94 个 5% 网格气泡汇总 15,513 条记录；颜色=第4组分 PEG%)",
            ternary=dict(
                sum=100,
                bgcolor="#0f172a",
                aaxis=dict(title="可电离脂质 IL (三元归一化%)", min=10, color="#f8fafc", gridcolor="#334155", tickfont=dict(size=11)),
                baxis=dict(title="辅助脂质 HL (三元归一化%)", min=0, color="#f8fafc", gridcolor="#334155", tickfont=dict(size=11)),
                caxis=dict(title="胆固醇 Chol (三元归一化%)", min=10, color="#f8fafc", gridcolor="#334155", tickfont=dict(size=11)),
            ),
        )
        apply_dark_layout(fig_tern, height=540)
        fig_tern.update_layout(margin=dict(l=65, r=85, t=95, b=55))
        show_plotly_chart(fig_tern)
        render_interpretation(
            "<b>【图表作用】</b>将全库 15,513 条实测记录按 <code>5%</code> 三元网格合并为 <b>94 个聚合气泡</b>（大幅提速并消除单点杂乱），同时用<b>气泡面积表示实验样本量 <code>n</code></b>、用<b>气泡颜色编码第 4 组分 <code>PEG 摩尔比 (mol%)</code></b>。<br>"
            f"<b>【客观读图方式】</b>绿色六边形 <b>P25–P75 核心区</b>内部包含 <b>{in_p25_75_cnt:,} 条记录（占 59.4%）</b>，灰色五边形 <b>P5–P95 区间</b>内部包含 <b>{in_p5_95_cnt:,} 条记录（占 88.1%）</b>；颜色越偏黄绿代表该区域配方的第 4 组分 PEG 比例越高（<code>≥2.5%</code>），越偏蓝紫代表 PEG 比例越低（<code>1.0%–1.5%</code>）。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>鼠标悬停在任意气泡上即可同时读取该区域的<b>四组分均值（IL / HL / Chol / PEG）</b>、最高频代表配比与重叠样本数 <code>n</code>。"
        )

    with col_t1_right:
        # Dual-panel shared-Y chart:
        # Left panel = Sample count & dataset percentage share (bar length = sample share %)
        # Right panel = 4-component molar composition (IL + HL + Chol + PEG = 100 mol%)
        top10_df = top_ratios_vc.copy()
        parts = top10_df["四组分摩尔比 (IL : HL : Chol : PEG)"].str.split(" : ", expand=True).astype(float)
        top10_df["IL"] = parts[0]
        top10_df["HL"] = parts[1]
        top10_df["Chol"] = parts[2]
        top10_df["PEG"] = parts[3]
        top10_df["y_label"] = top10_df["四组分摩尔比 (IL : HL : Chol : PEG)"]
        top10_rev = top10_df.iloc[::-1]

        fig_top_r = make_subplots(
            rows=1,
            cols=2,
            shared_yaxes=True,
            column_widths=[0.44, 0.56],
            horizontal_spacing=0.05,
            subplot_titles=("样本数量与占全库比例 (%)", "四组分摩尔百分比构成 (100 mol%)"),
        )

        # Panel 1: Sample count & percentage share bar
        fig_top_r.add_trace(
            go.Bar(
                y=top10_rev["y_label"],
                x=top10_rev["占公开库比例 (%)"],
                name="占全库样本比例 (%)",
                orientation="h",
                marker_color="#2dd4bf",
                text=top10_rev["公开库真实记录数 (n)"].astype(str) + " (" + top10_rev["占公开库比例 (%)"].round(1).astype(str) + "%)",
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color="#e2e8f0", size=10.5),
                showlegend=False,
                hovertemplate="<b>配比: %{y}</b><br>实测记录数: %{text}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Panel 2: 4-component 100% stacked bar
        for comp_col, comp_name, comp_color in [
            ("IL", "可电离脂质 IL", "#38bdf8"),
            ("HL", "辅助脂质 HL", "#10b981"),
            ("Chol", "胆固醇 Chol", "#f59e0b"),
            ("PEG", "PEG脂质 PEG", "#ec4899"),
        ]:
            fig_top_r.add_trace(
                go.Bar(
                    y=top10_rev["y_label"],
                    x=top10_rev[comp_col],
                    name=comp_name,
                    orientation="h",
                    marker_color=comp_color,
                    text=np.where(top10_rev[comp_col] >= 8.0, top10_rev[comp_col].round(0).astype(int).astype(str) + "%", ""),
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(color="#0f172a" if comp_col != "PEG" else "#ffffff", size=10),
                    hovertemplate=f"<b>配比: %{{y}}</b><br>{comp_name}: %{{x:.1f}} mol%<extra></extra>",
                ),
                row=1,
                col=2,
            )

        fig_top_r.update_layout(
            barmode="stack",
            title="Top 10 高频实测处方：左看样本数量占比 (n / %)，右看四组分摩尔比构成 (合计占全库 78.1%)",
        )
        fig_top_r.update_xaxes(title_text="占全库总样本比例 (%)", range=[0, 56], row=1, col=1)
        fig_top_r.update_xaxes(title_text="四组分构成 (IL+HL+Chol+PEG = 100%)", range=[0, 102], row=1, col=2)
        fig_top_r.update_annotations(font=dict(color="#e2e8f0", size=12))
        apply_dark_layout(fig_top_r, height=540, show_legend=True)
        fig_top_r.update_layout(margin=dict(l=145, r=20, t=95, b=45))
        show_plotly_chart(fig_top_r)
        render_interpretation(
            "<b>【图表作用】</b>采用左右联动双子图（共享纵轴 Top 10 处方）：<b>左半图柱长展示每组处方的真实样本数量 <code>n</code> 与占全库比例（%）</b>，<b>右半图四色堆叠条展示该处方的四组分摩尔百分比构成（<code>IL + HL + Chol + PEG = 100%</code>）</b>。<br>"
            "<b>【客观读图方式】</b>从左半图可直接看出样本量高度集中在前三组配比：<code>35.0 : 16.0 : 46.5 : 2.5</code>（<b>5,827 条，占 37.6%</b>）、<code>50.0 : 10.0 : 38.5 : 1.5</code>（<b>2,785 条，占 18.0%</b>）、<code>50.0 : 38.0 : 10.0 : 2.0</code>（<b>1,494 条，占 9.6%</b>）；对应视线向右平移至右半图，即可读取该行配比的 <b>IL（蓝）</b>、<b>HL（绿）</b>、<b>Chol（琥珀色）</b>与 <b>PEG（品红）</b> 各自占比。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>同时兼顾“公开库验证样本量（左半图柱长）”与“四组分化学配比结构（右半图四色比例）”，优先选择样本基数最大的前两组配比作为湿实验基准对照。"
        )

    st.dataframe(df_quantiles, use_container_width=True, hide_index=True)
    render_interpretation(
        "<b>【表格作用】</b>列出全部非空实测变量（四组分摩尔比、实测粒径、实测 PDI、实测包封率）的样本数 <code>n</code>、最小值、5%/25%/50%(中位数)/75%/95% 分位数、均值与最大值。<br>"
        "<b>【辅助皮下 (SC) 配方选型用法】</b>用于查阅各组分与理化指标的基准分位值：例如 <code>PEG (mol%)</code> 的 P25–P75 为 <code>1.50%–2.50%</code>，实测粒径 P25 为 <code>80.92 nm</code>、中位数为 <code>111.00 nm</code>，实测包封率中位数为 <code>83.06%</code>（P75 为 <code>90.00%</code>）。"
    )

    col_t1_b1, col_t1_b2 = st.columns(2)
    with col_t1_b1:
        atlas_size_df = df_atlas.dropna(subset=["size_nm_obs"]).copy()
        fig_route_box = px.box(
            atlas_size_df,
            x="route",
            y="size_nm_obs",
            color="route",
            points="all",
            hover_data=["record_id", "ionizable_lipid", "peg_lipid", "molar_ratio_str", "publication_id"],
            title="LNP_ATLAS 各给药途径的实测粒径分布 (n = 925)",
            labels={"route": "给药途径 (Route)", "size_nm_obs": "实测粒径 Size (nm)"},
        )
        fig_route_box.add_hline(
            y=100.0,
            line_dash="dash",
            line_color="#10b981",
            annotation_text="100 nm 粒径参考线",
            annotation_font_color="#34d399",
        )
        apply_dark_layout(fig_route_box, height=380, show_legend=False)
        show_plotly_chart(fig_route_box)
        st.dataframe(df_route_stats, use_container_width=True, hide_index=True)
        render_interpretation(
            "<b>【图表作用】</b>按文献实验给药途径分组，展示 <code>LNP_ATLAS</code> 中 925 条非空实测粒径的箱线分布及分组统计表。<br>"
            "<b>【客观读图方式】</b>箱体中线为中位数，上下沿为 P25 与 P75；表格给出各途径样本数及 <code>&lt;100 nm</code> 占比：<code>Subcutaneous</code>（n=21）粒径中位数为 <code>90.1 nm</code>（P25–P75 为 <code>80.0–95.9 nm</code>，85.7% 样本 &lt;100 nm），<code>Intramuscular</code>（n=107）中位数为 <code>115.6 nm</code>，<code>Intravenous</code>（n=332）中位数为 <code>130.1 nm</code>。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>参考已发表皮下注射文献的实测粒径四分位区间（<code>80.0–95.9 nm</code>），将待测皮下配方的微流控合成目标粒径设定在 <code>≤ 95–100 nm</code> 范围内。"
        )

    with col_t1_b2:
        fig_mix_box = px.box(
            atlas_size_df,
            x="mixing_method_label",
            y="size_nm_obs",
            color="mixing_method_label",
            points="all",
            hover_data=["record_id", "ionizable_lipid", "peg_lipid", "molar_ratio_str", "publication_id"],
            color_discrete_map={
                "微流控混合 (Microfluidic)": "#10b981",
                "手工/移液/薄膜法 (Manual/Batch)": "#f43f5e",
                "未明确标注 (Not Specified)": "#64748b",
            },
            title="LNP_ATLAS 混匀工艺对实测粒径的影响 (n = 925)",
            labels={"mixing_method_label": "混匀工艺类别", "size_nm_obs": "实测粒径 Size (nm)"},
        )
        fig_mix_box.add_hline(y=100.0, line_dash="dash", line_color="#38bdf8")
        apply_dark_layout(fig_mix_box, height=380, show_legend=False)
        show_plotly_chart(fig_mix_box)
        st.dataframe(df_mixing_stats, use_container_width=True, hide_index=True)
        render_interpretation(
            "<b>【图表作用】</b>对比 <code>LNP_ATLAS</code> 中不同混匀工艺类别下的实测粒径、实测 PDI 与实测包封率分布。<br>"
            "<b>【客观读图方式】</b>微流控混合组（n=465）实测粒径中位数为 <code>87.4 nm</code>（P25–P75 为 <code>71.6–116.5 nm</code>，66.2% 样本 &lt;100 nm，包封率中位数 <code>87.1%</code>）；手工/移液/薄膜法组（n=122）实测粒径中位数为 <code>153.2 nm</code>（仅 19.7% 样本 &lt;100 nm，包封率中位数 <code>74.4%</code>）。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>若目标是获得符合皮下分布区间（<code>80–95 nm</code>）的颗粒，在制备工艺上应采用微流控混合而非手工移液混合。"
        )

# ==============================================================================
# TAB 2: CONTROLLED EXPERIMENTAL COMPARISONS IN THE DATASETS
# ==============================================================================
with tab2:
    # Top row: Large-sample dataset-wide comparisons across LNP_ATLAS (n=925) and LNPDB (n=96 systematic PEG sweep)
    col_t2_lg1, col_t2_lg2 = st.columns(2)
    with col_t2_lg1:
        top_pegs = ["C14-PEG2000", "DMG-PEG2000", "PEG-c-DMA", "DSPE-PEG2000", "DMPE-PEG2000", "ALC-0159"]
        atlas_peg_df = df_atlas[df_atlas["peg_lipid"].isin(top_pegs) & df_atlas["size_nm_obs"].notna()].copy()
        fig_peg_box = px.box(
            atlas_peg_df,
            x="peg_lipid",
            y="size_nm_obs",
            color="peg_lipid",
            points="outliers",
            category_orders={"peg_lipid": top_pegs},
            title=f"LNP_ATLAS 全库大样本对比：6 种主流 PEG 脂质实测粒径分布 (n = {len(atlas_peg_df)})",
            labels={"peg_lipid": "PEG 脂质种类 (全库跨文献实测)", "size_nm_obs": "实测粒径 Size (nm)"},
        )
        fig_peg_box.add_hline(y=100.0, line_dash="dash", line_color="#10b981", annotation_text="100 nm 参考线", annotation_font_color="#34d399")
        apply_dark_layout(fig_peg_box, height=390, show_legend=False)
        show_plotly_chart(fig_peg_box)
        render_interpretation(
            f"<b>【图表作用】</b>汇总 <code>LNP_ATLAS</code> 全库 <b>{len(atlas_peg_df)} 条</b>非空实测记录，展示不同 PEG 脂质在大样本跨文献下的粒径分布（非单篇小样本）。<br>"
            "<b>【客观读图方式】</b><code>C14-PEG2000</code>（n=307，中位数 114.6 nm）、<code>DMG-PEG2000</code>（n=243，中位数 111.2 nm，包封率中位数 88.0%）、<code>PEG-c-DMA</code>（n=52，中位数 51.6 nm）、<code>DSPE-PEG2000</code>（n=22，中位数 59.0 nm）、<code>DMPE-PEG2000</code>（n=19，中位数 87.5 nm，包封率中位数 91.5%）。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>结合大样本分布与下方单变量受控实验共同判断：<code>DMG-PEG2000</code> 与 <code>DMPE-PEG2000</code> 兼具大样本验证基数与高包封率。"
        )

    with col_t2_lg2:
        sweep_96 = df_lnpdb_peg_sweeps[df_lnpdb_peg_sweeps["Publication_PMID"] == 39875076.0].copy()
        sweep_96["peg_label"] = sweep_96["peg_bin"].astype(str) + "%"
        order_peg = ["0.5%", "1.0%", "1.6%", "3.0%", "5.0%", "10.0%"]
        fig_sweep96 = px.box(
            sweep_96,
            x="peg_label",
            y="Experiment_value",
            color="peg_label",
            points="all",
            category_orders={"peg_label": order_peg},
            hover_data=["LNP_ID", "IL_name", "HL_name", "il_mol_pct", "hl_mol_pct", "chol_mol_pct"],
            title="LNPDB 系统性 6 梯度 PEG 摩尔比 (0.5% → 10%) 实测表达分布 (PMID: 39875076, n = 96)",
            labels={"peg_label": "PEG 脂质摩尔比梯度 (mol%)", "Experiment_value": "实测归一化发光表达值"},
        )
        fig_sweep96.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8")
        apply_dark_layout(fig_sweep96, height=390, show_legend=False)
        show_plotly_chart(fig_sweep96)
        render_interpretation(
            "<b>【图表作用】</b>展示 <code>LNPDB</code>（<code>PMID: 39875076</code>，共 <b>96 条记录</b>：16 组脂质配方 × 6 个 PEG 摩尔比梯度）中，当 PEG 摩尔比从 <code>0.5%</code> 系统递增至 <code>10.0%</code> 时的实测表达量变化。<br>"
            "<b>【客观读图方式】</b>每个梯度含 16 条配对实验，随 PEG 比例升高，中位数依次为：<code>0.5% (+1.12) → 1.0% (+0.31) → 1.6% (+0.12) → 3.0% (-0.55) → 5.0% (-0.68) → 10.0% (-0.85)</code>。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>与右下角 MC3 粒径图对照可见<b>“PEG 比例权衡规律”</b>：提高 PEG 比例（如 ≥3%–10%）虽能缩小粒径，但会显著降低转染表达（中位数跌为负值）；因此在满足粒径 <code>≤100 nm</code> 的前提下，应将 PEG 摩尔比控制在 <code>1.0%–2.5%</code> 区间。"
        )

    col_t2_a, col_t2_b = st.columns(2)

    with col_t2_a:
        # Drop #869 where size_nm is NaN in raw LNP_ATLAS.csv so the bar chart has no empty slot
        sc_plot_df = df_sc_jconrel.dropna(subset=["size_nm_obs"]).copy()
        sc_plot_df["short_label"] = (
            "#" + sc_plot_df["lnp_id_num"].astype(str) + " " + sc_plot_df["peg_lipid"]
            + " (" + np.where(sc_plot_df["is_microfluidic"] == 1.0, "微流控", "手工") + ")"
        )
        fig_sc_jcr = go.Figure()
        fig_sc_jcr.add_trace(
            go.Bar(
                x=sc_plot_df["short_label"],
                y=sc_plot_df["size_nm_obs"],
                name="实测粒径 Size (nm)",
                marker_color=np.where(sc_plot_df["size_nm_obs"] <= 100.0, "#10b981", "#f43f5e"),
                text=sc_plot_df["size_nm_obs"].round(1),
                textposition="outside",
            )
        )
        fig_sc_jcr.add_hline(
            y=100.0,
            line_dash="dash",
            line_color="#38bdf8",
            annotation_text="100 nm 参考线",
            annotation_font_color="#38bdf8",
        )
        fig_sc_jcr.update_layout(
            title="单篇受控实验 1：SC 皮下注射 PEG 种类与混匀工艺对比 (DOI: 10.1016/j.jconrel.2025.01.071, n = 12)",
            xaxis_title="LNP_ATLAS 记录编号与 PEG 脂质类型 (固定 ALC-0315 46.3:9.4:42.7:1.6)",
            yaxis_title="实测粒径 Size (nm)",
            yaxis=dict(range=[0, 215]),
        )
        apply_dark_layout(fig_sc_jcr, height=400, show_legend=False)
        fig_sc_jcr.update_xaxes(tickangle=-30)
        show_plotly_chart(fig_sc_jcr)
        render_interpretation(
            "<b>【图表作用】</b>展示单篇严格控制变量文献 <code>DOI: 10.1016/j.jconrel.2025.01.071</code>（<code>LNP_ATLAS #862–#874</code>）在固定 <code>ALC-0315 : DSPC : Chol : PEG = 46.3 : 9.4 : 42.7 : 1.6</code> 下改变混匀方式与 PEG 脂质种类的实测粒径对比（注：原表记录 <code>#869 DMPE-PEG2000</code> 未录入 DLS 粒径数值 <code>size_nm=NaN</code>，已从柱状图隐去并保留于下方明细表）。<br>"
            "<b>【客观读图方式（严格区分原表记载的体外细胞与小鼠皮下体内结果）】</b><br>"
            "• <code>#863 (ALC-0159 微流控, 70.0 nm, SC)</code> vs <code>#862 (手工, 183.3 nm, SC)</code>：HepG2 表达高 <code>9.36 倍</code>、A549 高 <code>4.92 倍</code>；<br>"
            "• <code>#864 (DMG-PEG2000, 65.0 nm)</code> 与 <code>#869 (DMPE-PEG2000)</code>（原表记录为 <code>In Vitro</code>）：在 HepG2 细胞中表达分别为 <code>#866 (DSG-PEG2000)</code> 与 <code>#870 (DSPE-PEG2000)</code> 的 <code>20.57 倍</code> 与 <code>49.25 倍</code>；<br>"
            "• <code>#867/#872 (C8-Ceramide-PEG2000, 70.6/80.0 nm, SC)</code> vs <code>#870/#874 (DSPE-PEG2000, 92.8/111.2 nm, SC)</code>：在 BALB/c 小鼠皮下（SC）体内实验中，<code>#867/#872</code> 富集于注射部位与淋巴结且 Anti-PEG IgM 极低（首针 RBD-ACE2 抑制率 <code>~60%</code>），而 <code>#870/#874 (DSPE-PEG2000)</code> 体内表达最低、首针抑制率仅 <code>29.9%</code> 且诱导最高 Anti-PEG IgM。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>在皮下给药测试中，可参考该受控实验优先选用 <code>ALC-0159</code>、<code>C8-Ceramide-PEG2000</code>、<code>DMG-PEG2000</code> 或 <code>DMPE-PEG2000</code>。"
        )

    with col_t2_b:
        rep_valid = df_repeat_bmr.dropna(subset=["second_dose_maintained_expression_pct", "measured_anti_peg_igm_u_ml"]).copy()
        rep_valid["short_label"] = "#" + rep_valid["lnp_id_num"].astype(str) + " " + rep_valid["ionizable_lipid"] + "+" + rep_valid["peg_lipid"]
        fig_rep = go.Figure()
        fig_rep.add_trace(
            go.Bar(
                x=rep_valid["short_label"],
                y=rep_valid["second_dose_maintained_expression_pct"],
                name="第 2 针蛋白表达维持率 (%)",
                marker_color="#10b981",
                text=rep_valid["second_dose_maintained_expression_pct"].round(1).astype(str) + "%",
                textposition="outside",
                textfont=dict(size=11, color="#34d399"),
                cliponaxis=False,
                yaxis="y1",
                offsetgroup=0,
            )
        )
        fig_rep.add_trace(
            go.Bar(
                x=rep_valid["short_label"],
                y=rep_valid["measured_anti_peg_igm_u_ml"],
                name="实测 Anti-PEG IgM (U/mL)",
                marker_color="#f43f5e",
                text=rep_valid["measured_anti_peg_igm_u_ml"].round(0).astype(int).astype(str),
                textposition="outside",
                textfont=dict(size=11, color="#fda4af"),
                cliponaxis=False,
                yaxis="y2",
                offsetgroup=1,
            )
        )
        fig_rep.update_layout(
            title="重复给药第 2 针表达维持率 vs 实测 Anti-PEG IgM (DOI: 10.34133/bmr.0017, IV)",
            xaxis_title="LNP_ATLAS 记录编号与脂质组合 (静脉重复给药 2 针 mRNA)",
            yaxis=dict(title="第 2 针表达维持率 (%)", range=[0, 118], automargin=True),
            yaxis2=dict(
                title="实测 Anti-PEG IgM (U/mL)",
                overlaying="y",
                side="right",
                range=[0, 2350],
                showgrid=False,
                tickfont=dict(color="#fda4af", size=11),
                title_font=dict(color="#fda4af", size=12),
                automargin=True,
            ),
            barmode="group",
        )
        apply_dark_layout(fig_rep, height=420)
        fig_rep.update_layout(margin=dict(l=65, r=85, t=78, b=80))
        fig_rep.update_xaxes(tickangle=-18)
        show_plotly_chart(fig_rep)
        render_interpretation(
            "<b>【图表作用】</b>展示文献 <code>DOI: 10.34133/bmr.0017</code>（<code>LNP_ATLAS #509–#514</code>，原表给药途径为静脉注射 <code>Intravenous</code>）重复给药 2 针 mRNA 后的实测蛋白表达维持率与 Anti-PEG IgM 浓度。<br>"
            "<b>【客观读图方式】</b>左纵轴（绿色柱）为第 2 针相对于第 1 针的蛋白表达维持百分比，右纵轴（红色柱）为实测血清 Anti-PEG IgM 浓度（U/mL）："
            "固定 <code>SM-102 (50:10:38.5:1.5)</code> 时，<code>#509 (DMG-PEG2000)</code> 维持率为 <code>84.5%</code>、IgM 为 <code>639.6 U/mL</code>；"
            "换成 <code>#510 (C16-Ceramide-PEG2000)</code> 后维持率降至 <code>43.4%</code>、IgM 升至 <code>1817.7 U/mL</code>。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>若目标适应症需多次重复给药，可参考该受控实验中左高右低（高维持率、低 Anti-PEG IgM）的实测规律优先选用 <code>DMG-PEG2000</code>。"
        )

    col_t2_c, col_t2_d = st.columns(2)
    with col_t2_c:
        fig_peg8 = px.bar(
            df_lnpdb_peg8.iloc[::-1],
            x="Experiment_value",
            y="PEG_name",
            orientation="h",
            text="Experiment_value",
            color="Experiment_value",
            color_continuous_scale="RdYlGn",
            title="IM 固定配方 (40:30:28.5:1.5) 下 8 种 PEG 脂质实测体内表达 (PMID: 40131321)",
            labels={"Experiment_value": "实测归一化体内表达值 (luminescence_normalized)", "PEG_name": "PEG 脂质种类"},
        )
        fig_peg8.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
        fig_peg8.update_coloraxes(showscale=False)
        apply_dark_layout(fig_peg8, height=390, show_legend=False)
        fig_peg8.update_layout(margin=dict(l=130, r=60, t=28, b=45))
        show_plotly_chart(fig_peg8)
        render_interpretation(
            "<b>【图表作用】</b>展示 <code>LNPDB #19017–#19024</code>（<code>PMID: 40131321</code>）固定 <code>OF-02 : DOPE : Chol : PEG = 40 : 30 : 28.5 : 1.5</code> 在小鼠肌肉注射下更换 8 种 PEG 脂质的实测归一化体内表达值。<br>"
            "<b>【客观读图方式】</b>横轴为归一化发光强度（正值代表高于该批次均值，负值代表低于均值）：<code>DMG-PEG5000</code> 为 <code>+1.746</code>，<code>DMG-PEG2000</code> 为 <code>+1.240</code>，<code>DSG-PEG2000</code> 为 <code>+0.076</code>，<code>DPG-PEG2000</code> 为 <code>-0.051</code>，<code>DSG-PEG5000</code> 为 <code>-1.063</code>。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>用于在固定前三组分比例时，对比不同酰基链长度（C14 DMG vs C16 DPG vs C18 DSG）对体内表达实测值的影响。"
        )

    with col_t2_d:
        df_ax4_dspc = df_atlas[df_atlas["lnp_id_num"].isin(range(756, 763))].sort_values("peg_mol_pct")
        df_ax4_dope = df_atlas[df_atlas["lnp_id_num"].isin(range(763, 770))].sort_values("peg_mol_pct")
        fig_mc3 = go.Figure()
        # EE (%) curves on right Y-axis (solid/dashed bold lines showing collapse beyond 9.2% up to 33.7%)
        fig_mc3.add_trace(
            go.Scatter(
                x=df_ax4_dspc["peg_mol_pct"],
                y=df_ax4_dspc["ee_pct_obs"],
                mode="lines+markers+text",
                name="AX4+DSPC 实测 EE% (#756–#762, mRNA)",
                line=dict(color="#10b981", width=3),
                marker=dict(size=9, color="#10b981", symbol="diamond"),
                text=df_ax4_dspc["ee_pct_obs"].round(0).astype(int).astype(str) + "%",
                textposition="top center",
                yaxis="y2",
            )
        )
        fig_mc3.add_trace(
            go.Scatter(
                x=df_ax4_dope["peg_mol_pct"],
                y=df_ax4_dope["ee_pct_obs"],
                mode="lines+markers",
                name="AX4+DOPE 实测 EE% (#763–#769, mRNA)",
                line=dict(color="#f59e0b", width=2.5, dash="dash"),
                marker=dict(size=8, color="#f59e0b", symbol="circle"),
                yaxis="y2",
            )
        )
        fig_mc3.add_trace(
            go.Scatter(
                x=df_mc3_mtna["peg_mol_pct"],
                y=df_mc3_mtna["ee_pct_obs"],
                mode="lines+markers",
                name="MC3+DSPC 实测 EE% (#193–#195, siRNA)",
                line=dict(color="#a855f7", width=2.2, dash="dot"),
                marker=dict(size=8, color="#a855f7", symbol="square"),
                yaxis="y2",
            )
        )
        # Size (nm) curve on left Y-axis
        fig_mc3.add_trace(
            go.Scatter(
                x=df_ax4_dspc["peg_mol_pct"],
                y=df_ax4_dspc["size_nm_obs"],
                mode="lines+markers",
                name="AX4+DSPC 实测粒径 nm (#756–#762)",
                line=dict(color="#38bdf8", width=2.2, dash="dot"),
                marker=dict(size=7, color="#38bdf8"),
                yaxis="y1",
            )
        )
        fig_mc3.update_layout(
            title="PEG 摩尔比全梯度 (1.5% → 9.2% → 33.7%) 对实测包封率 EE 与粒径的影响",
            xaxis_title="DMG-PEG2000 归一化摩尔比 (mol%)",
            yaxis=dict(title="实测粒径 Size (nm)", range=[40, 155], automargin=True),
            yaxis2=dict(
                title="实测包封率 EE (%)",
                overlaying="y",
                side="right",
                range=[0, 108],
                showgrid=False,
                tickfont=dict(color="#34d399", size=11),
                title_font=dict(color="#34d399", size=12),
                automargin=True,
            ),
        )
        apply_dark_layout(fig_mc3, height=405)
        fig_mc3.update_layout(margin=dict(l=65, r=85, t=82, b=55))
        show_plotly_chart(fig_mc3)
        render_interpretation(
            "<b>【图表作用】</b>汇总 <code>LNP_ATLAS</code> 中三组严格控制变量的单变量 <code>DMG-PEG2000</code> 梯度实验（横轴覆盖 <code>1.48%</code> 直至极端高浓度 <code>33.67%</code>）："
            "① <code>ATLAS #756–#762</code>（<code>AX4+DSPC 50:10:38.5:X</code>，mRNA，7 个梯度）；"
            "② <code>ATLAS #763–#769</code>（<code>AX4+DOPE 50:10:38.5:X</code>，mRNA，7 个梯度）；"
            "③ <code>ATLAS #193–#195</code>（<code>MC3+DSPC 51:10:39:X</code>，siRNA，3 个梯度）。<br>"
            "<b>【客观读图方式（直接用实测数据回答：若继续提高 PEG &gt; 9.2%，效果会不会反弹？）】</b><br>"
            "• 此前仅看 <code>#193–#195</code>（止于 <code>9.09%</code>）无法看到 <code>&gt;9.2%</code> 之后的走势；而 <code>#756–#762 (DSPC)</code> 与 <code>#763–#769 (DOPE)</code> 两组独立实测梯度直接测到了 <code>13.22% → 20.24% → 33.67%</code>：<br>"
            "• 当 <code>PEG</code> 超过 <code>9.22%</code>（此时 DSPC 组 <code>EE=42%</code>、DOPE 组 <code>EE=45%</code>）继续升高至 <b><code>13.22% → 20.24% → 33.67%</code></b> 时，两组实测包封率<b>不仅没有任何反弹，反而继续单调暴跌至 <code>26%/29% → 18%/19% → 10%/10%</code></b>！<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>三组独立受控实验共同证明：在固定前三组分比例下，上调 <code>DMG-PEG2000</code> 超过 <code>4.8%–9.2%</code> 后包封率呈单调不可逆崩塌（直至 <code>33.7%</code> 时仅剩 <code>10%</code>），必须将 <code>PEG</code> 摩尔比严格限制在合理窗口内。"
        )

    st.markdown("##### 📋 皮下注射 (SC) 与重复给药受控队列原始记录明细表 (`LNP_ATLAS #862–#874` & `#509–#514`)")
    cohort_table = pd.concat([df_sc_jconrel, df_repeat_bmr], ignore_index=True)[
        ["record_id", "route", "ionizable_lipid", "helper_lipid", "peg_lipid", "molar_ratio_str", "mixing_method_label", "size_raw_str", "pdi_raw_str", "ee_raw_str", "bioactivity_profile", "publication_id"]
    ].rename(columns={
        "record_id": "记录编号",
        "route": "给药途径",
        "ionizable_lipid": "可电离脂质",
        "helper_lipid": "辅助脂质",
        "peg_lipid": "PEG脂质",
        "molar_ratio_str": "摩尔比 (IL:HL:Chol:PEG)",
        "mixing_method_label": "混匀工艺",
        "size_raw_str": "原文实测粒径 (nm)",
        "pdi_raw_str": "原文实测 PDI",
        "ee_raw_str": "原文实测 EE (%)",
        "bioactivity_profile": "原文实测生物学结果记录",
        "publication_id": "文献 DOI",
    })
    st.dataframe(cohort_table, use_container_width=True, hide_index=True)
    render_interpretation(
        "<b>【表格作用】</b>展示上述两项皮下与重复给药受控研究在 <code>LNP_ATLAS.csv</code> 中的原始记录行（未测量字段保持为空/nan）。<br>"
        "<b>【辅助皮下 (SC) 配方选型用法】</b>用于逐行核对每组处方的精确摩尔比、混匀工艺、实测粒径均值±标准差以及原文生物学终点描述文本。"
    )

# ==============================================================================
# TAB 3: SHAP FEATURE ATTRIBUTION & UNIVARIATE CORRELATION PATTERN MINING
# ==============================================================================
with tab3:
    n_sz_atlas = int(df_atlas["size_nm_obs"].notna().sum())
    n_ee_atlas = int(df_atlas["ee_pct_obs"].notna().sum())
    n_pdi_atlas = int(df_atlas["pdi_obs"].notna().sum())
    n_iv_lnpdb = int(empirical_metrics_df.loc[empirical_metrics_df["数据来源"].str.contains("LNPDB"), "真实非空总样本数 (n)"].iloc[0])
    endpoint_map = {
        f"实测粒径 Size (nm) [LNP_ATLAS, n={n_sz_atlas}]": ("size_nm_obs", "nm", "实测粒径 Size (nm)"),
        f"实测包封率 EE (%) [LNP_ATLAS, n={n_ee_atlas}]": ("ee_pct_obs", "%", "实测包封率 EE (%)"),
        f"实测多分散指数 PDI [LNP_ATLAS, n={n_pdi_atlas}]": ("pdi_obs", "PDI", "实测 PDI"),
        f"实测动物体内表达量 Experiment_value [LNPDB, n={n_iv_lnpdb:,}]": ("lnpdb_invivo_exp", "", "实测归一化体内表达值"),
    }
    selected_ep_label = st.selectbox(
        "选择要挖掘规律的实测终点（仅使用非空真实测量样本）：",
        options=list(endpoint_map.keys()),
        index=0,
    )
    ep_key, ep_unit, ep_short = endpoint_map[selected_ep_label]

    col_t3_left, col_t3_right = st.columns([1.15, 1.0])

    with col_t3_left:
        shap_df = shap_dict[ep_key].head(12).iloc[::-1].copy()
        shap_df["direction_label"] = np.where(
            shap_df["mean_signed_shap"] >= 0,
            "正向推高终点 (+)",
            "负向压低终点 (-)",
        )
        fig_shap = px.bar(
            shap_df,
            x="mean_abs_shap",
            y="feature_zh",
            color="direction_label",
            orientation="h",
            text=shap_df["mean_abs_shap"].round(3),
            color_discrete_map={
                "正向推高终点 (+)": "#f59e0b",
                "负向压低终点 (-)": "#38bdf8",
            },
            title=f"Tree-SHAP 特征贡献度 Top 12：{ep_short}",
            labels={"mean_abs_shap": "平均绝对 SHAP 贡献度 (|SHAP|)", "feature_zh": "实测处方 / RDKit 分子特征"},
        )
        fig_shap.update_traces(textposition="outside", cliponaxis=False)
        apply_dark_layout(fig_shap, height=440)
        fig_shap.update_layout(margin=dict(l=210, r=65, t=78, b=50))
        show_plotly_chart(fig_shap)

        top3_feats = shap_dict[ep_key].head(3)["feature_zh"].tolist()
        render_interpretation(
            f"<b>【图表作用】</b>展示基于非空实测样本训练的 XGBoost 树模型在留出集上的 Tree-SHAP 特征贡献度排序（当前终点：<b>{ep_short}</b>）。<br>"
            f"<b>【客观读图方式】</b>横轴 <code>|SHAP|</code> 为该特征对预测值偏离基线均值的平均绝对贡献量（与终点同量纲），排名前三的特征依次为 <code>{top3_feats[0]}</code>、<code>{top3_feats[1]}</code>、<code>{top3_feats[2]}</code>；颜色区分平均符号方向（蓝色表示特征值增大时平均压低终点值，橙色表示平均推高终点值）。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>用于识别对目标理化或生物学终点敏感度最高的前序变量：在设计实验变量表（DoE）时，优先对排在顶部的配方比例或分子特征设置梯度。"
        )

    with col_t3_right:
        uni_df = univariate_dict[ep_key].head(12).iloc[::-1].copy()
        fig_uni = px.bar(
            uni_df,
            x="Spearman 秩相关系数 (ρ)",
            y="特征名称",
            color="相关性方向",
            orientation="h",
            text="Spearman 秩相关系数 (ρ)",
            color_discrete_map={
                "正相关 (↑随特征增大而升高)": "#f43f5e",
                "负相关 (↓随特征增大而降低)": "#10b981",
            },
            title=f"单变量 Spearman 秩相关系数 (ρ) Top 12：{ep_short}",
        )
        fig_uni.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
        fig_uni.add_vline(x=0.0, line_color="#94a3b8", line_width=1)
        apply_dark_layout(fig_uni, height=440)
        fig_uni.update_layout(margin=dict(l=210, r=65, t=78, b=50), xaxis=dict(range=[-0.65, 0.65]))
        show_plotly_chart(fig_uni)

        top_uni = univariate_dict[ep_key].iloc[0]
        render_interpretation(
            f"<b>【图表作用】</b>展示不经过任何机器学习模型、直接在原始非空数据对上计算的单变量 Spearman 秩相关系数 <code>ρ</code>（当前终点：<b>{ep_short}</b>）。<br>"
            f"<b>【客观读图方式】</b>横轴 <code>ρ</code> 取值范围为 <code>[-1, 1]</code>，绝对值越大表示单调秩相关越强；绿色（<code>ρ &lt; 0</code>）表示特征增大时终点单调下降，红色（<code>ρ &gt; 0</code>）表示特征增大时终点单调上升。当前绝对相关性首位为 <code>{top_uni['特征名称']}</code>（<code>ρ = {top_uni['Spearman 秩相关系数 (ρ)']:.3f}</code>, <code>n = {top_uni['非空配对样本数 (n)']}</code>, <code>p = {top_uni['p-value']:.2e}</code>）。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>将右图（单变量单调相关）与左图（多变量非线性 SHAP）对照读取：若某一变量在两图中均位居前列，说明该变量对该终点具有直接且稳健的调节效应。"
        )

    col_t3_b1, col_t3_b2 = st.columns([1.05, 1.15])
    with col_t3_b1:
        scat_df = test_scatter_dict[ep_key]
        fig_scat = px.scatter(
            scat_df,
            x="measured_value",
            y="predicted_value",
            hover_data=["record_id", "ionizable_lipid", "helper_lipid", "peg_lipid", "molar_ratio_str", "publication_id"],
            title=f"20% 留出集实测值 vs 树模型拟合值 ({ep_short}, n_test={len(scat_df)})",
            labels={"measured_value": f"真实文献实测值 ({ep_unit})", "predicted_value": f"树模型拟合值 ({ep_unit})"},
        )
        fig_scat.update_traces(marker=dict(size=8, color="#38bdf8", opacity=0.8, line=dict(width=1, color="#0f172a")))
        min_v = float(min(scat_df["measured_value"].min(), scat_df["predicted_value"].min()))
        max_v = float(max(scat_df["measured_value"].max(), scat_df["predicted_value"].max()))
        fig_scat.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                line=dict(color="#10b981", dash="dash", width=2),
                name="y = x 对角参考线",
            )
        )
        apply_dark_layout(fig_scat, height=380)
        show_plotly_chart(fig_scat)
        render_interpretation(
            "<b>【图表作用】</b>展示 20% 独立留出测试集（未参与训练）上文献实测值（横轴）与树模型预测值（纵轴）的对应分布。<br>"
            "<b>【客观读图方式】</b>绿色虚线为 <code>y = x</code> 相等线，点偏离虚线的垂直距离即为该样本的预测误差。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>用于评估上方 Tree-SHAP 归因结论的置信度：当测试集秩相关系数 <code>ρ</code> 与决定系数 <code>R²</code> 较高时，对应终点的 SHAP 特征排序更具参考价值。"
        )

    with col_t3_b2:
        st.markdown("##### 📊 四个非空实测终点的树模型留出集评估指标汇总")
        st.dataframe(empirical_metrics_df, use_container_width=True, hide_index=True)
        st.markdown("##### 📋 当前终点单变量 Spearman 秩相关统计明细表")
        st.dataframe(univariate_dict[ep_key].head(10), use_container_width=True, hide_index=True)
        render_interpretation(
            "<b>【表格作用】</b>上表列出 4 个实测终点的非空总样本数 <code>n</code>、留出集样本数 <code>n_test</code>、Spearman <code>ρ</code>、<code>R²</code>、<code>MAE</code> 与 <code>RMSE</code>；下表列出当前终点的单变量相关系数与 <code>p-value</code>。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>通过核查 <code>非空配对样本数 (n)</code> 与 <code>p-value</code>（如 <code>p &lt; 0.05</code>），排除小样本偶然波动带来的伪相关特征。"
        )

# ==============================================================================
# TAB 4: EMPIRICAL PARETO FRONT & TIER 1 / TIER 2 SC mRNA SCREENING
# ==============================================================================
with tab4:
    st.markdown("##### 🧭 基于两大公开数据集实测证据的皮下注射 (SC) mRNA-LNP 分层对照方案表")
    tier_df = pd.DataFrame([
        {
            "方案层级": "数据集实测分位基准框 (Empirical Quantiles)",
            "核心操作与处方配比 (IL : HL : Chol : PEG)": "数据集 P25–P75 核心区 35.0–50.0 : 10.0–23.8 : 34.9–46.5 : 1.5–2.5 mol% | P5–P95 区间 23.8–50.0 : 6.3–38.0 : 10.0–51.1 : 1.0–10.0 mol%",
            "数据集实测统计表现": "三维同时落入 P25–P75 核心区的记录共 9,208 条 (占 59.4%)，落入 P5–P95 区间共 13,668 条 (占 88.1%)",
            "对应数据集实测记录与文献依据": "LNP_ATLAS.csv (978条) + LNPDB.csv (14,535条) 共 15,513 条实测分位数",
        },
        {
            "方案层级": "基线锚点 (IM / IV Baseline)",
            "核心操作与处方配比 (IL : HL : Chol : PEG)": "SM-102 + DSPC + Chol + DMG-PEG2000 (50 : 10 : 38.5 : 1.5) 或 ALC-0315 + DSPC + Chol + ALC-0159 (46.3 : 9.4 : 42.7 : 1.6)",
            "数据集实测统计表现": "ATLAS #854 (SM-102 IM) 实测 85.0 nm (PDI 0.14)；#856 (ALC-0315 IM) 实测 88.0 nm (PDI 0.13)；#509 (SM-102 IV) 实测 71.5 nm (EE 92.3%)",
            "对应数据集实测记录与文献依据": "LNP_ATLAS #854/#856 (DOI:10.1038/s41467-024-50093-7)、#509 (DOI:10.34133/bmr.0017)、LNPDB #14745",
        },
        {
            "方案层级": "Tier 1 (工艺与 PEG 摩尔比微调：不换脂质种类)",
            "核心操作与处方配比 (IL : HL : Chol : PEG)": "固定基准脂质种类，采用微流控混匀并将 DMG-PEG2000 控制在 1.5%–2.75%（如 50:10:38.5:1.5 或 35:16:46.5:2.5）",
            "数据集实测统计表现": "#863 微流控 (70.0 nm) 比 #862 手工 (183.3 nm) HepG2 表达高 9.36 倍；#773 (35:16:46.5:2.5) 实测 71.0 nm、PDI=0.05、EE=96.0%；PMID:39875076 显示 PEG≥3% 时表达中位数跌为负值 (-0.55)",
            "对应数据集实测记录与文献依据": "LNP_ATLAS #862 vs #863 (DOI:10.1016/j.jconrel.2025.01.071)、#773 (DOI:10.1016/j.ijpharm.2023.123050)、LNPDB PMID:39875076",
        },
        {
            "方案层级": "Tier 2A (PEG 种类替换：C14/C8 vs C18)",
            "核心操作与处方配比 (IL : HL : Chol : PEG)": "在固定配比下，对比 ALC-0159 / C8-Ceramide-PEG2000 / DMG-PEG2000 / DMPE-PEG2000 vs DSPE-PEG2000 / DSG-PEG2000",
            "数据集实测统计表现": "小鼠 SC 体内 #867/#872 (C8-Ceramide-PEG, 70.6/80.0 nm) 富集于注射部位与淋巴结且 Anti-PEG IgM 极低，而 #870/#874 (DSPE-PEG, 92.8/111.2 nm) 体内表达垫底且 IgM 最高；体外 #864/#869 比 #866/#870 高 20.57 与 49.25 倍",
            "对应数据集实测记录与文献依据": "LNP_ATLAS #863–#874 (DOI:10.1016/j.jconrel.2025.01.071)、#509 vs #510 (DOI:10.34133/bmr.0017)、LNPDB #19017–#19024",
        },
        {
            "方案层级": "Tier 2B (辅助磷脂 DOPE vs DSPC 替换)",
            "核心操作与处方配比 (IL : HL : Chol : PEG)": "对比 DSPC 处方 (50:10:38.5:1.5) vs DOPE 处方 (50:10:38.5:1.5 或 38.5:17.6:41.2:2.75 / 35:16:46.5:2.5)",
            "数据集实测统计表现": "LNPDB #14746 (SM-102+DOPE) 小鼠局部给药体内表达为 #14745 (SM-102+DSPC) 的 1.25 倍；ATLAS #949 (DOPE 17.6%, SC 99.9 nm, EE 77%) 引流淋巴结富集且实测 CTL 杀伤 53.3%",
            "对应数据集实测记录与文献依据": "LNPDB #14745 vs #14746 (PMID:39502027)、LNP_ATLAS #949–#957 (DOI:10.1038/s41587-019-0247-3)",
        },
    ])
    st.dataframe(tier_df, use_container_width=True, hide_index=True)

    c_f0, c_f1, c_f2, c_f3, c_f4, c_f5 = st.columns([0.95, 1.25, 0.9, 0.9, 0.9, 0.9])
    with c_f0:
        sel_cargos = st.multiselect(
            "核酸载荷 (target_type)：",
            options=["mRNA", "mRNA, siRNA", "siRNA", "DNA", "ASO", "protein", "empty"],
            default=["mRNA", "mRNA, siRNA"],
        )
    with c_f1:
        sel_routes = st.multiselect(
            "给药途径筛选 (LNP_ATLAS)：",
            options=["Subcutaneous", "Intramuscular", "Intradermal", "Intravenous", "Inhaled / Intranasal", "In Vitro", "Other / Unspecified"],
            default=["Subcutaneous", "Intramuscular", "Intradermal"],
        )
    with c_f2:
        max_size_cut = st.slider("实测粒径上限 Size (nm) ≤", min_value=50.0, max_value=180.0, value=100.0, step=5.0)
    with c_f3:
        min_ee_cut = st.slider("实测包封率下限 EE (%) ≥", min_value=50.0, max_value=95.0, value=75.0, step=5.0)
    with c_f4:
        max_pdi_cut = st.slider("实测 PDI 上限 ≤", min_value=0.08, max_value=0.40, value=0.20, step=0.02)
    with c_f5:
        strict_non_null = st.checkbox("仅保留三项均非空记录", value=False)
        focus_core_range = st.checkbox("聚焦核心坐标区 (防离群点挤压)", value=True)

    base_mask = df_atlas["route"].isin(sel_routes) & df_atlas["target_type"].isin(sel_cargos)
    if strict_non_null:
        filtered_atlas = df_atlas[
            base_mask
            & df_atlas["size_nm_obs"].notna()
            & df_atlas["ee_pct_obs"].notna()
            & df_atlas["pdi_obs"].notna()
            & (df_atlas["size_nm_obs"] <= max_size_cut)
            & (df_atlas["ee_pct_obs"] >= min_ee_cut)
            & (df_atlas["pdi_obs"] <= max_pdi_cut)
        ].copy()
    else:
        filtered_atlas = df_atlas[
            base_mask
            & df_atlas["size_nm_obs"].notna()
            & (df_atlas["size_nm_obs"] <= max_size_cut)
            & (df_atlas["ee_pct_obs"].isna() | (df_atlas["ee_pct_obs"] >= min_ee_cut))
            & (df_atlas["pdi_obs"].isna() | (df_atlas["pdi_obs"] <= max_pdi_cut))
        ].copy()
    route_prio = {"Subcutaneous": 0, "Intradermal": 1, "Intramuscular": 2, "Intravenous": 3}
    filtered_atlas["route_rank"] = filtered_atlas["route"].map(route_prio).fillna(9)
    filtered_atlas = filtered_atlas.sort_values(["route_rank", "size_nm_obs", "ee_pct_obs"], ascending=[True, True, False]).reset_index(drop=True)

    col_t4_left, col_t4_right = st.columns([1.08, 1.02])

    with col_t4_left:
        plot_ee_df = df_atlas[base_mask & df_atlas["size_nm_obs"].notna() & df_atlas["ee_pct_obs"].notna()].copy()
        if strict_non_null:
            plot_ee_df = plot_ee_df[plot_ee_df["pdi_obs"].notna()].copy()

        def classify_qc_status(row):
            sz_ok = row["size_nm_obs"] <= max_size_cut
            ee_ok = row["ee_pct_obs"] >= min_ee_cut
            if not (sz_ok and ee_ok):
                return "Size或EE未达标"
            if pd.isna(row["pdi_obs"]):
                return "Size+EE达标 (未测PDI)"
            if row["pdi_obs"] <= max_pdi_cut:
                return "三项实测均达标 (Size+EE+PDI)"
            return f"Size+EE达标但PDI超标 (>{max_pdi_cut:.2f})"

        plot_ee_df["质控状态 (含PDI)"] = plot_ee_df.apply(classify_qc_status, axis=1)

        # Compute non-dominated Empirical Pareto Front (minimizing Size_nm, maximizing EE_pct, subject to PDI <= max_pdi_cut)
        pdi_valid_pool = plot_ee_df[plot_ee_df["pdi_obs"].isna() | (plot_ee_df["pdi_obs"] <= max_pdi_cut)].copy()
        pareto_rows = []
        for idx_i, r_i in pdi_valid_pool.iterrows():
            dom = False
            for idx_j, r_j in pdi_valid_pool.iterrows():
                if idx_i == idx_j:
                    continue
                if (r_j["size_nm_obs"] <= r_i["size_nm_obs"] and r_j["ee_pct_obs"] >= r_i["ee_pct_obs"]) and (
                    r_j["size_nm_obs"] < r_i["size_nm_obs"] or r_j["ee_pct_obs"] > r_i["ee_pct_obs"]
                ):
                    dom = True
                    break
            if not dom:
                pareto_rows.append(r_i)
        pareto_df = pd.DataFrame(pareto_rows).sort_values("size_nm_obs") if len(pareto_rows) > 0 else pd.DataFrame()

        fig_sc_screen = px.scatter(
            plot_ee_df,
            x="size_nm_obs",
            y="ee_pct_obs",
            color="质控状态 (含PDI)",
            color_discrete_map={
                "三项实测均达标 (Size+EE+PDI)": "#10b981",
                "Size+EE达标 (未测PDI)": "#38bdf8",
                f"Size+EE达标但PDI超标 (>{max_pdi_cut:.2f})": "#f59e0b",
                "Size或EE未达标": "#64748b",
            },
            hover_data=["record_id", "route", "target_type", "ionizable_lipid", "helper_lipid", "peg_lipid", "molar_ratio_str", "pdi_obs", "publication_id"],
            title=f"实测多目标帕累托前沿 (Pareto Front)：粒径 vs 包封率 vs PDI (当前达标: {len(filtered_atlas)} 条)",
            labels={"size_nm_obs": "实测粒径 Size (nm) [越小越利好淋巴引流]", "ee_pct_obs": "实测包封率 EE (%) [越高越利好mRNA保护]"},
        )
        fig_sc_screen.update_traces(marker=dict(size=9.5, opacity=0.88, line=dict(width=1, color="#0f172a")))

        if len(pareto_df) > 0:
            pareto_labels = [
                f"#{int(r['lnp_id_num'])} (PEG {r['peg_mol_pct']:.1f}%)" if i != 2 else ""
                for i, (_, r) in enumerate(pareto_df.iterrows())
            ]
            fig_sc_screen.add_trace(
                go.Scatter(
                    x=pareto_df["size_nm_obs"],
                    y=pareto_df["ee_pct_obs"],
                    mode="lines+markers+text",
                    name="跨处方帕累托前沿 (Pareto Front)",
                    line=dict(color="#ef4444", width=2.6),
                    marker=dict(size=12, color="#ef4444", symbol="star", line=dict(width=1.2, color="#ffffff")),
                    text=pareto_labels,
                    textposition="top left",
                    textfont=dict(size=10, color="#fca5a5"),
                    hovertext="<b>帕累托最优实测点: " + pareto_df["record_id"] + "</b><br>配比 (IL:HL:Chol:PEG): " + pareto_df["molar_ratio_str"],
                    hoverinfo="text",
                )
            )

        # Highlight real single-variable PEG-gradient series (ATLAS_756 -> 762, DOI: 10.1016/j.ijpharm.2023.123050)
        collapse_ids = ["ATLAS_756", "ATLAS_757", "ATLAS_758", "ATLAS_759", "ATLAS_760", "ATLAS_761", "ATLAS_762"]
        col_df = plot_ee_df[plot_ee_df["record_id"].isin(collapse_ids)].sort_values("peg_mol_pct", ascending=True)
        if len(col_df) >= 3:
            col_labels = (
                "#"
                + col_df["lnp_id_num"].astype(str)
                + " (PEG "
                + col_df["peg_mol_pct"].round(1).astype(str)
                + "%, EE "
                + col_df["ee_pct_obs"].round(0).astype(int).astype(str)
                + "%)"
            )
            pos_list = ["bottom right", "top right", "middle right", "middle right", "middle right", "middle left", "bottom left"][: len(col_df)]
            fig_sc_screen.add_trace(
                go.Scatter(
                    x=col_df["size_nm_obs"],
                    y=col_df["ee_pct_obs"],
                    mode="lines+markers+text",
                    name="↙ 单变量上调 PEG 轨迹 (#756→#762: PEG 1.5%→33.7%)",
                    line=dict(color="#f59e0b", width=2.5, dash="dot"),
                    marker=dict(size=11, color="#f59e0b", symbol="arrow", angleref="previous"),
                    text=col_labels,
                    textposition=pos_list,
                    textfont=dict(size=9.5, color="#fcd34d"),
                    hovertext=(
                        "<b>受控 PEG 梯度实验 (" + col_df["record_id"] + ")</b>"
                        + "<br>原始配比 (IL:HL:Chol:PEG): " + col_df["raw_ratio_str"]
                        + "<br>归一化摩尔比: " + col_df["molar_ratio_str"]
                        + "<br>实测 Size=" + col_df["size_nm_obs"].round(1).astype(str)
                        + " nm | EE=" + col_df["ee_pct_obs"].round(1).astype(str)
                        + "% | PDI=" + col_df["pdi_obs"].astype(str)
                    ),
                    hoverinfo="text",
                )
            )

        fig_sc_screen.add_vline(x=max_size_cut, line_dash="dash", line_color="#10b981", annotation_text=f"粒径上限 {max_size_cut:.0f} nm", annotation_font_color="#34d399")
        fig_sc_screen.add_hline(y=min_ee_cut, line_dash="dash", line_color="#38bdf8", annotation_text=f"EE 下限 {min_ee_cut:.0f}%", annotation_font_color="#38bdf8")
        if focus_core_range:
            fig_sc_screen.update_xaxes(range=[45, 152])
        apply_dark_layout(fig_sc_screen, height=545)
        show_plotly_chart(fig_sc_screen)
        render_interpretation(
            "<b>【图表作用】</b>展示真实湿实验记录在 <code>横轴：实测粒径 Size (nm)</code> 与 <code>纵轴：实测包封率 EE (%)</code> 平面上的<b>跨处方帕累托最优包络边界（红色星标实线）</b>与<b>单变量上调 PEG 轨迹（橙色箭头点线）</b>（默认开启 <code>聚焦核心坐标区 [45–152 nm]</code> 防止个别 <code>259.6 nm</code> 失败离群点压缩画布，取消勾选可看全范围）。<br>"
            "<b>【客观读图方式（用实测数据回答：若继续提高 PEG &gt; 9.2%，效果会不会反弹？）】</b><br>"
            "• <b>1. <code>PEG &gt; 9.2%</code>（<code>13.2% → 20.2% → 33.7%</code>）时的真实实测走势</b>：顺着橙色箭头 <code>↙</code> 从右上角 <code>#756 (PEG 1.5%, EE 96%)</code> 往下读，经过 <code>#759 (PEG 9.2%, Size 78 nm, EE 42%)</code> 后，继续提高 <code>DMG-PEG2000</code> 至 <b><code>#760 (PEG 13.2%) → #761 (PEG 20.2%) → #762 (PEG 33.7%)</code></b>，实测包封率<b>没有任何反弹，而是继续单调暴跌至 <code>26% → 18% → 10%</code></b>（同文献 DOPE 组 <code>#766→#769</code> 在 <code>PEG 9.2%→13.2%→20.2%→33.7%</code> 下同样从 <code>45%</code> 单调跌至 <code>29% → 19% → 10%</code>，见 Tab 2 右下角全梯度图）。<br>"
            "• <b>2. 为什么 <code>#758 (PEG 4.8%)</code> 的 EE 跌至 <code>76%</code>，而红色帕累托线上的 <code>#775/#776 (PEG 4.9%)</code> 却保持 <code>EE = 94%–95%</code>？</b>因为 <code>#773–#776</code> 将前三组分改为高胆固醇/高 DSPC 配比（<code>35 : 16 : 46.5 : X</code>，<code>Chol=45.4%, DSPC=15.6%</code>），利用胆固醇与饱和磷脂的刚性稳膜作用（同文献 <code>#770 [Chol 7.1%, EE 19%]</code> vs <code>#771 [Chol 60.6%, EE 95%]</code> 实测验证）抵消了 <code>4.9% PEG</code> 的渗漏效应。<br>"
            "<b>【辅助皮下 (SC) 配方选型用法】</b>若保持常规 <code>50:10:38.5</code> 骨架，<code>PEG</code> 不宜超过 <code>3.0%</code>（<code>#757</code>）；若需将粒径压至 <code>54–71 nm</code> 且保持 <code>EE ≥ 94%</code>，应参考红色帕累托拐点 <code>#773 / #776</code> 同步提高胆固醇与 DSPC 比例（<code>35 : 16 : 46.5 : 2.5–4.9</code>）。"
        )

    with col_t4_right:
        right_mode = st.radio(
            "右图实测数据视角切换：",
            options=[
                "LNP_ATLAS 实测散点：PEG% × IL% 平面上的实测粒径与正反例分布 (无插值)",
                "LNPDB 局部间质给药相对于 SM-102 (Spikevax=1.0) 实测体内表达 Top 14",
            ],
            horizontal=True,
        )
        if "PEG% × IL%" in right_mode:
            # 100% raw measured points from LNP_ATLAS (zero interpolation, zero synthetic composite score)
            mrna_local_pts = df_atlas[
                df_atlas["target_type"].str.contains("mRNA", na=False)
                & df_atlas["route"].isin(sel_routes)
                & df_atlas["size_nm_obs"].notna()
                & df_atlas["peg_mol_pct"].notna()
                & df_atlas["il_mol_pct"].notna()
            ].copy()
            mrna_local_pts["is_pass"] = (
                (mrna_local_pts["size_nm_obs"] <= max_size_cut)
                & (mrna_local_pts["pdi_obs"].isna() | (mrna_local_pts["pdi_obs"] <= max_pdi_cut))
                & (mrna_local_pts["ee_pct_obs"].isna() | (mrna_local_pts["ee_pct_obs"] >= min_ee_cut))
            )
            pass_pts = mrna_local_pts[mrna_local_pts["is_pass"]]
            fail_pts = mrna_local_pts[~mrna_local_pts["is_pass"]]

            fig_surf = go.Figure()
            if len(pass_pts) > 0:
                box_x0 = float(pass_pts["peg_mol_pct"].min())
                box_x1 = float(pass_pts["peg_mol_pct"].max())
                box_y0 = float(pass_pts["il_mol_pct"].min())
                box_y1 = float(pass_pts["il_mol_pct"].max())
                fail_in_box_cnt = int((
                    fail_pts["peg_mol_pct"].between(box_x0 - 1e-4, box_x1 + 1e-4)
                    & fail_pts["il_mol_pct"].between(box_y0 - 1e-4, box_y1 + 1e-4)
                ).sum())
                # Exact empirical bounding box enclosing 100% of passing records (pass_pts)
                fig_surf.add_shape(
                    type="rect",
                    x0=box_x0,
                    x1=box_x1,
                    y0=box_y0,
                    y1=box_y1,
                    line=dict(color="#10b981", width=2.2, dash="dash"),
                    fillcolor="rgba(16, 185, 129, 0.08)",
                )
            else:
                box_x0, box_x1, box_y0, box_y1, fail_in_box_cnt = 1.5, 4.88, 34.1, 50.0, 0

            fig_surf.add_trace(
                go.Scatter(
                    x=fail_pts["peg_mol_pct"],
                    y=fail_pts["il_mol_pct"],
                    mode="markers",
                    name=f"实测未达标反例 (n={len(fail_pts)}, 框内重叠 {fail_in_box_cnt} 条)",
                    marker=dict(
                        size=8.5,
                        color=fail_pts["size_nm_obs"].clip(50, 180),
                        colorscale="YlOrRd",
                        cmin=50,
                        cmax=180,
                        symbol="x",
                        opacity=0.85,
                    ),
                    hovertext=(
                        "<b>实测未达标记录: " + fail_pts["record_id"] + "</b> (" + fail_pts["route"] + ")"
                        + "<br>精确配比: " + fail_pts["molar_ratio_str"]
                        + "<br>脂质: " + fail_pts["ionizable_lipid"].astype(str) + " / " + fail_pts["helper_lipid"].astype(str) + " / " + fail_pts["peg_lipid"].astype(str)
                        + "<br>混匀工艺: " + fail_pts["mixing_method_label"]
                        + "<br><b>原始实测值: Size=" + fail_pts["size_nm_obs"].round(1).astype(str) + " nm | PDI=" + fail_pts["pdi_obs"].astype(str) + " | EE=" + fail_pts["ee_pct_obs"].astype(str) + "%</b>"
                    ),
                    hoverinfo="text",
                )
            )
            fig_surf.add_trace(
                go.Scatter(
                    x=pass_pts["peg_mol_pct"],
                    y=pass_pts["il_mol_pct"],
                    mode="markers",
                    name=f"实测质控达标处方 (n={len(pass_pts)}, 包络框 PEG {box_x0:.2f}–{box_x1:.2f}%, IL {box_y0:.1f}–{box_y1:.1f}%)",
                    marker=dict(
                        size=11.5,
                        color="#10b981",
                        symbol="diamond",
                        line=dict(width=1.8, color="#ffffff"),
                    ),
                    hovertext=(
                        "<b>实测达标记录: " + pass_pts["record_id"] + "</b> (" + pass_pts["route"] + ")"
                        + "<br>精确配比: " + pass_pts["molar_ratio_str"]
                        + "<br>脂质: " + pass_pts["ionizable_lipid"].astype(str) + " / " + pass_pts["helper_lipid"].astype(str) + " / " + pass_pts["peg_lipid"].astype(str)
                        + "<br>混匀工艺: " + pass_pts["mixing_method_label"]
                        + "<br><b>原始实测值: Size=" + pass_pts["size_nm_obs"].round(1).astype(str) + " nm | PDI=" + pass_pts["pdi_obs"].astype(str) + " | EE=" + pass_pts["ee_pct_obs"].astype(str) + "%</b>"
                    ),
                    hoverinfo="text",
                )
            )
            fig_surf.update_layout(
                title=f"PEG 摩尔比 × IL 摩尔比原始实测分布与达标处方包络框 (n={len(mrna_local_pts)}，零插值)",
                xaxis_title="第 4 组分 PEG-脂质实测摩尔比 (mol%)",
                yaxis_title="第 1 组分可电离脂质 IL 实测摩尔比 (mol%)",
            )
            if focus_core_range:
                fig_surf.update_xaxes(range=[0.2, 10.5])
            apply_dark_layout(fig_surf, height=500)
            show_plotly_chart(fig_surf)
            render_interpretation(
                "<b>【图表作用（100% 原始实测点，绿色虚线框为全部达标处方的精确 <code>[min, max]</code> 实测包络框）】</b><br>"
                f"• <b>绿色虚线框定义</b>：直接取当前所有实测质控达标处方（🟢 绿色菱形，共 <b>{len(pass_pts)} 条</b>）在横纵轴上的真实最小-最大边界（<code>PEG: {box_x0:.2f}%–{box_x1:.2f}%</code>，<code>IL: {box_y0:.1f}%–{box_y1:.1f}%</code>），将全部达标绿色菱形完整包含在内（随上方筛选滑块实时重算，零主观硬编码）。<br>"
                f"• <b>为什么落在绿色包络框内只是“必要条件”而非“框内皆可选”？</b>在该包络框范围内，除了 <b>{len(pass_pts)} 条实测达标处方（🟢 绿色菱形）</b>外，还同时存在 <b>{fail_in_box_cnt} 条实测未达标反例（❌ 彩色叉号，颜色代表实测粒径 nm）</b>！<br>"
                "• <b>同在框内却失败的 4 类真实反例（鼠标悬停 ❌ 可查）</b>：① <b>混匀工艺用错</b>（<code>#862</code> 手工混合致粒径 <code>183.3 nm</code>，而同坐标微流控 <code>#863</code> 为 <code>70.0 nm</code>）；② <b>PEG 种类选错</b>（<code>#870/#874</code> 用了 C18 <code>DSPE-PEG2000</code> 致 <code>EE=60%</code> 或粒径 <code>111.2 nm</code>）；③ <b>其余两组分 <code>HL:Chol</code> 失衡</b>（<code>#978</code> 胆固醇仅 <code>19.8%</code> 致 <code>EE=41.3%, PDI=0.30</code>）；④ <b>可电离脂质结构不匹配</b>（<code>#466–#472</code> 粒径 <code>125–182 nm</code>）。"
            )
        else:
            fig_id_spk = px.bar(
                df_lnpdb_spikevax.head(14).iloc[::-1],
                x="Experiment_value",
                y="LNP_ID",
                color="HL_name",
                orientation="h",
                text="Experiment_value",
                hover_data=["IL_name", "PEG_name", "il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "publication_id"],
                title="LNPDB 局部间质给药 mRNA 相对于 SM-102 (Spikevax=1.0) 实测体内表达 Top 14",
                labels={"Experiment_value": "相对于 SM-102 标准处方的体内表达倍数", "LNP_ID": "LNPDB 记录 ID", "HL_name": "辅助磷脂 (HL)"},
            )
            fig_id_spk.update_traces(texttemplate="%{text:.2f}x", textposition="outside", cliponaxis=False)
            fig_id_spk.add_vline(x=1.0, line_dash="dash", line_color="#f59e0b", annotation_text="SM-102 基准 (1.0x)", annotation_font_color="#f59e0b")
            apply_dark_layout(fig_id_spk, height=415)
            fig_id_spk.update_layout(margin=dict(l=110, r=65, t=78, b=45))
            show_plotly_chart(fig_id_spk)
            render_interpretation(
                "<b>【图表作用】</b>展示 <code>LNPDB</code>（<code>PMID: 39502027 & 29786478</code>）在局部间质给药下，以 <code>SM-102 + DSPC (50:10:38.5:1.5) = 1.00x</code> 为内参测得的体内 mRNA 蛋白表达比值排行。<br>"
                "<b>【客观读图方式】</b>横轴为相对于 <code>SM-102 + DSPC</code> 基准处方的表达倍数（橙色虚线为 <code>1.0x</code>），颜色区分两种主流<b>辅助磷脂（Helper Lipid, HL）</b>：<br>"
                "• <code>DSPC</code>（二硬脂酰磷脂酰胆碱）：含两条饱和 C18 硬脂酸链，分子呈圆柱形，倾向形成稳定层状双分子层（增强颗粒结构刚性与稳定性，为 Spikevax/Comirnaty 标准辅助脂质）；<br>"
                "• <code>DOPE</code>（二油酰磷脂酰乙醇胺）：含两条不饱和顺式双键 C18 油酸链，分子呈圆锥形，酸化时倾向形成反六角相（<code>H<sub>II</sub></code>），可促进内体膜融合与 mRNA 胞内逃逸。<br>"
                "<b>【辅助皮下 (SC) 配方选型用法】</b>用于比较同一可电离脂质搭配 <code>DOPE</code> 或 <code>DSPC</code> 时的局部体内表达差异（如 <code>LNP_014746 SM-102 + DOPE</code> 实测 <code>1.25x</code> vs <code>LNP_014745 SM-102 + DSPC</code> 实测 <code>1.00x</code>）。"
            )

    st.markdown(f"##### 📋 表 4A：LNP_ATLAS 筛选出的实测理化达标皮下/局部注射 mRNA-LNP 配方表 (共 {len(filtered_atlas)} 条实测记录)")
    disp_cols = [
        "record_id",
        "target_type",
        "route",
        "ionizable_lipid",
        "helper_lipid",
        "peg_lipid",
        "molar_ratio_str",
        "mixing_method_label",
        "size_nm_obs",
        "pdi_obs",
        "ee_pct_obs",
        "bioactivity_profile",
        "publication_id",
    ]
    disp_df = filtered_atlas[disp_cols].rename(columns={
        "record_id": "记录编号",
        "target_type": "核酸载荷",
        "route": "给药途径",
        "ionizable_lipid": "可电离脂质 (IL)",
        "helper_lipid": "辅助脂质 (HL)",
        "peg_lipid": "PEG脂质",
        "molar_ratio_str": "摩尔比 (IL:HL:Chol:PEG)",
        "mixing_method_label": "混匀工艺",
        "size_nm_obs": "实测粒径 (nm)",
        "pdi_obs": "实测 PDI",
        "ee_pct_obs": "实测包封率 EE (%)",
        "bioactivity_profile": "原文实验结果描述",
        "publication_id": "文献 DOI",
    })
    st.dataframe(disp_df, use_container_width=True, hide_index=True)

    csv_bytes = disp_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 导出表 4A：LNP_ATLAS 理化达标 mRNA 配方表 (CSV)",
        data=csv_bytes,
        file_name="screened_atlas_sc_mrna_lnp_formulations.csv",
        mime="text/csv",
    )

    # Table 4B: LNPDB In Vivo Local Injection (IM/ID) mRNA High-Expression Candidates
    lnpdb_mrna_local = df_lnpdb_dedup[
        (df_lnpdb_dedup["Cargo"] == "mRNA")
        & (df_lnpdb_dedup["Route_of_administration"].isin(["intradermal", "intramuscular"]))
    ].sort_values("Experiment_value", ascending=False).copy()
    lnpdb_top25 = lnpdb_mrna_local.head(25)[
        ["LNP_ID", "Cargo", "Route_of_administration", "Model_type", "IL_name", "HL_name", "PEG_name", "molar_ratio_str", "Experiment_method", "Experiment_value", "publication_id"]
    ].rename(columns={
        "LNP_ID": "LNPDB 编号",
        "Cargo": "核酸载荷",
        "Route_of_administration": "给药途径",
        "Model_type": "动物模型",
        "IL_name": "可电离脂质 (IL)",
        "HL_name": "辅助脂质 (HL)",
        "PEG_name": "PEG脂质",
        "molar_ratio_str": "摩尔比 (IL:HL:Chol:PEG)",
        "Experiment_method": "实测评价指标",
        "Experiment_value": "实测体内表达值",
        "publication_id": "文献 PMID",
    })
    st.markdown(f"##### 📋 表 4B：LNPDB 动物局部注射 (IM/ID) mRNA-LNP 实测体内高表达 Top 25 配方表 (从 {len(lnpdb_mrna_local)} 条小鼠局部注射 mRNA 记录中筛出)")
    st.dataframe(lnpdb_top25, use_container_width=True, hide_index=True)
    csv_lnpdb_bytes = lnpdb_top25.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 导出表 4B：LNPDB 动物局部注射高表达 mRNA 配方表 (CSV)",
        data=csv_lnpdb_bytes,
        file_name="screened_lnpdb_local_mrna_top25.csv",
        mime="text/csv",
    )
    render_interpretation(
        "<b>【双表联动筛选用法】</b><br>"
        "• <b>表 4A（来自 <code>LNP_ATLAS</code>）</b>提供<b>实测胶体理化指标（Size、PDI、EE）与体内淋巴结/免疫原性详述</b>，例如 <code>ATLAS_863/867/871</code>（ALC-0315 : DSPC : Chol : ALC-0159/C8-Ceramide-PEG = <code>46.3 : 9.4 : 42.7 : 1.6</code>，SC 实测 70–80 nm）与 <code>ATLAS_949</code>（A2-Iso5-2DC18 : DOPE : Chol : C14-PEG2000 = <code>38.5 : 17.6 : 41.2 : 2.75</code>，SC 实测引流淋巴结富集且 CTL 杀伤 53.3%）；<br>"
        "• <b>表 4B（来自 <code>LNPDB</code>）</b>提供 <b>519 条小鼠局部注射 mRNA 实验中的最高体内蛋白表达处方</b>（涵盖 <code>50 : 10 : 38.5 : 1.5</code>、<code>35 : 16 : 46.5 : 2.5</code>、<code>40 : 30 : 28.5 : 1.5</code> 三大高频配比体系）。两表结合即可直接导出首轮皮下注射 mRNA 湿实验候选清单。"
    )
