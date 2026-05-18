# ================================
# CreditRisk360 - Expected Loss Page
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(layout="wide")

BASE_DIR   = Path(__file__).resolve().parents[2]
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

# ================================
# ESTILOS
# ================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans', sans-serif; background-color: #FFFFFF !important; color: #0F172A !important; }
section[data-testid="stSidebar"] { background-color: #F8FAFC !important; }
.block-container { background-color: #FFFFFF !important; padding-top: 2rem; }
.kpi-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-left: 4px solid #22D3EE; border-radius: 6px; padding: 1.2rem 1.5rem; margin-bottom: 0.5rem; }
.kpi-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 0.3rem; }
.kpi-value { font-family: 'IBM Plex Mono', monospace; font-size: 1.7rem; font-weight: 600; color: #0F172A; }
.kpi-sub { font-size: 0.72rem; color: #94A3B8; margin-top: 0.2rem; }
.section-header { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.15em; border-bottom: 1px solid #E2E8F0; padding-bottom: 0.5rem; margin: 2rem 0 1rem 0; }
.insight-box { background: #F0F9FF; border: 1px solid #BAE6FD; border-left: 4px solid #3B82F6; border-radius: 6px; padding: 1rem 1.2rem; font-size: 0.85rem; color: #1E40AF; margin-top: 1rem; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)

# ================================
# LOAD DATA
# ================================

@st.cache_data
def load_data():
    df         = pd.read_parquet(DATA_DIR / "expected_loss.parquet")
    el_vintage = pd.read_csv(DATA_DIR / "el_by_vintage.csv")
    return df, el_vintage

df, el_vintage = load_data()

LAYOUT = dict(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=50, b=40, l=10, r=10)
)

GRADE_COLORS = ["#22D3EE","#3B82F6","#34D399","#F472B6","#FACC15","#8B5CF6","#F97316"]

# ================================
# HEADER
# ================================

st.markdown("## Expected Loss — EL = PD × LGD × EAD")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Pérdida esperada agregada · Segmentación por grade y vintage</p>", unsafe_allow_html=True)

# ================================
# KPIs
# ================================

el_total   = df["el"].sum()
ead_total  = df["ead"].sum()
el_rate    = el_total / ead_total
pd_media   = df["pd_score"].mean()
lgd_media  = df["lgd_estimated"].mean()

c1, c2, c3, c4, c5 = st.columns(5)

kpis = [
    (c1, "EL Total",    f"${el_total/1e6:,.0f}M",   "Pérdida esperada agregada", "#F472B6"),
    (c2, "EL / EAD",   f"{el_rate*100:.2f}%",       "Tasa de pérdida esperada",  "#FACC15"),
    (c3, "EAD Total",  f"${ead_total/1e6:,.0f}M",   "Exposición total",          "#22D3EE"),
    (c4, "PD Media",   f"{pd_media*100:.2f}%",       "Probabilidad de default",   "#3B82F6"),
    (c5, "LGD Media",  f"{lgd_media*100:.1f}%",      "Severidad media",           "#34D399"),
]

for col, label, value, sub, color in kpis:
    with col:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};'>{value}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ================================
# FILTRO GRADE
# ================================

st.markdown("<div class='section-header'>Filtros</div>", unsafe_allow_html=True)

grades_disp = sorted(df["grade"].dropna().unique().tolist())
grades_sel  = st.multiselect("Seleccionar Grades", options=grades_disp, default=grades_disp)

df_fil = df[df["grade"].isin(grades_sel)].copy()

# ================================
# DESGLOSE PD × LGD × EAD POR GRADE
# ================================

st.markdown("<div class='section-header'>Desglose EL = PD × LGD × EAD por Grade</div>", unsafe_allow_html=True)

el_grade = (
    df_fil.groupby("grade")
    .agg(pd_media=("pd_score","mean"), lgd_media=("lgd_estimated","mean"),
         ead_media=("ead","mean"), el_total=("el","sum"), n=("el","count"))
    .reset_index().sort_values("grade")
)
el_grade["el_rate"] = el_grade["pd_media"] * el_grade["lgd_media"]

col_decomp, col_bar = st.columns(2)

with col_decomp:
    fig_decomp = go.Figure()

    fig_decomp.add_trace(go.Bar(
        name="PD Media",
        x=el_grade["grade"].astype(str).tolist(),
        y=(el_grade["pd_media"] * 100).tolist(),
        marker_color="#3B82F6",
        text=[f"{v*100:.1f}%" for v in el_grade["pd_media"]],
        textposition="inside",
        textfont=dict(size=10, color="#FFFFFF")
    ))
    fig_decomp.add_trace(go.Scatter(
        name="EL Rate",
        x=el_grade["grade"].astype(str).tolist(),
        y=(el_grade["el_rate"] * 100).tolist(),
        mode="lines+markers",
        line=dict(color="#FACC15", width=2.5),
        marker=dict(size=8, color="#FACC15"),
        yaxis="y2"
    ))

    fig_decomp.update_layout(
        **LAYOUT,
        xaxis=dict(title="Grade", gridcolor="#E2E8F0"),
        yaxis=dict(title="PD (%)", gridcolor="#E2E8F0"),
        yaxis2=dict(title="EL Rate (%)", overlaying="y", side="right",
                    gridcolor="#E2E8F0", showgrid=False),
        legend=dict(bgcolor="#F8FAFC", bordercolor="#E2E8F0", borderwidth=1),
        height=360, barmode="group"
    )
    st.plotly_chart(fig_decomp, use_container_width=True)

with col_bar:
    fig_el = go.Figure()
    fig_el.add_trace(go.Bar(
        x=el_grade["grade"].astype(str).tolist(),
        y=el_grade["el_total"].tolist(),
        marker_color=GRADE_COLORS[:len(el_grade)],
        text=[f"${v/1e6:.1f}M" for v in el_grade["el_total"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
    ))
    max_el = el_grade["el_total"].max()
    fig_el.update_layout(
        **LAYOUT,
        xaxis=dict(title="Grade", gridcolor="#E2E8F0"),
        yaxis=dict(title="EL Total ($)", gridcolor="#E2E8F0", range=[0, max_el * 1.18]),
        height=360, showlegend=False
    )
    st.plotly_chart(fig_el, use_container_width=True)

# ================================
# SCATTER PD vs EL
# ================================

st.markdown("<div class='section-header'>PD vs Expected Loss · Dispersión por Grade</div>", unsafe_allow_html=True)

sample = df_fil.sample(min(5000, len(df_fil)), random_state=42)

fig_scatter = go.Figure()
for i, grade in enumerate(sorted(grades_sel)):
    mask = sample["grade"] == grade
    fig_scatter.add_trace(go.Scatter(
        x=sample.loc[mask, "pd_score"].tolist(),
        y=sample.loc[mask, "el"].tolist(),
        mode="markers",
        name=f"Grade {grade}",
        marker=dict(color=GRADE_COLORS[i % len(GRADE_COLORS)], opacity=0.5, size=4)
    ))

fig_scatter.update_layout(
    **LAYOUT,
    xaxis=dict(title="PD Score", gridcolor="#E2E8F0"),
    yaxis=dict(title="Expected Loss ($)", gridcolor="#E2E8F0"),
    legend=dict(bgcolor="#F8FAFC", bordercolor="#E2E8F0", borderwidth=1),
    height=400
)
st.plotly_chart(fig_scatter, use_container_width=True)

# ================================
# VINTAGE ANALYSIS
# ================================

st.markdown("<div class='section-header'>Análisis Vintage · EL Total por Año de Emisión</div>", unsafe_allow_html=True)

col_vint, col_pd_vint = st.columns(2)

with col_vint:
    fig_vint = go.Figure()
    fig_vint.add_trace(go.Bar(
        x=el_vintage["vintage"].astype(str).tolist(),
        y=el_vintage["el_total"].tolist(),
        marker_color="#22D3EE",
        text=[f"${v/1e6:.1f}M" for v in el_vintage["el_total"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=10, color="#0F172A")
    ))
    max_vint = el_vintage["el_total"].max()
    fig_vint.update_layout(
        **LAYOUT,
        xaxis=dict(title="Vintage (año emisión)", gridcolor="#E2E8F0"),
        yaxis=dict(title="EL Total ($)", gridcolor="#E2E8F0", range=[0, max_vint * 1.18]),
        height=340, showlegend=False
    )
    st.plotly_chart(fig_vint, use_container_width=True)

with col_pd_vint:
    fig_pd_vint = go.Figure()
    fig_pd_vint.add_trace(go.Scatter(
        x=el_vintage["vintage"].astype(str).tolist(),
        y=(el_vintage["pd_media"] * 100).tolist(),
        mode="lines+markers",
        line=dict(color="#F472B6", width=2.5),
        marker=dict(size=8, color="#F472B6"),
        fill="tozeroy",
        fillcolor="rgba(244,114,182,0.1)"
    ))
    max_pd = (el_vintage["pd_media"] * 100).max()
    fig_pd_vint.update_layout(
        **LAYOUT,
        xaxis=dict(title="Vintage (año emisión)", gridcolor="#E2E8F0"),
        yaxis=dict(title="PD Media (%)", gridcolor="#E2E8F0", range=[0, max_pd * 1.18]),
        height=340, showlegend=False
    )
    st.plotly_chart(fig_pd_vint, use_container_width=True)

# ================================
# INSIGHT
# ================================

grade_max_el  = el_grade.loc[el_grade["el_total"].idxmax(), "grade"]
grade_max_val = el_grade["el_total"].max()
grade_max_rate = el_grade.loc[el_grade["el_rate"].idxmax(), "grade"]

st.markdown(f"""<div class='insight-box'>
    <strong style='color:#1E40AF;'>📊 Interpretación bancaria:</strong>
    La pérdida esperada total del portfolio es <strong>${el_total/1e6:,.0f}M</strong>,
    representando el <strong>{el_rate*100:.2f}%</strong> del EAD.
    El grade <strong>{grade_max_el}</strong> concentra el mayor EL absoluto (${grade_max_val/1e6:.1f}M)
    mientras que <strong>{grade_max_rate}</strong> presenta la mayor tasa EL=PD×LGD.
    El análisis vintage revela el deterioro de la calidad crediticia en las cosechas recientes —
    patrón típico del ciclo crediticio pre-2008 en carteras de consumo.
</div>""", unsafe_allow_html=True)