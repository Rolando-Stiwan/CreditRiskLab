# ================================
# CreditRisk360 - Stress Testing Page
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
.scenario-base    { border-left-color: #34D399 !important; }
.scenario-adverse { border-left-color: #FACC15 !important; }
.scenario-severe  { border-left-color: #F472B6 !important; }
</style>
""", unsafe_allow_html=True)

# ================================
# LOAD DATA
# ================================

@st.cache_data
def load_data():
    stress  = pd.read_csv(DATA_DIR / "stress_results.csv")
    metrics = pd.read_csv(DATA_DIR / "risk_metrics_mc.csv")
    return stress, metrics

stress, metrics_mc = load_data()

metrics_idx = metrics_mc.set_index("metric")["value_usd"]
EL_base     = metrics_idx["EL_analitico"]
VaR_base    = metrics_idx["VaR_99"]
CVaR_base   = metrics_idx["CVaR_99"]
row_var     = metrics_mc[metrics_mc["metric"] == "VaR_99"].iloc[0]
EAD_total   = row_var["value_usd"] / row_var["value_pct_ead"]

LAYOUT = dict(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=50, b=40, l=10, r=10)
)

SCENARIO_COLORS = {
    "base":    "#34D399",
    "adverse": "#FACC15",
    "severe":  "#F472B6"
}

# ================================
# HEADER
# ================================

st.markdown("## Stress Testing — Análisis de Escenarios de Riesgo")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Base · Adverso · Severo · Multiplicadores de PD sobre Copula Gaussiana</p>", unsafe_allow_html=True)

# ================================
# KPIs POR ESCENARIO
# ================================

st.markdown("<div class='section-header'>Métricas por Escenario</div>", unsafe_allow_html=True)

cols = st.columns(3)
scenario_labels = {
    "base":    ("Escenario Base",    "PD × 1.0 — condiciones normales",  "#34D399"),
    "adverse": ("Escenario Adverso", "PD × 1.5 — recesión moderada",     "#FACC15"),
    "severe":  ("Escenario Severo",  "PD × 2.0 — crisis sistémica",      "#F472B6"),
}

for col, (_, row) in zip(cols, stress.iterrows()):
    scenario   = row["scenario"]
    label, sub, color = scenario_labels[scenario]
    el_inc  = (row["EL"]    / EL_base  - 1) * 100
    var_inc = (row["VaR99"] / VaR_base - 1) * 100

    with col:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};font-size:1.3rem;'>${row['EL']/1e6:,.0f}M EL</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>VaR 99%</div>
            <div class='kpi-value' style='color:{color};font-size:1.3rem;'>${row['VaR99']/1e6:,.0f}M</div>
            <div class='kpi-sub'>+{var_inc:.1f}% vs base</div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>CVaR 99%</div>
            <div class='kpi-value' style='color:{color};font-size:1.3rem;'>${row['CVaR99']/1e6:,.0f}M</div>
            <div class='kpi-sub'>EL incremento: +{el_inc:.1f}%</div>
        </div>""", unsafe_allow_html=True)

# ================================
# GRÁFICA COMPARATIVA
# ================================

st.markdown("<div class='section-header'>Comparativa EL · VaR 99% · CVaR 99% por Escenario</div>", unsafe_allow_html=True)

scenarios  = stress["scenario"].tolist()
x          = np.arange(len(scenarios))
w          = 0.25

fig_bar = go.Figure()

fig_bar.add_trace(go.Bar(
    name="EL",
    x=scenarios,
    y=(stress["EL"] / 1e6).tolist(),
    marker_color="#3B82F6",
    text=[f"${v/1e6:.0f}M" for v in stress["EL"]],
    textposition="outside",
    textfont=dict(family="IBM Plex Mono", size=10, color="#0F172A")
))

fig_bar.add_trace(go.Bar(
    name="VaR 99%",
    x=scenarios,
    y=(stress["VaR99"] / 1e6).tolist(),
    marker_color="#FACC15",
    text=[f"${v/1e6:.0f}M" for v in stress["VaR99"]],
    textposition="outside",
    textfont=dict(family="IBM Plex Mono", size=10, color="#0F172A")
))

fig_bar.add_trace(go.Bar(
    name="CVaR 99%",
    x=scenarios,
    y=(stress["CVaR99"] / 1e6).tolist(),
    marker_color="#F472B6",
    text=[f"${v/1e6:.0f}M" for v in stress["CVaR99"]],
    textposition="outside",
    textfont=dict(family="IBM Plex Mono", size=10, color="#0F172A")
))

max_val = stress["CVaR99"].max()
fig_bar.update_layout(
    **LAYOUT,
    barmode="group",
    xaxis=dict(title="Escenario", gridcolor="#E2E8F0"),
    yaxis=dict(title="USD Millones", gridcolor="#E2E8F0", range=[0, max_val/1e6 * 1.18]),
    legend=dict(bgcolor="#F8FAFC", bordercolor="#E2E8F0", borderwidth=1),
    height=420
)

st.plotly_chart(fig_bar, use_container_width=True)

# ================================
# INCREMENTO RELATIVO
# ================================

st.markdown("<div class='section-header'>Incremento Relativo vs Escenario Base</div>", unsafe_allow_html=True)

base_row = stress[stress["scenario"] == "base"].iloc[0]

stress_rel = stress.copy()
stress_rel["EL_inc"]    = (stress_rel["EL"]     / base_row["EL"]     - 1) * 100
stress_rel["VaR_inc"]   = (stress_rel["VaR99"]  / base_row["VaR99"]  - 1) * 100
stress_rel["CVaR_inc"]  = (stress_rel["CVaR99"] / base_row["CVaR99"] - 1) * 100

fig_rel = go.Figure()

for metric, color, label in [
    ("EL_inc",   "#3B82F6", "EL"),
    ("VaR_inc",  "#FACC15", "VaR 99%"),
    ("CVaR_inc", "#F472B6", "CVaR 99%"),
]:
    fig_rel.add_trace(go.Scatter(
        x=stress_rel["scenario"].tolist(),
        y=stress_rel[metric].tolist(),
        mode="lines+markers",
        name=label,
        line=dict(color=color, width=2.5),
        marker=dict(size=10, color=color),
        text=[f"+{v:.1f}%" for v in stress_rel[metric]],
        textposition="top center",
        textfont=dict(family="IBM Plex Mono", size=10, color=color)
    ))

fig_rel.update_layout(
    **LAYOUT,
    xaxis=dict(title="Escenario",         gridcolor="#E2E8F0"),
    yaxis=dict(title="Incremento (%)",    gridcolor="#E2E8F0"),
    legend=dict(bgcolor="#F8FAFC", bordercolor="#E2E8F0", borderwidth=1),
    height=360
)

st.plotly_chart(fig_rel, use_container_width=True)

# ================================
# TABLA DETALLE
# ================================

st.markdown("<div class='section-header'>Detalle Numérico por Escenario</div>", unsafe_allow_html=True)

stress_display = stress.copy()
stress_display["EL ($M)"]     = (stress_display["EL"]     / 1e6).round(1)
stress_display["VaR99 ($M)"]  = (stress_display["VaR99"]  / 1e6).round(1)
stress_display["CVaR99 ($M)"] = (stress_display["CVaR99"] / 1e6).round(1)
stress_display["EL/EAD (%)"]  = (stress_display["EL"] / EAD_total * 100).round(2)
stress_display["VaR/EAD (%)"] = (stress_display["VaR99"] / EAD_total * 100).round(2)
stress_display = stress_display[["scenario","EL ($M)","VaR99 ($M)","CVaR99 ($M)","EL/EAD (%)","VaR/EAD (%)"]].copy()
stress_display.columns = ["Escenario","EL ($M)","VaR 99% ($M)","CVaR 99% ($M)","EL/EAD (%)","VaR/EAD (%)"]

def highlight_scenario(row):
    colors = {"base": "#F0FDF4", "adverse": "#FEFCE8", "severe": "#FFF0F3"}
    text   = {"base": "#14532D", "adverse": "#78350F",  "severe": "#881337"}
    s = row["Escenario"]
    return [f"background-color:{colors.get(s,'')};color:{text.get(s,'')};font-weight:600"] * len(row)

st.dataframe(
    stress_display.style.apply(highlight_scenario, axis=1),
    use_container_width=True
)

# ================================
# INSIGHT
# ================================

adv = stress[stress["scenario"] == "adverse"].iloc[0]
sev = stress[stress["scenario"] == "severe"].iloc[0]

el_adv_inc  = (adv["EL"]    / base_row["EL"]    - 1) * 100
el_sev_inc  = (sev["EL"]    / base_row["EL"]    - 1) * 100
var_sev_inc = (sev["VaR99"] / base_row["VaR99"] - 1) * 100

st.markdown(f"""<div class='insight-box'>
    <strong style='color:#1E40AF;'>📊 Interpretación bancaria:</strong>
    Bajo escenario adverse (PD×1.5), el EL escala a <strong>${adv['EL']/1e6:,.0f}M</strong>
    (+{el_adv_inc:.1f}% vs base) y el VaR 99% a <strong>${adv['VaR99']/1e6:,.0f}M</strong>.
    El escenario severe (PD×2.0) eleva el EL a <strong>${sev['EL']/1e6:,.0f}M</strong>
    (+{el_sev_inc:.1f}%) con VaR 99% de <strong>${sev['VaR99']/1e6:,.0f}M</strong>
    (+{var_sev_inc:.1f}% vs base) — nivel que exigiría recapitalización bajo Basilea III.
    La no-linealidad entre escenarios refleja el efecto de correlación sistémica de la Copula Gaussiana:
    al doblar la PD, las pérdidas de cola crecen desproporcionadamente por el factor de contagio entre grades.
</div>""", unsafe_allow_html=True)