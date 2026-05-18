# ================================
# CreditRisk360 - Monte Carlo VaR Page
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import norm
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
    metrics = pd.read_csv(DATA_DIR / "risk_metrics_mc.csv")
    metrics_idx = metrics.set_index("metric")["value_usd"]
    stress  = pd.read_csv(DATA_DIR / "stress_results.csv")
    return metrics_idx, stress

metrics, stress = load_data()

EL_analitico  = metrics["EL_analitico"]
EL_simulado   = metrics["EL_simulado"]
VaR_99        = metrics["VaR_99"]
VaR_999       = metrics["VaR_999"]
CVaR_99       = metrics["CVaR_99"]
Capital_econ  = metrics["Capital_Economico"]
EAD_total     = VaR_99 / metrics.get("VaR_99", VaR_99)

# Reconstruir EAD desde pct
metrics_full  = pd.read_csv(DATA_DIR / "risk_metrics_mc.csv")
row_var       = metrics_full[metrics_full["metric"] == "VaR_99"].iloc[0]
EAD_total     = row_var["value_usd"] / row_var["value_pct_ead"]

LAYOUT = dict(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=30, b=40, l=10, r=10)
)

# ================================
# HEADER
# ================================

st.markdown("## Monte Carlo Risk — VaR · CVaR · Capital Económico")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>100,000 simulaciones · Copula Gaussiana · Correlaciones por grade</p>", unsafe_allow_html=True)

# ================================
# KPIs
# ================================

c1, c2, c3, c4, c5 = st.columns(5)

kpis = [
    (c1, "EL Analítico",      f"${EL_analitico/1e6:,.0f}M",  "PD × LGD × EAD",         "#3B82F6"),
    (c2, "EL Simulado",       f"${EL_simulado/1e6:,.0f}M",   "Media 100k simulaciones", "#34D399"),
    (c3, "VaR 99%",           f"${VaR_99/1e6:,.0f}M",        "Percentil 99",            "#FACC15"),
    (c4, "CVaR 99%",          f"${CVaR_99/1e6:,.0f}M",       "Expected Shortfall",      "#F472B6"),
    (c5, "Capital Económico", f"${Capital_econ/1e6:,.0f}M",  "VaR99 − EL analítico",    "#22D3EE"),
]

for col, label, value, sub, color in kpis:
    with col:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};'>{value}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ================================
# DISTRIBUCIÓN SINTÉTICA INTERACTIVA
# ================================

st.markdown("<div class='section-header'>Distribución de Pérdidas · Análisis de Cola</div>", unsafe_allow_html=True)

col_ctrl, col_dist = st.columns([1, 3])

with col_ctrl:
    st.markdown("**Parámetros de visualización**")

    show_var99  = st.checkbox("Mostrar VaR 99%",    value=True)
    show_var999 = st.checkbox("Mostrar VaR 99.9%",  value=True)
    show_cvar   = st.checkbox("Mostrar CVaR 99%",   value=True)
    show_el     = st.checkbox("Mostrar EL",         value=True)
    show_capital= st.checkbox("Mostrar Capital Ec.", value=False)

    st.divider()

    # Ratios clave
    ul = VaR_99 - EL_simulado
    diversification = 1 - (Capital_econ / EAD_total)

    st.markdown(f"""<div class='kpi-card' style='border-left-color:#FACC15;margin-top:0.5rem;'>
        <div class='kpi-label'>UL (Unexpected Loss)</div>
        <div class='kpi-value' style='font-size:1.2rem;color:#FACC15;'>${ul/1e6:,.0f}M</div>
        <div class='kpi-sub'>VaR99 − EL simulado</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""<div class='kpi-card' style='border-left-color:#34D399;'>
        <div class='kpi-label'>Capital / EAD</div>
        <div class='kpi-value' style='font-size:1.2rem;color:#34D399;'>{Capital_econ/EAD_total*100:.2f}%</div>
        <div class='kpi-sub'>Capital ratio</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""<div class='kpi-card' style='border-left-color:#F472B6;'>
        <div class='kpi-label'>CVaR / VaR ratio</div>
        <div class='kpi-value' style='font-size:1.2rem;color:#F472B6;'>{CVaR_99/VaR_99:.4f}</div>
        <div class='kpi-sub'>Concentración de cola</div>
    </div>""", unsafe_allow_html=True)

with col_dist:
    # Reconstruir distribución sintética desde métricas
    # Usamos distribución normal sesgada calibrada a los percentiles conocidos
    np.random.seed(42)
    mu    = EL_simulado
    sigma = (VaR_99 - EL_simulado) / norm.ppf(0.99)
    skew  = 2.5

    n_points = 100_000
    z = np.random.randn(n_points)
    z_skewed = z + skew * (z**2 - 1) / 6
    losses = mu + sigma * z_skewed
    losses = losses[losses > 0]

    # Escalar para que el percentil 99 coincida con VaR_99 real
    scale = VaR_99 / np.percentile(losses, 99)
    losses = losses * scale

    fig_dist = go.Figure()

    fig_dist.add_trace(go.Histogram(
        x=(losses / 1e6).tolist(),
        nbinsx=150,
        marker_color="#3B82F6",
        opacity=0.75,
        name="Distribución pérdidas"
    ))

    lines = []
    if show_el:
        lines.append((EL_analitico, "#34D399", "solid", f"EL ${EL_analitico/1e6:.0f}M"))
    if show_var99:
        lines.append((VaR_99,  "#FACC15", "dash",  f"VaR 99% ${VaR_99/1e6:.0f}M"))
    if show_var999:
        lines.append((VaR_999, "#F97316", "dot",   f"VaR 99.9% ${VaR_999/1e6:.0f}M"))
    if show_cvar:
        lines.append((CVaR_99, "#F472B6", "dashdot", f"CVaR 99% ${CVaR_99/1e6:.0f}M"))
    if show_capital:
        lines.append((EL_analitico + Capital_econ, "#22D3EE", "dash", f"EL+Capital ${(EL_analitico+Capital_econ)/1e6:.0f}M"))

    y_positions = [0.95, 0.80, 0.65, 0.50, 0.35]

    for i, (val, color, dash, label) in enumerate(lines):
        fig_dist.add_vline(
            x=val/1e6,
            line_color=color, line_width=2, line_dash=dash
        )
        fig_dist.add_annotation(
            x=val/1e6,
            y=y_positions[i],
            yref="paper",
            text=label,
            showarrow=True,
            arrowhead=2,
            arrowcolor=color,
            arrowwidth=1,
            ax=45,
            ay=0,
            font=dict(color=color, size=11, family="IBM Plex Mono"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=color,
            borderwidth=1,
            borderpad=4
        )

    fig_dist.update_layout(
        **LAYOUT,
        xaxis=dict(title="Pérdida del Portfolio ($M)", gridcolor="#E2E8F0"),
        yaxis=dict(title="Frecuencia",                 gridcolor="#E2E8F0"),
        legend=dict(bgcolor="#F8FAFC"),
        height=420, showlegend=False
    )

    st.plotly_chart(fig_dist, use_container_width=True)

# ================================
# TABLA DE MÉTRICAS COMPLETA
# ================================

st.markdown("<div class='section-header'>Resumen de Métricas de Riesgo</div>", unsafe_allow_html=True)

metrics_full = pd.read_csv(DATA_DIR / "risk_metrics_mc.csv")
metrics_full["value_usd_M"] = (metrics_full["value_usd"] / 1e6).round(2)
metrics_full["value_pct_ead"] = (metrics_full["value_pct_ead"] * 100).round(4)
metrics_display = metrics_full[["metric", "value_usd_M", "value_pct_ead"]].copy()
metrics_display.columns = ["Métrica", "Valor (USD M)", "% EAD"]

def highlight_var(row):
    if "VaR" in row["Métrica"] or "CVaR" in row["Métrica"]:
        return ["background-color:#FEF9C3; color:#78350F; font-weight:600"] * len(row)
    if "Capital" in row["Métrica"]:
        return ["background-color:#DBEAFE; color:#1E40AF; font-weight:600"] * len(row)
    return [""] * len(row)

st.dataframe(
    metrics_display.style.apply(highlight_var, axis=1).format({"Valor (USD M)": "{:.2f}", "% EAD": "{:.4f}"}),
    use_container_width=True
)

# ================================
# INSIGHT
# ================================

var_el_ratio = VaR_99 / EL_analitico
cvar_var_ratio = CVaR_99 / VaR_99

st.markdown(f"""<div class='insight-box'>
    <strong style='color:#1E40AF;'>📊 Interpretación bancaria:</strong>
    El VaR 99% de <strong>${VaR_99/1e6:,.0f}M</strong> representa {VaR_99/EAD_total*100:.1f}% del EAD total —
    el portfolio necesita reservar ese capital para cubrir pérdidas en el peor 1% de escenarios.
    El Capital Económico de <strong>${Capital_econ/1e6:,.0f}M</strong> ({Capital_econ/EAD_total*100:.2f}% del EAD)
    es la diferencia entre VaR y pérdida esperada, representando el buffer real de capital no anticipado.
    El ratio CVaR/VaR de <strong>{cvar_var_ratio:.4f}</strong> indica baja concentración de cola —
    los escenarios más adversos no se alejan significativamente del VaR 99%.
</div>""", unsafe_allow_html=True)