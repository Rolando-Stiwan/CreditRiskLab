import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(layout="wide")

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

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

@st.cache_data
def load_data():
    df         = pd.read_parquet(DATA_DIR / "expected_loss.parquet")
    risk_grade = pd.read_csv(DATA_DIR / "risk_by_grade.csv")
    el_vintage = pd.read_csv(DATA_DIR / "el_by_vintage.csv")
    return df, risk_grade, el_vintage

df, risk_grade, el_vintage = load_data()

LAYOUT = dict(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=30, b=40, l=10, r=10)
)

GRADE_COLORS = ["#22D3EE","#3B82F6","#34D399","#F472B6","#FACC15","#8B5CF6","#F97316"]

st.markdown("## Portfolio Overview — Resumen Ejecutivo")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Vista agregada del portfolio · LendingClub 2007–2018 · Test set (2017+)</p>", unsafe_allow_html=True)

# ================================
# KPIs
# ================================

st.markdown("<div class='section-header'>Métricas Clave del Portfolio</div>", unsafe_allow_html=True)

ead_total  = df["ead"].sum()
el_total   = df["el"].sum()
pd_media   = df["pd_score"].mean()
lgd_media  = df["lgd_estimated"].mean()
el_rate    = el_total / ead_total
n_loans    = len(df)

c1, c2, c3, c4, c5, c6 = st.columns(6)

kpis = [
    (c1, "Préstamos",    f"{n_loans:,}",                "Test set 2017+",           "#22D3EE"),
    (c2, "EAD Total",    f"${ead_total/1e6:,.0f}M",     "Exposición agregada",      "#3B82F6"),
    (c3, "EL Total",     f"${el_total/1e6:,.0f}M",      "Pérdida esperada",         "#F472B6"),
    (c4, "EL / EAD",    f"{el_rate*100:.2f}%",          "Tasa de pérdida",          "#FACC15"),
    (c5, "PD Media",     f"{pd_media*100:.2f}%",         "Prob. de default",         "#34D399"),
    (c6, "LGD Media",    f"{lgd_media*100:.1f}%",        "Severidad media",          "#8B5CF6"),
]

for col, label, value, sub, color in kpis:
    with col:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};font-size:1.3rem;'>{value}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ================================
# EL Y EAD POR GRADE
# ================================

st.markdown("<div class='section-header'>Distribución por Grade</div>", unsafe_allow_html=True)

el_grade = (
    df.groupby("grade")
    .agg(el_total=("el","sum"), ead_total=("ead","sum"),
         pd_media=("pd_score","mean"), n=("el","count"))
    .reset_index().sort_values("grade")
)
el_grade["el_rate"] = el_grade["el_total"] / el_grade["ead_total"]

col_g1, col_g2 = st.columns(2)

with col_g1:
    max_el = el_grade["el_total"].max()
    fig_el = go.Figure()
    fig_el.add_trace(go.Bar(
        x=el_grade["grade"].astype(str).tolist(),
        y=el_grade["el_total"].tolist(),
        marker_color=GRADE_COLORS[:len(el_grade)],
        text=[f"${v/1e6:.1f}M" for v in el_grade["el_total"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
    ))
    fig_el.update_layout(
        **LAYOUT,
        xaxis=dict(title="Grade", gridcolor="#E2E8F0"),
        yaxis=dict(title="EL Total ($)", gridcolor="#E2E8F0", range=[0, max_el*1.18]),
        height=340, showlegend=False
    )
    st.plotly_chart(fig_el, use_container_width=True)

with col_g2:
    fig_pd = go.Figure()
    fig_pd.add_trace(go.Bar(
        x=el_grade["grade"].astype(str).tolist(),
        y=(el_grade["pd_media"]*100).tolist(),
        marker_color="#3B82F6",
        text=[f"{v*100:.1f}%" for v in el_grade["pd_media"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
    ))
    fig_pd.update_layout(
        **LAYOUT,
        xaxis=dict(title="Grade", gridcolor="#E2E8F0"),
        yaxis=dict(title="PD Media (%)", gridcolor="#E2E8F0",
                   range=[0, el_grade["pd_media"].max()*100*1.18]),
        height=340, showlegend=False
    )
    st.plotly_chart(fig_pd, use_container_width=True)

# ================================
# DISTRIBUCIÓN EL + VINTAGE
# ================================

st.markdown("<div class='section-header'>Distribución EL y Análisis Vintage</div>", unsafe_allow_html=True)

col_h, col_v = st.columns(2)

with col_h:
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=df["el"].tolist(),
        nbinsx=80,
        marker_color="#22D3EE",
        opacity=0.85
    ))
    fig_hist.add_vline(
        x=df["el"].mean(),
        line_color="#F472B6", line_width=2, line_dash="dash"
    )
    fig_hist.add_annotation(
        x=df["el"].mean(), y=0.95, yref="paper",
        text=f"Media ${df['el'].mean():,.0f}",
        font=dict(color="#F472B6", size=11, family="IBM Plex Mono"),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#F472B6", borderwidth=1, borderpad=4,
        showarrow=True, arrowcolor="#F472B6", arrowhead=2, ax=50, ay=0
    )
    fig_hist.update_layout(
        **LAYOUT,
        xaxis=dict(title="Expected Loss ($)", gridcolor="#E2E8F0"),
        yaxis=dict(title="Frecuencia",        gridcolor="#E2E8F0"),
        height=340, showlegend=False
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_v:
    max_vint = el_vintage["el_total"].max()
    fig_vint = go.Figure()
    fig_vint.add_trace(go.Bar(
        x=el_vintage["vintage"].astype(str).tolist(),
        y=el_vintage["el_total"].tolist(),
        marker_color="#F472B6",
        text=[f"${v/1e6:.1f}M" for v in el_vintage["el_total"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=10, color="#0F172A")
    ))
    fig_vint.update_layout(
        **LAYOUT,
        xaxis=dict(title="Año de emisión", gridcolor="#E2E8F0"),
        yaxis=dict(title="EL Total ($)",   gridcolor="#E2E8F0",
                   range=[0, max_vint*1.18]),
        height=340, showlegend=False
    )
    st.plotly_chart(fig_vint, use_container_width=True)

# ================================
# MUESTRA CARTERA
# ================================

st.markdown("<div class='section-header'>Muestra del Portfolio</div>", unsafe_allow_html=True)

cols_show = ["grade","term","fico_range_low","int_rate","funded_amnt",
             "pd_score","lgd_estimated","ead","el","loan_status"]
cols_show = [c for c in cols_show if c in df.columns]

st.dataframe(
    df[cols_show].head(100).rename(columns={
        "grade":          "Grade",
        "term":           "Plazo",
        "fico_range_low": "FICO",
        "int_rate":       "Tasa (%)",
        "funded_amnt":    "Monto ($)",
        "pd_score":       "PD",
        "lgd_estimated":  "LGD",
        "ead":            "EAD ($)",
        "el":             "EL ($)",
        "loan_status":    "Estado"
    }).style.format({
        "PD":       "{:.3f}",
        "LGD":      "{:.3f}",
        "EAD ($)":  "${:,.0f}",
        "EL ($)":   "${:,.0f}",
        "Tasa (%)": "{:.1f}",
        "Monto ($)":"${:,.0f}",
    }),
    use_container_width=True
)

# ================================
# INSIGHT
# ================================

grade_max = el_grade.loc[el_grade["el_total"].idxmax(), "grade"]

st.markdown(f"""<div class='insight-box'>
    <strong style='color:#1E40AF;'>📊 Resumen ejecutivo:</strong>
    El portfolio de test contiene <strong>{n_loans:,}</strong> préstamos con una exposición total de
    <strong>${ead_total/1e6:,.0f}M</strong>. La pérdida esperada agregada es
    <strong>${el_total/1e6:,.0f}M</strong> ({el_rate*100:.2f}% del EAD),
    con PD media de {pd_media*100:.2f}% y LGD media de {lgd_media*100:.1f}%.
    El grade <strong>{grade_max}</strong> concentra el mayor volumen de pérdida esperada
    por su combinación de volumen y riesgo crediticio.
</div>""", unsafe_allow_html=True)