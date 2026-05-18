# ================================
# CreditRisk360 - LGD & EAD Page
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(layout="wide")

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

# ================================
# ESTILOS
# ================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}
section[data-testid="stSidebar"] { background-color: #F8FAFC !important; }
.block-container { background-color: #FFFFFF !important; padding-top: 2rem; }

.kpi-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #22D3EE;
    border-radius: 6px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.5rem;
}
.kpi-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.7rem;
    font-weight: 600;
    color: #0F172A;
}
.kpi-sub { font-size: 0.72rem; color: #94A3B8; margin-top: 0.2rem; }
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 0.5rem;
    margin: 2rem 0 1rem 0;
}
.insight-box {
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    border-left: 4px solid #3B82F6;
    border-radius: 6px;
    padding: 1rem 1.2rem;
    font-size: 0.85rem;
    color: #1E40AF;
    margin-top: 1rem;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

# ================================
# LOAD DATA
# ================================

@st.cache_data
def load_data():
    df      = pd.read_parquet(DATA_DIR / "expected_loss.parquet")
    lgd_gt  = pd.read_csv(OUTPUT_DIR / "lgd_grade_term.csv")
    return df, lgd_gt

df, lgd_gt = load_data()

LAYOUT = dict(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=30, b=40, l=10, r=10)
)

# ================================
# HEADER
# ================================

st.markdown("## LGD & EAD — Loss Given Default · Exposure at Default")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Segmentación por grade y term · Foundation IRB approach</p>", unsafe_allow_html=True)

# ================================
# KPIs
# ================================

lgd_mean  = df["lgd_estimated"].mean()
ead_total = df["ead"].sum()
ead_mean  = df["ead"].mean()
ccf_mean  = (df["ead"] / df["funded_amnt"].replace(0, np.nan)).mean()

c1, c2, c3, c4 = st.columns(4)

kpis = [
    (c1, "LGD Media",     f"{lgd_mean*100:.1f}%",       "Portfolio completo",        "#F472B6"),
    (c2, "EAD Total",     f"${ead_total/1e6:,.0f}M",    "Exposición agregada",       "#22D3EE"),
    (c3, "EAD Media",     f"${ead_mean:,.0f}",           "Por préstamo",              "#3B82F6"),
    (c4, "CCF Medio",     f"{ccf_mean:.3f}",             "Credit Conversion Factor",  "#34D399"),
]

for col, label, value, sub, color in kpis:
    with col:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};'>{value}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ================================
# FILTRO POR GRADE
# ================================

st.markdown("<div class='section-header'>Filtros de Segmentación</div>", unsafe_allow_html=True)

grades_disponibles = sorted(df["grade"].dropna().unique().tolist())
term_disponibles   = sorted(df["term"].dropna().unique().tolist())

col_f1, col_f2 = st.columns(2)

with col_f1:
    grades_sel = st.multiselect(
        "Seleccionar Grades",
        options=grades_disponibles,
        default=grades_disponibles
    )

with col_f2:
    term_sel = st.multiselect(
        "Seleccionar Term",
        options=term_disponibles,
        default=term_disponibles
    )

df_fil = df[
    df["grade"].isin(grades_sel) &
    df["term"].isin(term_sel)
].copy()

st.markdown(f"<p style='color:#64748B;font-size:0.8rem;'>{len(df_fil):,} préstamos seleccionados · EAD filtrado: ${df_fil['ead'].sum()/1e6:,.1f}M</p>", unsafe_allow_html=True)

# ================================
# LGD DISTRIBUTION + MASS POINTS
# ================================

st.markdown("<div class='section-header'>Distribución LGD · Mass Points</div>", unsafe_allow_html=True)

col_hist, col_mass = st.columns([2, 1])

with col_hist:
    fig_lgd = go.Figure()
    fig_lgd.add_trace(go.Histogram(
        x=df_fil["lgd_estimated"].tolist(),
        nbinsx=60,
        name="LGD",
        marker_color="#F472B6",
        opacity=0.85
    ))
    fig_lgd.update_layout(
        **LAYOUT,
        xaxis=dict(title="LGD Estimado", gridcolor="#E2E8F0"),
        yaxis=dict(title="Frecuencia",   gridcolor="#E2E8F0"),
        height=340
    )
    st.plotly_chart(fig_lgd, use_container_width=True)

with col_mass:
    mass_0   = (df_fil["lgd_estimated"] == 0).mean()
    mass_mid = ((df_fil["lgd_estimated"] > 0) & (df_fil["lgd_estimated"] < 1)).mean()
    mass_1   = (df_fil["lgd_estimated"] == 1).mean()

    fig_mass = go.Figure()
    fig_mass.add_trace(go.Bar(
        x=["LGD=0", "0<LGD<1", "LGD=1"],
        y=[mass_0*100, mass_mid*100, mass_1*100],
        marker_color=["#34D399", "#FACC15", "#F472B6"],
        text=[f"{v*100:.1f}%" for v in [mass_0, mass_mid, mass_1]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
    ))
    fig_mass.update_layout(
        **LAYOUT,
        xaxis=dict(title="Región LGD", gridcolor="#E2E8F0"),
        yaxis=dict(title="%", gridcolor="#E2E8F0", range=[0, max(mass_0, mass_mid, mass_1)*100 + 15]),
        height=340, showlegend=False
)
    st.plotly_chart(fig_mass, use_container_width=True)

# ================================
# LGD POR GRADE
# ================================

st.markdown("<div class='section-header'>LGD por Grade · Comparativa</div>", unsafe_allow_html=True)

lgd_grade = (
    df_fil.groupby("grade")["lgd_estimated"]
    .agg(["mean", "std", "count"])
    .reset_index()
    .sort_values("grade")
)

fig_grade = go.Figure()
fig_grade.add_trace(go.Bar(
    x=lgd_grade["grade"].astype(str).tolist(),
    y=(lgd_grade["mean"] * 100).tolist(),
    marker_color="#F472B6",
    error_y=dict(type="data", array=(lgd_grade["std"]*100).tolist(), color="#94A3B8", thickness=1.5),
    text=[f"{v*100:.1f}%" for v in lgd_grade["mean"]],
    textposition="outside",
    textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
))
fig_grade.update_layout(
    **LAYOUT,
    xaxis=dict(title="Grade",  gridcolor="#E2E8F0"),
    yaxis=dict(title="LGD (%)", gridcolor="#E2E8F0"),
    height=340, showlegend=False
)
st.plotly_chart(fig_grade, use_container_width=True)

# ================================
# HEATMAP LGD GRADE x TERM
# ================================

st.markdown("<div class='section-header'>Heatmap LGD — Grade × Term</div>", unsafe_allow_html=True)

pivot = lgd_gt.pivot(index="grade", columns="term", values="lgd_mean")
pivot.columns = [c.strip() for c in pivot.columns]

fig_heat = go.Figure(go.Heatmap(
    z=pivot.values.tolist(),
    x=pivot.columns.tolist(),
    y=pivot.index.tolist(),
    colorscale=[
        [0.0, "#DBEAFE"],
        [0.5, "#F472B6"],
        [1.0, "#7C3AED"]
    ],
    text=[[f"{v:.3f}" for v in row] for row in pivot.values],
    texttemplate="%{text}",
    textfont=dict(family="IBM Plex Mono", size=13, color="#0F172A"),
    showscale=True,
    colorbar=dict(title="LGD", tickfont=dict(color="#0F172A"))
))

fig_heat.update_layout(
    **LAYOUT,
    xaxis=dict(title="Term",  tickfont=dict(color="#0F172A")),
    yaxis=dict(title="Grade", tickfont=dict(color="#0F172A")),
    height=340
)

st.plotly_chart(fig_heat, use_container_width=True)

# ================================
# EAD DISTRIBUTION
# ================================

st.markdown("<div class='section-header'>Distribución EAD · Exposición al Default</div>", unsafe_allow_html=True)

col_ead, col_ead_grade = st.columns(2)

with col_ead:
    fig_ead = go.Figure()
    fig_ead.add_trace(go.Histogram(
        x=df_fil["ead"].tolist(),
        nbinsx=80,
        marker_color="#22D3EE",
        opacity=0.85
    ))
    fig_ead.add_vline(
        x=df_fil["ead"].mean(),
        line_color="#FACC15", line_width=2, line_dash="dash",
        annotation_text=f"Media ${df_fil['ead'].mean():,.0f}",
        annotation_font_color="#FACC15"
    )
    fig_ead.update_layout(
        **LAYOUT,
        xaxis=dict(title="EAD ($)",    gridcolor="#E2E8F0"),
        yaxis=dict(title="Frecuencia", gridcolor="#E2E8F0"),
        height=340
    )
    st.plotly_chart(fig_ead, use_container_width=True)

with col_ead_grade:
    ead_grade = (
        df_fil.groupby("grade")["ead"]
        .agg(["mean", "sum"])
        .reset_index()
        .sort_values("grade")
    )

    fig_ead_g = go.Figure()
    fig_ead_g.add_trace(go.Bar(
        name="EAD Medio",
        x=ead_grade["grade"].astype(str).tolist(),
        y=ead_grade["mean"].tolist(),
        marker_color="#22D3EE",
        text=[f"${v:,.0f}" for v in ead_grade["mean"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=10, color="#0F172A")
    ))
    fig_ead_g.update_layout(
        **LAYOUT,
        xaxis=dict(title="Grade",    gridcolor="#E2E8F0"),
        yaxis=dict(title="EAD ($)",  gridcolor="#E2E8F0"),
        height=340, showlegend=False
    )
    st.plotly_chart(fig_ead_g, use_container_width=True)

# ================================
# INSIGHT
# ================================

lgd_max_grade = lgd_grade.loc[lgd_grade["mean"].idxmax(), "grade"]
lgd_max_val   = lgd_grade["mean"].max()

st.markdown(f"""<div class='insight-box'>
    <strong style='color:#1E40AF;'>📊 Interpretación bancaria:</strong>
    La LGD media del portfolio es <strong>{lgd_mean*100:.1f}%</strong>, consistente con
    carteras de consumo no garantizado (benchmark: 60–80%).
    El grade <strong>{lgd_max_grade}</strong> presenta la mayor severidad con LGD de
    <strong>{lgd_max_val*100:.1f}%</strong>.
    El heatmap grade×term revela que préstamos a 60 meses concentran mayor LGD en grades bajos —
    patrón esperado bajo Foundation IRB donde el plazo amplifica la severidad de pérdida.
</div>""", unsafe_allow_html=True)