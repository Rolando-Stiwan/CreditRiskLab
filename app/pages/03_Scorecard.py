# ================================
# CreditRisk360 - Scorecard Page
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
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
    train    = pd.read_parquet(DATA_DIR / "train_processed.parquet")
    test     = pd.read_parquet(DATA_DIR / "test_processed.parquet")
    summary  = pd.read_csv(OUTPUT_DIR / "scorecard_summary.csv")
    return train, test, summary

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "models" / "lr_baseline.pkl")

train, test, summary = load_data()
lr_pipeline = load_model()

FEATURES = [c for c in train.columns if c != "default"]
X_test   = test[FEATURES]
y_test   = test["default"]

lr_proba  = lr_pipeline.predict_proba(X_test)[:, 1]

def prob_to_score(prob, pdo=20, odds_ref=1, score_ref=600):
    factor = pdo / np.log(2)
    offset = score_ref - factor * np.log(odds_ref)
    odds   = (1 - prob) / np.where(prob == 0, 1e-10, prob)
    score  = offset + factor * np.log(odds)
    return np.clip(score, 300, 850).round().astype(int)

lr_scores = prob_to_score(lr_proba)

LAYOUT = dict(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=30, b=40, l=10, r=10)
)

# ================================
# HEADER
# ================================

st.markdown("## Scorecard — Escala Crediticia 300–850")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Regresión Logística · PDO=20 · Score de referencia=600 · Escala FICO</p>", unsafe_allow_html=True)

# ================================
# KPIs
# ================================

st.markdown("<div class='section-header'>Estadísticas del Score</div>", unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)

kpis = [
    (c1, "Score Mínimo",  f"{lr_scores.min()}",              "Percentil 0",      "#F472B6"),
    (c2, "Score Máximo",  f"{lr_scores.max()}",              "Percentil 100",    "#34D399"),
    (c3, "Score Mediana", f"{int(np.median(lr_scores))}",    "Percentil 50",     "#3B82F6"),
    (c4, "Score Media",   f"{lr_scores.mean():.0f}",         "Media aritmética", "#22D3EE"),
    (c5, "Score Std",     f"{lr_scores.std():.0f}",          "Desv. estándar",   "#FACC15"),
]

for col, label, value, sub, color in kpis:
    with col:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};'>{value}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ================================
# DISTRIBUCIÓN DE SCORES
# ================================

st.markdown("<div class='section-header'>Distribución de Scores por Clase</div>", unsafe_allow_html=True)

col_dist, col_cutoff = st.columns([3, 1])

with col_cutoff:
    cutoff = st.slider(
        "Umbral de aprobación",
        min_value=450, max_value=750,
        value=600, step=10,
        help="Préstamos con score mayor al umbral se consideran aprobados"
    )

    n_aprobados = (lr_scores >= cutoff).sum()
    n_rechazados = (lr_scores < cutoff).sum()
    n_total = len(lr_scores)

    st.markdown(f"""<div class='kpi-card' style='border-left-color:#34D399;margin-top:1rem;'>
        <div class='kpi-label'>Aprobados</div>
        <div class='kpi-value' style='font-size:1.3rem;color:#34D399;'>{n_aprobados:,}</div>
        <div class='kpi-sub'>{n_aprobados/n_total*100:.1f}% del portfolio</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""<div class='kpi-card' style='border-left-color:#F472B6;'>
        <div class='kpi-label'>Rechazados</div>
        <div class='kpi-value' style='font-size:1.3rem;color:#F472B6;'>{n_rechazados:,}</div>
        <div class='kpi-sub'>{n_rechazados/n_total*100:.1f}% del portfolio</div>
    </div>""", unsafe_allow_html=True)

    # Default rate entre aprobados
    mask_aprobados = lr_scores >= cutoff
    dr_aprobados   = y_test.values[mask_aprobados].mean()
    dr_rechazados  = y_test.values[~mask_aprobados].mean()

    st.markdown(f"""<div class='kpi-card' style='border-left-color:#FACC15;'>
        <div class='kpi-label'>Default Rate Aprobados</div>
        <div class='kpi-value' style='font-size:1.3rem;color:#FACC15;'>{dr_aprobados*100:.1f}%</div>
        <div class='kpi-sub'>Rechazados: {dr_rechazados*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)

with col_dist:
    fig_dist = go.Figure()

    fig_dist.add_trace(go.Histogram(
        x=lr_scores[y_test.values == 0].tolist(),
        nbinsx=60, name="No Default",
        marker_color="#34D399", opacity=0.75
    ))
    fig_dist.add_trace(go.Histogram(
        x=lr_scores[y_test.values == 1].tolist(),
        nbinsx=60, name="Default",
        marker_color="#F472B6", opacity=0.75
    ))
    fig_dist.add_vline(
        x=cutoff,
        line_color="#FACC15", line_width=2, line_dash="dash"
    )
    fig_dist.add_annotation(
        x=cutoff, y=0.95, yref="paper",
        text=f"Umbral {cutoff}",
        font=dict(color="#FACC15", size=11, family="IBM Plex Mono"),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#FACC15", borderwidth=1, borderpad=4,
        showarrow=True, arrowcolor="#FACC15", arrowhead=2, ax=40, ay=0
    )
    fig_dist.update_layout(
        **LAYOUT,
        barmode="overlay",
        xaxis=dict(title="Score", gridcolor="#E2E8F0"),
        yaxis=dict(title="Frecuencia", gridcolor="#E2E8F0"),
        legend=dict(bgcolor="#F8FAFC"),
        height=380
    )
    st.plotly_chart(fig_dist, use_container_width=True)

# ================================
# DEFAULT RATE POR TRAMO
# ================================

st.markdown("<div class='section-header'>Tasa de Default por Tramo de Score</div>", unsafe_allow_html=True)

score_df = pd.DataFrame({"score": lr_scores, "default": y_test.values})
score_df["tramo"] = pd.cut(
    score_df["score"],
    bins=[300, 450, 500, 550, 600, 650, 700, 750, 850],
    labels=["300-450","450-500","500-550","550-600",
            "600-650","650-700","700-750","750-850"]
)

default_rate_tramo = score_df.groupby("tramo", observed=True)["default"].mean() * 100
counts_tramo       = score_df.groupby("tramo", observed=True)["default"].count()

col_bar, col_tabla = st.columns([2, 1])

with col_bar:
    max_dr = default_rate_tramo.max()
    fig_dr = go.Figure()
    fig_dr.add_trace(go.Bar(
        x=default_rate_tramo.index.astype(str).tolist(),
        y=default_rate_tramo.values.tolist(),
        marker_color="#3B82F6",
        text=[f"{v:.1f}%" for v in default_rate_tramo.values],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
    ))
    fig_dr.update_layout(
        **LAYOUT,
        xaxis=dict(title="Tramo de score", gridcolor="#E2E8F0"),
        yaxis=dict(title="Default rate (%)", gridcolor="#E2E8F0",
                   range=[0, max_dr * 1.18]),
        height=360, showlegend=False
    )
    st.plotly_chart(fig_dr, use_container_width=True)

with col_tabla:
    st.markdown("<br>", unsafe_allow_html=True)
    tabla = pd.DataFrame({
        "Tramo":        default_rate_tramo.index.astype(str),
        "n":            counts_tramo.values,
        "Default (%)":  default_rate_tramo.values.round(1),
        "% Total":      (counts_tramo / counts_tramo.sum() * 100).round(1).values
    })

    def highlight_tramo(row):
        dr = row["Default (%)"]
        if dr > 40:
            return ["background-color:#FFF1F2;color:#881337"] * len(row)
        elif dr > 20:
            return ["background-color:#FEFCE8;color:#78350F"] * len(row)
        return ["background-color:#F0FDF4;color:#14532D"] * len(row)

    st.dataframe(
        tabla.style.apply(highlight_tramo, axis=1).format({"Default (%)": "{:.1f}", "% Total": "{:.1f}"}),
        use_container_width=True, hide_index=True
    )

# ================================
# COEFICIENTES
# ================================

st.markdown("<div class='section-header'>Coeficientes del Modelo — Interpretabilidad</div>", unsafe_allow_html=True)

lr_model = lr_pipeline.named_steps["lr"]
scaler   = lr_pipeline.named_steps["scaler"]

coef_df = pd.DataFrame({
    "feature":     FEATURES,
    "coef":        lr_model.coef_[0],
    "coef_scaled": lr_model.coef_[0] / scaler.scale_
}).sort_values("coef", key=abs, ascending=False).head(15)

fig_coef = go.Figure()
fig_coef.add_trace(go.Bar(
    x=coef_df["coef"].tolist(),
    y=coef_df["feature"].tolist(),
    orientation="h",
    marker_color=["#F472B6" if c > 0 else "#3B82F6" for c in coef_df["coef"]],
    opacity=0.85
))
fig_coef.add_vline(x=0, line_color="#94A3B8", line_width=1)
fig_coef.update_layout(
    **LAYOUT,
    xaxis=dict(title="Coeficiente", gridcolor="#E2E8F0"),
    yaxis=dict(gridcolor="#E2E8F0", autorange="reversed"),
    height=420, showlegend=False
)
st.plotly_chart(fig_coef, use_container_width=True)

# ================================
# INSIGHT
# ================================

tramo_max_dr  = default_rate_tramo.idxmax()
tramo_min_dr  = default_rate_tramo.idxmin()
monotonia_ok  = all(default_rate_tramo.diff().dropna() <= 0)

st.markdown(f"""<div class='insight-box'>
    <strong style='color:#1E40AF;'>📊 Interpretación bancaria:</strong>
    La scorecard convierte la PD del modelo logístico en una escala 300–850 con PDO=20
    (cada 20 puntos de score duplican las odds de no-default).
    El tramo <strong>{tramo_max_dr}</strong> presenta la mayor tasa de default ({default_rate_tramo[tramo_max_dr]:.1f}%)
    y el tramo <strong>{tramo_min_dr}</strong> la menor ({default_rate_tramo[tramo_min_dr]:.1f}%).
    {'✅ Monotonía validada — requerimiento regulatorio Basilea III IRB.' if monotonia_ok
     else '⚠️ Monotonía no perfecta — revisar tramos.'}
    Con umbral <strong>{cutoff}</strong>, el modelo aprueba el {n_aprobados/n_total*100:.1f}%
    del portfolio con una tasa de default de {dr_aprobados*100:.1f}%.
</div>""", unsafe_allow_html=True)