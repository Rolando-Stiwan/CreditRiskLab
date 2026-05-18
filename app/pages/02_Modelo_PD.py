# ================================
# CreditRisk360 - PD Model Page
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import roc_curve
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

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}

section[data-testid="stSidebar"] {
    background-color: #F8FAFC !important;
}

.block-container {
    background-color: #FFFFFF !important;
    padding-top: 2rem;
}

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
.kpi-sub {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-top: 0.2rem;
}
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
    df        = pd.read_parquet(DATA_DIR / "expected_loss.parquet")
    lr_proba  = np.load(DATA_DIR / "lr_proba.npy")
    xgb_proba = np.load(DATA_DIR / "xgb_proba.npy")
    y_test    = np.load(DATA_DIR / "y_test.npy")
    metrics   = pd.read_csv(OUTPUT_DIR / "model_metrics.csv")
    return df, lr_proba, xgb_proba, y_test, metrics

df, lr_proba, xgb_proba, y_test, metrics = load_data()

LAYOUT = dict(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=30, b=40, l=10, r=10)
)

# ================================
# HEADER
# ================================

st.markdown("## PD Model — Probability of Default")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Logistic Regression baseline vs XGBoost · LendingClub 2007–2018</p>", unsafe_allow_html=True)

# ================================
# KPIs
# ================================

m_lr  = metrics[metrics["name"].str.contains("og", case=False)].iloc[0]
m_xgb = metrics[metrics["name"].str.contains("XG", case=False)].iloc[0]

c1, c2, c3, c4, c5 = st.columns(5)

kpis = [
    (c1, "PD Media Portfolio", f"{df['pd_score'].mean()*100:.1f}%",  "XGBoost · test set",    "#22D3EE"),
    (c2, "AUC · XGBoost",     f"{m_xgb['auc']:.4f}",               "ROC Area Under Curve",  "#34D399"),
    (c3, "KS Statistic",      f"{m_xgb['ks']:.4f}",                "Máx separación clases", "#3B82F6"),
    (c4, "Gini Coefficient",  f"{m_xgb['gini']:.4f}",              "2 × AUC − 1",           "#F472B6"),
    (c5, "Brier Score",       f"{m_xgb['brier']:.4f}",             "Calibración (↓ mejor)", "#FACC15"),
]

for col, label, value, sub, color in kpis:
    with col:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='color:{color};'>{value}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ================================
# ROC CURVE
# ================================

st.markdown("<div class='section-header'>Curva ROC — Comparativa de Modelos</div>", unsafe_allow_html=True)

fpr_lr,  tpr_lr,  _ = roc_curve(y_test, lr_proba)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_proba)

fig_roc = go.Figure()

fig_roc.add_trace(go.Scatter(
    x=fpr_lr.tolist(), y=tpr_lr.tolist(),
    name=f"Logística  AUC={m_lr['auc']:.4f}  KS={m_lr['ks']:.4f}",
    line=dict(color="#F472B6", width=2, dash="dash")
))
fig_roc.add_trace(go.Scatter(
    x=fpr_xgb.tolist(), y=tpr_xgb.tolist(),
    name=f"XGBoost    AUC={m_xgb['auc']:.4f}  KS={m_xgb['ks']:.4f}",
    line=dict(color="#22D3EE", width=2.5)
))
fig_roc.add_trace(go.Scatter(
    x=[0, 1], y=[0, 1],
    name="Random",
    line=dict(color="#CBD5E1", width=1, dash="dot"),
    showlegend=True
))

fig_roc.update_layout(
    **LAYOUT,
    xaxis=dict(title="False Positive Rate", gridcolor="#E2E8F0", zeroline=False),
    yaxis=dict(title="True Positive Rate",  gridcolor="#E2E8F0", zeroline=False),
    legend=dict(bgcolor="#F8FAFC", bordercolor="#E2E8F0", borderwidth=1),
    height=420
)

st.plotly_chart(fig_roc, use_container_width=True)

# ================================
# SCORE DISTRIBUTION + THRESHOLD
# ================================

st.markdown("<div class='section-header'>Distribución de Scores · Análisis de Cut-off</div>", unsafe_allow_html=True)

col_slider, col_chart = st.columns([1, 3])

with col_slider:
    threshold = st.slider(
        "Threshold de corte (PD)",
        min_value=0.05, max_value=0.60,
        value=0.20, step=0.01,
        format="%.2f"
    )

    n_total    = len(xgb_proba)
    n_approved = (xgb_proba < threshold).sum()
    n_rejected = (xgb_proba >= threshold).sum()

    tp = ((xgb_proba >= threshold) & (y_test == 1)).sum()
    fp = ((xgb_proba >= threshold) & (y_test == 0)).sum()
    fn = ((xgb_proba <  threshold) & (y_test == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

    for label, value, sub, color in [
        ("Aprobados",        f"{n_approved:,}",  f"{n_approved/n_total*100:.1f}% del portfolio", "#34D399"),
        ("Rechazados",       f"{n_rejected:,}",  f"{n_rejected/n_total*100:.1f}% del portfolio", "#F472B6"),
        ("Precision/Recall", f"{precision:.3f}", f"Recall: {recall:.3f}",                        "#FACC15"),
    ]:
        st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};margin-top:0.5rem;'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-value' style='font-size:1.4rem;color:{color};'>{value}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

with col_chart:
    fig_dist = go.Figure()

    fig_dist.add_trace(go.Histogram(
        x=xgb_proba[y_test == 0].tolist(),
        nbinsx=80, name="No Default",
        marker_color="#34D399", opacity=0.75
    ))
    fig_dist.add_trace(go.Histogram(
        x=xgb_proba[y_test == 1].tolist(),
        nbinsx=80, name="Default",
        marker_color="#F472B6", opacity=0.75
    ))
    fig_dist.add_vline(
        x=threshold,
        line_color="#FACC15", line_width=2, line_dash="dash",
        annotation_text=f"Cut-off {threshold:.2f}",
        annotation_font_color="#FACC15", annotation_font_size=12
    )

    fig_dist.update_layout(
        **LAYOUT,
        barmode="overlay",
        xaxis=dict(title="P(Default)", gridcolor="#E2E8F0"),
        yaxis=dict(title="Frecuencia", gridcolor="#E2E8F0"),
        legend=dict(bgcolor="#F8FAFC"),
        height=380
    )

    st.plotly_chart(fig_dist, use_container_width=True)

# ================================
# PD POR GRADE
# ================================

st.markdown("<div class='section-header'>PD Media por Grade · Segmentación de Riesgo</div>", unsafe_allow_html=True)

pd_grade = (
    df.groupby("grade")["pd_score"]
    .agg(["mean", "std"])
    .reset_index()
    .sort_values("grade")
)

fig_grade = go.Figure()
fig_grade.add_trace(go.Bar(
    x=pd_grade["grade"].astype(str).tolist(),
    y=(pd_grade["mean"] * 100).tolist(),
    marker_color="#3B82F6",
    error_y=dict(type="data", array=(pd_grade["std"]*100).tolist(), color="#94A3B8", thickness=1.5),
    text=[f"{v*100:.1f}%" for v in pd_grade["mean"]],
    textposition="outside",
    textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
))

fig_grade.update_layout(
    **LAYOUT,
    xaxis=dict(title="Grade", gridcolor="#E2E8F0"),
    yaxis=dict(title="PD (%)", gridcolor="#E2E8F0"),
    height=360, showlegend=False
)

st.plotly_chart(fig_grade, use_container_width=True)

# ================================
# TABLA COMPARATIVA
# ================================

st.markdown("<div class='section-header'>Métricas Comparativas — LR vs XGBoost</div>", unsafe_allow_html=True)

metrics_display = metrics.copy()
metrics_display.columns = ["Modelo", "AUC", "KS", "Gini", "Brier"]
metrics_display = metrics_display.set_index("Modelo")

def highlight_xgb(row):
    if "XG" in row.name or "xg" in row.name.lower():
        return [f"background-color: #DBEAFE; color: #1E40AF; font-weight: 600"] * len(row)
    return [""] * len(row)

st.dataframe(
    metrics_display.style
    .format("{:.4f}")
    .apply(highlight_xgb, axis=1),
    use_container_width=True
)

# ================================
# INSIGHT
# ================================

st.markdown(f"""<div class='insight-box'>
    <strong style='color:#1E40AF;'>📊 Interpretación bancaria:</strong> El XGBoost alcanza un Gini de {m_xgb['gini']:.3f},
    considerado <em>aceptable</em> en scoring crediticio retail (benchmark industria: 0.30–0.50).
    El KS de {m_xgb['ks']:.4f} indica la máxima separación entre defaults y no-defaults.
    Con threshold <strong>{threshold:.2f}</strong>, el modelo rechaza el
    <strong>{n_rejected/n_total*100:.1f}%</strong> del portfolio,
    capturando el <strong>{recall*100:.1f}%</strong> de los defaults reales.
</div>""", unsafe_allow_html=True)