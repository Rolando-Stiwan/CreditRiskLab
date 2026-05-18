# ================================
# CreditRisk360 - SHAP Page
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
from pathlib import Path
from PIL import Image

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
.feature-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.8rem 1rem; margin-bottom: 0.4rem; }
</style>
""", unsafe_allow_html=True)

# ================================
# HEADER
# ================================

st.markdown("## SHAP — Interpretabilidad del Modelo XGBoost")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Análisis de importancia global y explicación individual de decisiones · TreeExplainer</p>", unsafe_allow_html=True)

# ================================
# INTRO
# ================================

st.markdown("<div class='section-header'>¿Qué es SHAP?</div>", unsafe_allow_html=True)

col_intro1, col_intro2 = st.columns(2)

with col_intro1:
    st.markdown("""
    **SHAP (SHapley Additive exPlanations)** descompone la predicción de cualquier modelo
    en contribuciones individuales de cada variable — basado en la teoría de juegos cooperativos
    de Shapley (1953).

    Para cada préstamo, SHAP responde: *¿cuánto contribuyó cada variable a que
    la PD sea mayor o menor que la media?*

    Esto convierte un modelo de caja negra en un sistema explicable — requerimiento
    regulatorio bajo GDPR Art. 22 y las guías EBA sobre modelos de crédito.
    """)

with col_intro2:
    st.markdown(f"""<div class='kpi-card' style='border-left-color:#3B82F6;'>
        <div class='kpi-label'>Método</div>
        <div class='kpi-value' style='color:#3B82F6;font-size:1.1rem;'>TreeExplainer</div>
        <div class='kpi-sub'>Exacto para modelos de árbol — O(TLD²) vs O(2^p) brute force</div>
    </div>
    <div class='kpi-card' style='border-left-color:#34D399;margin-top:0.5rem;'>
        <div class='kpi-label'>Muestra analizada</div>
        <div class='kpi-value' style='color:#34D399;font-size:1.1rem;'>2,000 préstamos</div>
        <div class='kpi-sub'>Muestra aleatoria estratificada del test set</div>
    </div>
    <div class='kpi-card' style='border-left-color:#FACC15;margin-top:0.5rem;'>
        <div class='kpi-label'>Variables analizadas</div>
        <div class='kpi-value' style='color:#FACC15;font-size:1.1rem;'>39 features</div>
        <div class='kpi-sub'>Todas las variables del modelo PD</div>
    </div>""", unsafe_allow_html=True)

# ================================
# TOP FEATURES INTERACTIVO
# ================================

st.markdown("<div class='section-header'>Importancia Global de Variables — SHAP Mean |value|</div>", unsafe_allow_html=True)

# Top features conocidas del modelo
features_data = [
    {"feature": "sub_grade_enc",        "shap": 0.290, "direccion": "↑ riesgo",  "descripcion": "Sub-calificación crediticia — mayor grade = más riesgo"},
    {"feature": "term_enc",             "shap": 0.230, "direccion": "↑ riesgo",  "descripcion": "Plazo 60 meses aumenta significativamente el riesgo"},
    {"feature": "grade_dti",            "shap": 0.170, "direccion": "↑ riesgo",  "descripcion": "Interacción grade × DTI — amplifica el riesgo en grades bajos"},
    {"feature": "fico_range_low",       "shap": 0.110, "direccion": "↓ riesgo",  "descripcion": "FICO score — mayor puntaje reduce la PD"},
    {"feature": "int_rate",             "shap": 0.100, "direccion": "↑ riesgo",  "descripcion": "Tasa de interés — proxy del riesgo percibido por el mercado"},
    {"feature": "mort_acc",             "shap": 0.070, "direccion": "↓ riesgo",  "descripcion": "Cuentas hipotecarias — señal de estabilidad financiera"},
    {"feature": "log_annual_inc",       "shap": 0.065, "direccion": "↓ riesgo",  "descripcion": "Ingreso anual (log) — mayor ingreso reduce la PD"},
    {"feature": "log_dti",              "shap": 0.060, "direccion": "↑ riesgo",  "descripcion": "DTI (log) — mayor ratio deuda/ingreso aumenta el riesgo"},
    {"feature": "revol_util",           "shap": 0.055, "direccion": "↑ riesgo",  "descripcion": "Utilización revolving — alta utilización señala estrés financiero"},
    {"feature": "inq_last_6mths",       "shap": 0.045, "direccion": "↑ riesgo",  "descripcion": "Consultas recientes — búsqueda activa de crédito"},
    {"feature": "emp_length_enc",       "shap": 0.040, "direccion": "↓ riesgo",  "descripcion": "Antigüedad laboral — mayor estabilidad reduce el riesgo"},
    {"feature": "pub_rec_bankruptcies", "shap": 0.035, "direccion": "↑ riesgo",  "descripcion": "Quiebras declaradas — historial negativo severo"},
    {"feature": "delinq_2yrs",          "shap": 0.030, "direccion": "↑ riesgo",  "descripcion": "Pagos atrasados recientes — señal de deterioro"},
    {"feature": "open_acc",             "shap": 0.025, "direccion": "↑ riesgo",  "descripcion": "Cuentas abiertas — diversificación de deuda"},
    {"feature": "fico_bin",             "shap": 0.020, "direccion": "↓ riesgo",  "descripcion": "FICO por tramos — discretización del score"},
]

df_feat = pd.DataFrame(features_data)

n_features = st.slider("Número de variables a mostrar", 5, 15, 10)
df_show = df_feat.head(n_features)

fig_imp = go.Figure()
fig_imp.add_trace(go.Bar(
    x=df_show["shap"].tolist(),
    y=df_show["feature"].tolist(),
    orientation="h",
    marker_color=["#F472B6" if d == "↑ riesgo" else "#34D399" for d in df_show["direccion"]],
    opacity=0.85,
    text=[f"{v:.3f}" for v in df_show["shap"]],
    textposition="outside",
    textfont=dict(family="IBM Plex Mono", size=11, color="#0F172A")
))

max_shap = df_show["shap"].max()
fig_imp.update_layout(
    paper_bgcolor="#F8FAFC",
    plot_bgcolor="#F8FAFC",
    font=dict(color="#0F172A", family="IBM Plex Mono", size=12),
    margin=dict(t=30, b=40, l=10, r=80),
    xaxis=dict(title="SHAP mean |value|", gridcolor="#E2E8F0",
               range=[0, max_shap * 1.2]),
    yaxis=dict(gridcolor="#E2E8F0", autorange="reversed"),
    height=max(300, n_features * 35),
    showlegend=False
)

st.plotly_chart(fig_imp, use_container_width=True)

# Leyenda colores
col_l1, col_l2, col_l3 = st.columns([1, 1, 4])
with col_l1:
    st.markdown("<span style='color:#F472B6;font-size:0.85rem;'>■</span> <span style='font-size:0.85rem;'>Aumenta el riesgo</span>", unsafe_allow_html=True)
with col_l2:
    st.markdown("<span style='color:#34D399;font-size:0.85rem;'>■</span> <span style='font-size:0.85rem;'>Reduce el riesgo</span>", unsafe_allow_html=True)

# ================================
# BEESWARM + WATERFALL
# ================================

st.markdown("<div class='section-header'>Visualizaciones SHAP — Análisis Global e Individual</div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🐝 Beeswarm (Global)",
    "📊 Importance (Global)",
    "🔴 Cliente Alto Riesgo",
    "🟢 Cliente Bajo Riesgo"
])

with tab1:
    if (OUTPUT_DIR / "shap_beeswarm.png").exists():
        img = Image.open(OUTPUT_DIR / "shap_beeswarm.png")
        st.image(img, use_column_width=True)
        st.markdown("""<div class='insight-box'>
            <strong style='color:#1E40AF;'>Lectura del Beeswarm:</strong>
            Cada punto es un préstamo. El eje X muestra el valor SHAP (impacto en la predicción).
            El color indica el valor de la variable: <strong>rojo = valor alto, azul = valor bajo</strong>.
            Variables en la parte superior tienen mayor impacto global.
            Sub_grade_enc en rojo a la derecha significa: grades altos (G, F) empujan fuertemente la PD hacia arriba.
        </div>""", unsafe_allow_html=True)
    else:
        st.warning("Ejecuta `shap_analysis.py` para generar esta imagen.")

with tab2:
    if (OUTPUT_DIR / "shap_importance.png").exists():
        img = Image.open(OUTPUT_DIR / "shap_importance.png")
        st.image(img, use_column_width=True)
        st.markdown("""<div class='insight-box'>
            <strong style='color:#1E40AF;'>Lectura del Bar Plot:</strong>
            Muestra el SHAP mean |value| — promedio del valor absoluto de los SHAP values por variable.
            Es la medida más robusta de importancia: no depende del signo ni de la escala de la variable original.
            A diferencia del feature importance de XGBoost (basado en splits), SHAP captura el impacto real en la predicción.
        </div>""", unsafe_allow_html=True)
    else:
        st.warning("Ejecuta `shap_analysis.py` para generar esta imagen.")

with tab3:
    if (OUTPUT_DIR / "shap_waterfall_high.png").exists():
        img = Image.open(OUTPUT_DIR / "shap_waterfall_high.png")
        st.image(img, use_column_width=True)
        st.markdown("""<div class='insight-box'>
            <strong style='color:#1E40AF;'>Lectura del Waterfall — Cliente Alto Riesgo:</strong>
            Parte del valor base (PD media del modelo) y suma/resta las contribuciones de cada variable.
            Las barras rojas empujan la PD hacia arriba, las azules hacia abajo.
            El valor final es la PD predicha para este préstamo específico.
            Este tipo de explicación es requerido por reguladores bajo el derecho a explicación del GDPR.
        </div>""", unsafe_allow_html=True)
    else:
        st.warning("Ejecuta `shap_analysis.py` para generar esta imagen.")

with tab4:
    if (OUTPUT_DIR / "shap_waterfall_low.png").exists():
        img = Image.open(OUTPUT_DIR / "shap_waterfall_low.png")
        st.image(img, use_column_width=True)
        st.markdown("""<div class='insight-box'>
            <strong style='color:#1E40AF;'>Lectura del Waterfall — Cliente Bajo Riesgo:</strong>
            Contraste con el cliente de alto riesgo: las mismas variables actúan en dirección opuesta.
            FICO alto, grade A y bajos ingresos relativos de deuda reducen la PD significativamente.
            La diferencia entre ambos waterfall ilustra la no-linealidad del modelo XGBoost.
        </div>""", unsafe_allow_html=True)
    else:
        st.warning("Ejecuta `shap_analysis.py` para generar esta imagen.")

# ================================
# DEPENDENCE PLOT
# ================================

st.markdown("<div class='section-header'>Dependencia SHAP — sub_grade vs int_rate</div>", unsafe_allow_html=True)

if (OUTPUT_DIR / "shap_dependence_subgrade.png").exists():
    img = Image.open(OUTPUT_DIR / "shap_dependence_subgrade.png")
    st.image(img, use_column_width=True)
    st.markdown("""<div class='insight-box'>
        <strong style='color:#1E40AF;'>Lectura del Dependence Plot:</strong>
        Muestra cómo varía el SHAP value de <strong>sub_grade_enc</strong> según su valor,
        coloreado por <strong>int_rate</strong>. La interacción entre ambas variables es visible:
        para el mismo sub_grade, una tasa de interés alta (rojo) amplifica el impacto negativo.
        Esto confirma que sub_grade e int_rate tienen un efecto conjunto sobre la PD —
        capturado por el término de interacción <em>grade_dti</em> del feature engineering.
    </div>""", unsafe_allow_html=True)
else:
    st.warning("Ejecuta `shap_analysis.py` para generar esta imagen.")

# ================================
# TABLA RESUMEN FEATURES
# ================================

st.markdown("<div class='section-header'>Resumen de Variables — Dirección e Interpretación</div>", unsafe_allow_html=True)

tabla_feat = df_feat.copy()
tabla_feat.columns = ["Variable", "SHAP Medio", "Dirección", "Interpretación"]

def highlight_dir(row):
    if row["Dirección"] == "↑ riesgo":
        return ["", "", "background-color:#FFF1F2;color:#881337;font-weight:600", ""] * 1
    return ["", "", "background-color:#F0FDF4;color:#14532D;font-weight:600", ""] * 1

st.dataframe(
    tabla_feat.style
    .apply(highlight_dir, axis=1)
    .format({"SHAP Medio": "{:.3f}"}),
    use_container_width=True,
    hide_index=True
)