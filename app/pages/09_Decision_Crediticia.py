# ================================
# CreditRisk360 - Loan Decisioning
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
MODEL_DIR  = BASE_DIR / "models"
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
.decision-approved { background: #F0FDF4; border: 2px solid #34D399; border-radius: 8px; padding: 1.5rem; text-align: center; }
.decision-review   { background: #FEFCE8; border: 2px solid #FACC15; border-radius: 8px; padding: 1.5rem; text-align: center; }
.decision-rejected { background: #FFF1F2; border: 2px solid #F472B6; border-radius: 8px; padding: 1.5rem; text-align: center; }
.insight-box { background: #F0F9FF; border: 1px solid #BAE6FD; border-left: 4px solid #3B82F6; border-radius: 6px; padding: 1rem 1.2rem; font-size: 0.85rem; color: #1E40AF; margin-top: 1rem; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)

# ================================
# LOAD MODEL + DATA
# ================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "xgb_creditrisk_calibrated.pkl")

@st.cache_data
def load_reference():
    train    = pd.read_parquet(DATA_DIR / "train_processed.parquet")
    lgd_table = pd.read_csv(OUTPUT_DIR / "lgd_grade_term.csv")
    return train, lgd_table

model     = load_model()
train, lgd_table = load_reference()

FEATURES = [c for c in train.columns if c != "default"]

# ================================
# HEADER
# ================================

st.markdown("## Loan Decisioning — Motor de Decisión Crediticia")
st.markdown("<p style='color:#64748B;font-size:0.9rem;margin-top:-0.5rem;'>Evaluación individual · PD · LGD · EAD · Expected Loss · Decisión</p>", unsafe_allow_html=True)

# ================================
# FORMULARIO
# ================================

st.markdown("<div class='section-header'>Datos del Solicitante</div>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Perfil crediticio**")
    fico = st.slider("Puntaje FICO", 580, 850, 700,
        help="Puntaje de crédito del solicitante. Mayor puntaje = menor riesgo. Rango: 300–850.")
    grade = st.selectbox("Calificación de riesgo (Grade)",
        ["A","B","C","D","E","F","G"],
        help="Calificación asignada por la plataforma. A = menor riesgo, G = mayor riesgo.")
    sub_grade = st.selectbox("Sub-calificación (Sub-grade)",
        [f"{grade}{n}" for n in range(1,6)],
        help="Subdivisión dentro del grade. A1 es el más seguro, G5 el más riesgoso.")
    int_rate = st.slider("Tasa de interés (%)", 5.0, 30.0, 12.0, step=0.5,
        help="Tasa de interés anual del préstamo.")

with col2:
    st.markdown("**Perfil financiero**")
    loan_amnt = st.number_input("Monto solicitado ($)", 1000, 40000, 10000, step=500,
        help="Cantidad de dinero que solicita el cliente.")
    term = st.selectbox("Plazo del préstamo",
        ["36 meses", "60 meses"],
        help="Duración del préstamo en meses.")
    annual_inc = st.number_input("Ingreso anual ($)", 10000, 500000, 60000, step=5000,
        help="Ingreso anual declarado por el solicitante.")
    dti = st.slider("Ratio deuda / ingreso — DTI (%)", 0.0, 50.0, 15.0, step=0.5,
        help="Porcentaje del ingreso mensual destinado a pagar deudas. DTI alto = mayor riesgo de impago. Recomendable: por debajo del 35%.")

with col3:
    st.markdown("**Historial crediticio**")

    emp_map = {
        "Menos de 1 año": "< 1 year",
        "1 año": "1 year", "2 años": "2 years", "3 años": "3 years",
        "4 años": "4 years", "5 años": "5 years", "6 años": "6 years",
        "7 años": "7 years", "8 años": "8 years", "9 años": "9 years",
        "10 años o más": "10+ years"
    }
    emp_label = st.selectbox("Antigüedad laboral", list(emp_map.keys()),
        help="Años trabajando en el empleo actual.")
    emp_length = emp_map[emp_label]

    home_map = {
        "Alquiler": "RENT",
        "Propietario": "OWN",
        "Hipoteca": "MORTGAGE",
        "Otro": "OTHER"
    }
    home_label = st.selectbox("Situación de vivienda", list(home_map.keys()),
        help="Tipo de vivienda del solicitante.")
    home_ownership = home_map[home_label]

    purpose_map = {
        "Consolidación de deudas":     "debt_consolidation",
        "Tarjeta de crédito":          "credit_card",
        "Mejoras del hogar":           "home_improvement",
        "Otro":                        "other",
        "Compra importante":           "major_purchase",
        "Gastos médicos":              "medical",
        "Pequeño negocio":             "small_business",
        "Vehículo":                    "car",
        "Vacaciones":                  "vacation",
        "Mudanza":                     "moving",
        "Vivienda":                    "house",
        "Boda":                        "wedding",
        "Educación":                   "educational",
        "Energía renovable":           "renewable_energy"
    }
    purpose_label = st.selectbox("Propósito del préstamo", list(purpose_map.keys()),
        help="Motivo declarado por el solicitante para solicitar el préstamo.")
    purpose = purpose_map[purpose_label]

    verif_map = {
        "No verificado":        "Not Verified",
        "Verificado":           "Verified",
        "Fuente verificada":    "Source Verified"
    }
    verif_label = st.selectbox("Estado de verificación de ingresos", list(verif_map.keys()),
        help="Indica si la plataforma verificó los ingresos del solicitante.")
    verification_status = verif_map[verif_label]

    revol_util = st.slider("Utilización de crédito revolving (%)", 0.0, 100.0, 50.0,
        help="Porcentaje del límite de crédito rotativo que está siendo utilizado. Alto uso indica mayor dependencia del crédito.")
    delinq_2yrs = st.number_input("Pagos atrasados en los últimos 2 años", 0, 20, 0,
        help="Número de veces que el solicitante tuvo pagos vencidos en los últimos 2 años.")
    inq_last_6mths = st.number_input("Consultas de crédito en los últimos 6 meses", 0, 10, 1,
        help="Número de veces que entidades financieras consultaron el historial crediticio. Muchas consultas pueden indicar necesidad urgente de crédito.")
    pub_rec = st.number_input("Registros públicos negativos", 0, 10, 0,
        help="Número de registros públicos negativos como embargos o juicios.")
    mort_acc = st.number_input("Cuentas hipotecarias", 0, 20, 0,
        help="Número de préstamos hipotecarios activos o cerrados.")
    pub_rec_bankruptcies = st.number_input("Quiebras declaradas", 0, 5, 0,
        help="Número de declaraciones de quiebra en el historial del solicitante.")
    open_acc = st.number_input("Cuentas de crédito abiertas", 1, 50, 8,
        help="Número total de líneas de crédito activas del solicitante.")
    mths_since_last_delinq = st.number_input(
        "Meses desde el último pago atrasado (0 = nunca tuvo)", 0, 200, 0,
        help="Meses transcurridos desde el último pago vencido. Si nunca tuvo pagos atrasados, dejar en 0.")

evaluar = st.button("🔍 Evaluar Solicitud", type="primary", use_container_width=True)

# ================================
# PREPROCESAMIENTO
# ================================

def preprocess(inputs):
    grade_order    = list("ABCDEFG")
    subgrade_order = [f"{g}{n}" for g in grade_order for n in range(1,6)]
    term_order     = [" 36 months", " 60 months"]
    emp_order      = ["< 1 year","1 year","2 years","3 years","4 years",
                      "5 years","6 years","7 years","8 years","9 years","10+ years","unknown"]


    d = {}

    # Ordinales
    d["grade_enc"]      = grade_order.index(inputs["grade"])
    d["sub_grade_enc"]  = subgrade_order.index(inputs["sub_grade"]) if inputs["sub_grade"] in subgrade_order else 0
    d["term_enc"]       = term_order.index(f" {inputs['term']}")
    d["emp_length_enc"] = emp_order.index(inputs["emp_length"]) if inputs["emp_length"] in emp_order else emp_order.index("unknown")

    # Numéricos
    d["fico_range_low"]       = inputs["fico"]
    d["int_rate"]             = inputs["int_rate"]
    d["log_dti"]              = np.log1p(max(inputs["dti"], 0))
    d["revol_util"]           = np.clip(inputs["revol_util"], 0, 100)
    d["log_annual_inc"]       = np.log1p(inputs["annual_inc"])
    d["open_acc"]             = inputs["open_acc"]
    d["delinq_2yrs"]          = inputs["delinq_2yrs"]
    d["inq_last_6mths"]       = inputs["inq_last_6mths"]
    d["pub_rec"]              = inputs["pub_rec"]
    d["mort_acc"]             = inputs["mort_acc"]
    d["pub_rec_bankruptcies"] = inputs["pub_rec_bankruptcies"]
    d["mths_since_last_delinq"] = 999 if inputs["mths_since_last_delinq"] == 0 else inputs["mths_since_last_delinq"]
    d["never_delinq"]         = 1 if inputs["mths_since_last_delinq"] == 0 else 0

    # Feature engineering
    d["fico_bin"]   = pd.cut([inputs["fico"]],
                              bins=[0,650,670,700,720,750,850,999],
                              labels=[0,1,2,3,4,5,6])[0]
    d["fico_bin"]   = int(d["fico_bin"]) if not pd.isna(d["fico_bin"]) else 3
    d["grade_dti"]  = d["grade_enc"] * d["log_dti"]

    # Dummies — inicializar todas en 0
    dummy_cols = [c for c in FEATURES if c.startswith(("purpose_","home_ownership_","verification_status_"))]
    for col in dummy_cols:
        d[col] = 0

    # Activar las que corresponden
    purpose_col = f"purpose_{inputs['purpose']}"
    home_col    = f"home_ownership_{inputs['home_ownership']}"
    verif_col   = f"verification_status_{inputs['verification_status']}"

    for col in [purpose_col, home_col, verif_col]:
        if col in d:
            d[col] = 1

    # Construir DataFrame con el orden exacto de FEATURES
    row = {f: d.get(f, 0) for f in FEATURES}
    return pd.DataFrame([row])

# ================================
# EVALUACIÓN
# ================================

if evaluar:
    inputs = {
        "grade": grade, "sub_grade": sub_grade,
        "term": "36 months" if term == "36 meses" else "60 months", "emp_length": emp_length,
        "fico": fico, "int_rate": int_rate,
        "dti": dti, "revol_util": revol_util,
        "annual_inc": annual_inc, "open_acc": open_acc,
        "delinq_2yrs": delinq_2yrs, "inq_last_6mths": inq_last_6mths,
        "pub_rec": pub_rec, "mort_acc": mort_acc,
        "pub_rec_bankruptcies": pub_rec_bankruptcies,
        "mths_since_last_delinq": mths_since_last_delinq,
        "never_delinq": 1 if mths_since_last_delinq == 0 else 0,
        "home_ownership": home_ownership,
        "purpose": purpose,
        "verification_status": verification_status,
    }

    X = preprocess(inputs)
    pd_score = model.predict_proba(X)[0, 1]

    # Score 300-850
    pdo, score_ref, odds_ref = 20, 600, 1
    factor = pdo / np.log(2)
    offset = score_ref - factor * np.log(odds_ref)
    odds   = (1 - pd_score) / pd_score if pd_score < 1 else 9999
    score  = np.clip(offset + factor * np.log(odds), 300, 850)

    # LGD
    lgd_table["term_clean"] = lgd_table["term"].str.strip()
    lgd_map  = lgd_table.set_index(["grade","term_clean"])["lgd_mean"].to_dict()
    term_clean = term.strip()
    lgd      = lgd_map.get((grade, term_clean), lgd_table["lgd_mean"].mean())

    # EAD
    ead = loan_amnt

    # EL
    el      = pd_score * lgd * ead
    el_rate = pd_score * lgd

    # Decisión
    if pd_score < 0.15:
        decision, dec_class, dec_emoji = "APROBADO", "decision-approved", "✅"
        dec_color = "#34D399"
    elif pd_score < 0.30:
        decision, dec_class, dec_emoji = "REVISIÓN MANUAL", "decision-review", "⚠️"
        dec_color = "#FACC15"
    else:
        decision, dec_class, dec_emoji = "RECHAZADO", "decision-rejected", "❌"
        dec_color = "#F472B6"

    # ================================
    # RESULTADO
    # ================================

    st.markdown("<div class='section-header'>Resultado de la Evaluación</div>", unsafe_allow_html=True)

    col_dec, col_metrics = st.columns([1, 2])

    with col_dec:
        st.markdown(f"""<div class='{dec_class}'>
            <div style='font-size:3rem;'>{dec_emoji}</div>
            <div style='font-family:IBM Plex Mono;font-size:1.4rem;font-weight:700;color:{dec_color};margin:0.5rem 0;'>{decision}</div>
            <div style='font-size:0.85rem;color:#64748B;'>Score: <strong style='color:{dec_color};font-size:1.1rem;'>{score:.0f}</strong> / 850</div>
        </div>""", unsafe_allow_html=True)

        # Gauge score
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            number=dict(font=dict(family="IBM Plex Mono", size=28, color="#0F172A")),
            gauge=dict(
                axis=dict(range=[300, 850], tickfont=dict(size=10)),
                bar=dict(color=dec_color, thickness=0.25),
                steps=[
                    dict(range=[300, 550], color="#FFF1F2"),
                    dict(range=[550, 650], color="#FEFCE8"),
                    dict(range=[650, 850], color="#F0FDF4"),
                ],
                threshold=dict(line=dict(color="#0F172A", width=2), thickness=0.75, value=score)
            )
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#F8FAFC",
            font=dict(family="IBM Plex Mono"),
            height=220,
            margin=dict(t=20, b=10, l=20, r=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_metrics:
        r1c1, r1c2 = st.columns(2)
        r2c1, r2c2 = st.columns(2)

        for col, label, value, sub, color in [
            (r1c1, "PD (Prob. Default)",  f"{pd_score*100:.2f}%",  "Modelo XGBoost calibrado", "#F472B6"),
            (r1c2, "Score Crediticio",    f"{score:.0f}",           "Escala 300–850",            dec_color),
            (r2c1, "Expected Loss",       f"${el:,.0f}",            f"PD×LGD×EAD",              "#FACC15"),
            (r2c2, "LGD Estimado",        f"{lgd*100:.1f}%",        f"Grade {grade} · {term}",   "#3B82F6"),
        ]:
            with col:
                st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};'>
                    <div class='kpi-label'>{label}</div>
                    <div class='kpi-value' style='color:{color};font-size:1.4rem;'>{value}</div>
                    <div class='kpi-sub'>{sub}</div>
                </div>""", unsafe_allow_html=True)

        # EL desglose visual
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        for col, label, value, color in [
            (m1, "PD",    f"{pd_score*100:.2f}%",  "#F472B6"),
            (m2, "LGD",   f"{lgd*100:.1f}%",       "#3B82F6"),
            (m3, "EAD",   f"${ead:,.0f}",           "#22D3EE"),
            (m4, "EL",    f"${el:,.0f}",            "#FACC15"),
        ]:
            with col:
                st.markdown(f"""<div class='kpi-card' style='border-left-color:{color};text-align:center;'>
                    <div class='kpi-label'>{label}</div>
                    <div class='kpi-value' style='color:{color};font-size:1.3rem;'>{value}</div>
                </div>""", unsafe_allow_html=True)

    # ================================
    # POSICIÓN EN EL PORTFOLIO
    # ================================

    st.markdown("<div class='section-header'>Posición del Solicitante vs Portfolio</div>", unsafe_allow_html=True)

    df_port = pd.read_parquet(DATA_DIR / "expected_loss.parquet")

    col_pos1, col_pos2 = st.columns(2)

    with col_pos1:
        fig_pd_dist = go.Figure()
        fig_pd_dist.add_trace(go.Histogram(
            x=df_port["pd_score"].tolist(),
            nbinsx=60, marker_color="#3B82F6", opacity=0.6, name="Portfolio"
        ))
        fig_pd_dist.add_vline(
            x=pd_score, line_color="#F472B6", line_width=2.5, line_dash="dash"
        )
        fig_pd_dist.add_annotation(
            x=pd_score, y=0.95, yref="paper",
            text=f"Solicitante PD={pd_score*100:.1f}%",
            font=dict(color="#F472B6", size=11, family="IBM Plex Mono"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#F472B6", borderwidth=1, borderpad=4,
            showarrow=True, arrowcolor="#F472B6", arrowhead=2, ax=50, ay=0
        )
        fig_pd_dist.update_layout(
            paper_bgcolor="#F8FAFC", plot_bgcolor="#F8FAFC",
            font=dict(color="#0F172A", family="IBM Plex Mono", size=11),
            xaxis=dict(title="PD Score", gridcolor="#E2E8F0"),
            yaxis=dict(title="Frecuencia", gridcolor="#E2E8F0"),
            height=300, showlegend=False,
            margin=dict(t=30, b=40, l=10, r=10)
        )
        st.plotly_chart(fig_pd_dist, use_container_width=True)

    with col_pos2:
        percentil_pd = (df_port["pd_score"] < pd_score).mean() * 100
        percentil_score = (df_port["pd_score"].apply(
            lambda p: np.clip(offset + factor * np.log((1-p)/p if 0 < p < 1 else 9999), 300, 850)
        ) < score).mean() * 100

        st.markdown(f"""<div class='kpi-card' style='border-left-color:#F472B6;margin-top:1rem;'>
            <div class='kpi-label'>Percentil PD en portfolio</div>
            <div class='kpi-value' style='color:#F472B6;'>{percentil_pd:.1f}%</div>
            <div class='kpi-sub'>El solicitante tiene mayor PD que el {percentil_pd:.1f}% del portfolio</div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""<div class='kpi-card' style='border-left-color:#34D399;'>
            <div class='kpi-label'>Percentil Score en portfolio</div>
            <div class='kpi-value' style='color:#34D399;'>{percentil_score:.1f}%</div>
            <div class='kpi-sub'>Score superior al {percentil_score:.1f}% del portfolio</div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""<div class='kpi-card' style='border-left-color:#FACC15;'>
            <div class='kpi-label'>EL vs EL medio portfolio</div>
            <div class='kpi-value' style='color:#FACC15;'>{el/df_port["el"].mean():.2f}x</div>
            <div class='kpi-sub'>EL medio portfolio: ${df_port["el"].mean():,.0f}</div>
        </div>""", unsafe_allow_html=True)

    # ================================
    # INSIGHT
    # ================================

    st.markdown(f"""<div class='insight-box'>
        <strong style='color:#1E40AF;'>📊 Interpretación bancaria:</strong>
        El solicitante presenta una PD de <strong>{pd_score*100:.2f}%</strong> (score {score:.0f}),
        {'por debajo' if pd_score < 0.20 else 'por encima'} de la PD media del portfolio ({df_port['pd_score'].mean()*100:.1f}%).
        Con un LGD de {lgd*100:.1f}% (grade {grade} · {term}) y EAD de ${ead:,.0f},
        la pérdida esperada es <strong>${el:,.0f}</strong> ({el_rate*100:.1f}% del monto).
        Decisión: <strong style='color:{dec_color};'>{decision}</strong> —
        {'riesgo contenido dentro del apetito crediticio.' if pd_score < 0.15
         else 'requiere revisión adicional de documentación e ingresos.' if pd_score < 0.30
         else 'PD supera el threshold de corte del portfolio.'}
    </div>""", unsafe_allow_html=True)