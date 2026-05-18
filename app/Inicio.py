import streamlit as st

st.set_page_config(
    page_title="CreditRisk360",
    page_icon="📉",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans', sans-serif; background-color: #FFFFFF !important; color: #0F172A !important; }
section[data-testid="stSidebar"] { background-color: #F8FAFC !important; }
.block-container { background-color: #FFFFFF !important; padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 📉 CreditRisk360")
st.markdown("<p style='color:#64748B;font-size:1rem;margin-top:-0.5rem;'>Credit Risk Analytics Platform · LendingClub 2007–2018</p>", unsafe_allow_html=True)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### Modelos implementados
    | Módulo | Descripción |
    |--------|-------------|
    | **PD** | Probabilidad de Default · Regresión Logística + XGBoost |
    | **LGD** | Severidad de la Pérdida · Enfoque IRB Fundacional · Grade × Plazo |
    | **EAD** | Exposición al Momento del Default · Factor de Conversión de Crédito |
    | **EL** | Pérdida Esperada · EL = PD × LGD × EAD |
    | **Monte Carlo** | VaR 99% · CVaR · Capital Económico · Cópula Gaussiana |
    | **Stress Testing** | Escenarios Base · Adverso · Severo |
    | **Decisión Crediticia** | Motor de evaluación individual de solicitudes |
    """)

with col2:
    st.markdown("""
    ### Dataset
    - **Fuente:** LendingClub 2007–2018
    - **Muestra:** 40% estratificado por loan_status
    - **Train:** préstamos emitidos hasta 2016
    - **Test:** préstamos emitidos desde 2017

    ### Metodología
    - Split temporal para evitar data leakage
    - PD calibrada isotónicamente
    - LGD segmentada por grade × term
    - Monte Carlo con 100,000 simulaciones
    """)

st.divider()
st.markdown("<p style='color:#94A3B8;font-size:0.8rem;text-align:center;'>Selecciona una sección en el menú lateral para comenzar</p>", unsafe_allow_html=True)