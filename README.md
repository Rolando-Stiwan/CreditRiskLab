# CreditRiskLab
### Motor profesional de decisión y medición de riesgo crediticio

**Rolando Stiwan Rodriguez** | Data Scientist | MSc Ciencias Actuariales y Financieras · Machine Learning & Modelización Cuantitativa | Bilbao, España

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Rolando_Stiwan_Rodriguez-blue)](https://www.linkedin.com/in/rolando-stiwan-rodriguez/)

---

## Descripción

CreditRiskLab es un sistema completo de medición y decisión de riesgo crediticio construido sobre datos reales de LendingClub (2007–2018), estructurado como lo haría un equipo de riesgo cuantitativo en una entidad financiera.

El proyecto cubre el ciclo completo: desde el análisis exploratorio hasta la simulación Monte Carlo de pérdidas, stress testing macroeconómico y un motor de decisión crediticia individual desplegado como dashboard interactivo.

---

## Demo — Dashboard Streamlit

El proyecto incluye un dashboard profesional interactivo con 7 módulos:

| Página | Contenido |
|--------|-----------|
| Resumen Portfolio | KPIs agregados, EL por grade, análisis vintage |
| Modelo PD | Curva ROC, análisis de cut-off interactivo, distribución de scores |
| LGD & EAD | Heatmap grade×term, mass points, segmentación interactiva |
| Pérdida Esperada | Desglose PD×LGD×EAD, scatter por grade, análisis vintage |
| Monte Carlo VaR | Distribución de pérdidas sintética, VaR/CVaR con checkboxes |
| Stress Testing | Comparativa base/adverso/severo, incrementos relativos |
| Decisión Crediticia | Evaluación individual en vivo con modelo calibrado + posición en portfolio |

---

## Arquitectura del pipeline

```
EDA → Preprocesamiento → Modelos PD → Evaluación → Scorecard → SHAP
    → LGD Pipeline → LGD Model → EAD → Expected Loss → Monte Carlo
```
---
```
CreditRiskLab/
│
├── src/                          # Pipeline modular de producción
│   ├── eda_pipeline.py           ✅ EDA y muestreo estratificado
│   ├── prepare.py                ✅ Preprocesamiento y encoding
│   ├── model.py                  ✅ Logística + XGBoost + calibración
│   ├── evaluate.py               ✅ ROC-AUC, KS, Gini, Brier
│   ├── scorecard.py              ✅ Scorecard bancaria 300–850
│   ├── shap_analysis.py          ✅ Interpretabilidad SHAP
│   ├── lgd_pipeline.py           ✅ LGD target + feature engineering
│   ├── lgd_model.py              ✅ Segmentación Foundation IRB
│   ├── ead.py                    ✅ EAD + Credit Conversion Factor
│   ├── expected_loss.py          ✅ EL = PD × LGD × EAD calibrado
│   └── montecarlo_creditrisk.py  ✅ Monte Carlo + VaR + Stress Testing
│
├── app/                          # Dashboard Streamlit
│   ├── Inicio.py                 # Página principal
│   └── pages/
│       ├── 01_Resumen_Portfolio.py
│       ├── 02_Modelo_PD.py
|       ├── 03_Scorecard.py
│       ├── 04_SHAP_Interpretabilidad.py
│       ├── 05_LGD_y_EAD.py
│       ├── 06_Perdida_Esperada.py
│       ├── 07_Monte_Carlo_VaR.py
│       ├── 08_Escenarios_Stress.py
│       └── 09_Decision_Crediticia.py
│
│
├── models/
│   ├── lr_baseline.pkl
│   ├── xgb_creditrisk.pkl
│   └── xgb_creditrisk_calibrated.pkl
│
├── data/                         # Generado localmente (no incluido)
├── outputs/                      # Gráficas generadas
└── requirements.txt
```
---

## Resultados — Portfolio Test (2017–2018)

### Portfolio Overview

| Métrica | Valor | Descripción |
|---------|-------|-------------|
| Préstamos | 97,761 | Test set 2017+ |
| EAD Total | $1,363M | Exposición agregada |
| EL Total | $280M | Pérdida esperada |
| EL / EAD | 20.57% | Tasa de pérdida |
| PD Media | 20.68% | Prob. de default calibrada |
| LGD Media | 93.4% | Severidad media |

### Modelo PD — XGBoost calibrado

| Métrica | Logística Baseline | XGBoost |
|---------|--------------------|---------|
| ROC-AUC | 0.6876 | 0.6946 |
| KS Statistic | 0.2736 | 0.2849 |
| Gini | 0.3753 | 0.3891 |
| Brier Score | 0.2173 | 0.2133 |

> Métricas estándar en scoring crediticio retail. Benchmark industria: Gini 0.30–0.50.
> PD calibrada isotónicamente: media 20.68% vs default rate real 27.2%.

### Monte Carlo — Copula Gaussiana (100,000 simulaciones)

| Métrica | Valor | % EAD |
|---------|-------|-------|
| EL Analítico | $280M | 20.57% |
| EL Simulado | $264M | 19.37% |
| VaR 99% | $351M | 25.75% |
| CVaR 99% | $366M | 26.85% |
| **Capital Económico** | **$71M** | **5.21%** |

### Stress Testing

| Escenario | PD Shock | EL | VaR 99% | vs Base |
|-----------|----------|----|---------|---------|
| Base | ×1.0 | $265M | $353M | — |
| Adverso | ×1.5 | $407M | $506M | +44.1% |
| Severo | ×2.0 | $536M | $638M | +81.6% |

> El incremento no es lineal: subir la PD un 50% sube el VaR un 44%, no un 50%.
> El exceso proviene del clustering de defaults — en recesión el factor sistémico domina
> sobre el idiosincrático. Este fenómeno reproduce lo observado en 2008 y es la razón
> por la que Basilea III exige stress testing explícito sobre correlaciones.

---

## Metodología

### Modelo de un factor generalizado (Basilea III / Vasicek)

$$X_i = \sqrt{\rho_g} \cdot Z_g + \sqrt{1 - \rho_g} \cdot \varepsilon_i$$

- $Z_g$: factor sistémico del grade $g$ — correlacionado entre grades vía Cholesky
- $\varepsilon_i$: shock idiosincrático del préstamo $i$
- $\rho_g$: correlación de activo calibrada sobre rangos BIS (0.08–0.20, decreciente A→G)
- Default si $X_i < \Phi^{-1}(PD_i)$

### Decisiones metodológicas clave

| Decisión | Justificación |
|----------|---------------|
| Split temporal (cutoff 2016) | Evita data leakage — los modelos no ven el futuro |
| Calibración isotónica PD | XGBoost descalibrado: PD media 44.4% vs default real 27.2% |
| LGD Foundation IRB por grade×term | LGD bimodal con std=0.09 — enfoque actuarial estándar Basilea III |
| EAD = funded_amnt − total_rec_prncp | out_prncp nulo en 92.6% de casos cerrados |
| Monte Carlo en bloques de 500 | Gestión de RAM en máquinas de 8GB |
| CVaR 99% sobre VaR 99% | Desde FRTB 2016, ES es la métrica estándar regulatoria |

---

## Cómo ejecutar

### Requisitos

```bash
git clone https://github.com/Rolando-Stiwan/creditrisk360
cd creditrisk360
pip install -r requirements.txt
```

### Dataset

Descargar de [Kaggle — LendingClub Loan Data](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv) y colocar `accepted_2007_to_2018Q4.csv` en la carpeta raíz del proyecto.

### Pipeline (orden obligatorio)

```bash
python src/eda_pipeline.py
python src/prepare.py
python src/model.py
python src/evaluate.py
python src/scorecard.py
python src/shap_analysis.py
python src/lgd_pipeline.py
python src/lgd_model.py
python src/ead.py
python src/expected_loss.py
python src/montecarlo_creditrisk.py
```

> El Monte Carlo requiere mínimo 4GB de RAM. Con 8GB usar `BLOCK_SIZE = 500` (configuración actual).

### Dashboard

```bash
streamlit run app/Inicio.py
```

---

## Stack tecnológico
Python 3.12+
pandas · numpy · scikit-learn · scipy
xgboost · shap
matplotlib · plotly · streamlit
pyarrow · joblib

---

## Dataset

**LendingClub Loan Data 2007–2018**
Fuente: [Kaggle](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv)
Tamaño original: 1.55GB — 2.26M préstamos — 151 variables
Muestra utilizada: 549,566 préstamos (40% estratificado) — 37 variables seleccionadas

> El dataset no está incluido en el repositorio por su tamaño.

---

## Objetivo profesional

Este proyecto integra técnicas de analítica de riesgo crediticio, machine learning y simulación financiera aplicadas sobre datos reales de crédito de consumo.

El desarrollo abarca modelización estadística, scorecards de riesgo, simulación Monte Carlo y métricas avanzadas de evaluación, dentro de un framework de analítica cuantitativa aplicado a finanzas.

Incluye además el desarrollo de una aplicación analítica interactiva con Streamlit para la exploración y toma de decisiones sobre riesgo crediticio.



**Áreas de aplicación:** Credit Risk Analyst · Quantitative Risk · Riesgo de Mercado · Data Scientist en banca

---

*Contacto: [LinkedIn](https://www.linkedin.com/in/rolando-stiwan-rodriguez/)*