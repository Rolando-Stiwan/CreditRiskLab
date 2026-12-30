# CreditRiskLab
### Motor de decisión y medición de riesgo crediticio

**Rolando Stiwan Rodriguez** | Data Scientist | MSc Ciencias Actuariales y Financieras · Machine Learning & Modelización Cuantitativa | Bilbao, España

[![Demo](https://img.shields.io/badge/Demo-Streamlit-FF4B4B)](https://creditrisklab.streamlit.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Rolando_Stiwan_Rodriguez-blue)](https://www.linkedin.com/in/rolando-stiwan-rodriguez/)

**Demo en vivo:** https://creditrisklab.streamlit.app/
**Repositorio:** https://github.com/Rolando-Stiwan/creditrisk360

---

## Descripción

CreditRiskLab es un sistema de medición y decisión de riesgo crediticio construido sobre datos reales de LendingClub (2007–2018), estructurado como lo haría un equipo de riesgo cuantitativo.

Cubre el ciclo completo: análisis exploratorio, modelos PD/LGD/EAD, simulación Monte Carlo de pérdidas, stress testing y un motor de decisión individual desplegado como dashboard interactivo.

---

## Dashboard Streamlit

| Página | Contenido |
|--------|-----------|
| Resumen Portfolio | KPIs agregados, EL por grade, análisis vintage |
| Modelo PD | Curva ROC, análisis de cut-off, distribución de scores |
| Scorecard | Puntuación en escala 300–850 |
| SHAP | Interpretabilidad del modelo |
| LGD & EAD | Heatmap grade×term, mass points, segmentación |
| Pérdida Esperada | Desglose PD×LGD×EAD, scatter por grade, vintage |
| Monte Carlo VaR | Distribución de pérdidas, VaR/CVaR |
| Stress Testing | Comparativa base/adverso/severo |
| Decisión Crediticia | Evaluación individual en vivo y posición en portfolio |

---

## Arquitectura del pipeline

```
EDA → Preprocesamiento → Modelos PD → Evaluación → Scorecard → SHAP
    → LGD Pipeline → LGD Model → EAD → Expected Loss → Monte Carlo
```

```
creditrisk360/
├── src/                          # Pipeline modular
│   ├── eda_pipeline.py           # EDA y muestreo estratificado
│   ├── prepare.py                # Preprocesamiento y encoding
│   ├── model.py                  # Logística + XGBoost + calibración
│   ├── evaluate.py               # ROC-AUC, KS, Gini, Brier
│   ├── scorecard.py              # Scorecard 300–850
│   ├── shap_analysis.py          # Interpretabilidad SHAP
│   ├── lgd_pipeline.py           # Target LGD + feature engineering
│   ├── lgd_model.py              # Segmentación LGD
│   ├── ead.py                    # EAD + Credit Conversion Factor
│   ├── expected_loss.py          # EL = PD × LGD × EAD
│   └── montecarlo_creditrisk.py  # Monte Carlo, VaR y stress testing
├── app/                          # Dashboard Streamlit
│   ├── Inicio.py
│   └── pages/
│       ├── 01_Resumen_Portfolio.py
│       ├── 02_Modelo_PD.py
│       ├── 03_Scorecard.py
│       ├── 04_SHAP_Interpretabilidad.py
│       ├── 05_LGD_y_EAD.py
│       ├── 06_Perdida_Esperada.py
│       ├── 07_Monte_Carlo_VaR.py
│       ├── 08_Escenarios_Stress.py
│       └── 09_Decision_Crediticia.py
├── models/
│   ├── lr_baseline.pkl
│   ├── xgb_creditrisk.pkl
│   └── xgb_creditrisk_calibrated.pkl
├── data/                         # Generado localmente (no incluido)
├── outputs/                      # Gráficas generadas
└── requirements.txt
```

---

## Resultados — Portfolio Test (2017–2018)

### Portfolio

| Métrica | Valor | Descripción |
|---------|-------|-------------|
| Préstamos | 97,761 | Test set 2017+ |
| EAD Total | $1,363M | Exposición agregada |
| EL Total | $280M | Pérdida esperada |
| EL / EAD | 20.57% | Tasa de pérdida |
| PD Media | 20.68% | Probabilidad de default calibrada |
| LGD Media | 93.4% | Severidad media |

### Modelo PD

| Métrica | Logística Baseline | XGBoost |
|---------|--------------------|---------|
| ROC-AUC | 0.6876 | 0.6946 |
| KS | 0.2736 | 0.2849 |
| Gini | 0.3753 | 0.3891 |
| Brier Score | 0.2173 | 0.2133 |

**Limitación conocida:** la PD media calibrada (20.68%) queda por debajo del default rate real (27.2%), por lo que la pérdida esperada puede estar infraestimada.

### Monte Carlo — Cópula Gaussiana (100,000 simulaciones)

| Métrica | Valor | % EAD |
|---------|-------|-------|
| EL Analítico | $280M | 20.57% |
| EL Simulado | $264M | 19.37% |
| VaR 99% | $351M | 25.75% |
| CVaR 99% | $366M | 26.85% |
| Capital Económico (VaR 99% − EL analítico) | $71M | 5.21% |

### Stress Testing

| Escenario | PD Shock | EL | VaR 99% | VaR vs Base |
|-----------|----------|----|---------|-------------|
| Base | ×1.0 | $265M | $353M | — |
| Adverso | ×1.5 | $407M | $506M | +43% |
| Severo | ×2.0 | $536M | $638M | +81% |

---

## Metodología

### Modelo de factores por grade (tipo Vasicek)

$$X_i = \sqrt{\rho_g} \cdot Z_g + \sqrt{1 - \rho_g} \cdot \varepsilon_i$$

- $Z_g$: factor sistémico del grade $g$, correlacionado entre grades vía Cholesky
- $\varepsilon_i$: shock idiosincrático del préstamo $i$
- $\rho_g$: correlación de activo supuesta (0.08–0.20, decreciente de A a G)
- Default si $X_i < \Phi^{-1}(PD_i)$

### Decisiones metodológicas

| Decisión | Justificación |
|----------|---------------|
| Split temporal (cutoff 2016) | Evita que los modelos vean el futuro |
| Calibración isotónica de PD | XGBoost sin calibrar daba PD media 44.4% |
| LGD segmentada por grade×term | LGD bimodal con poca dispersión entre préstamos (std 0.09) |
| EAD = funded_amnt − total_rec_prncp | out_prncp nulo en 92.6% de casos cerrados |
| Monte Carlo en bloques de 500 | Gestión de RAM en máquinas de 8GB |
| CVaR 99% junto a VaR 99% | Recoge la severidad media más allá del VaR |

---

## Cómo ejecutar

```bash
git clone https://github.com/Rolando-Stiwan/creditrisk360
cd creditrisk360
pip install -r requirements.txt
```

### Dataset

Descargar de [Kaggle — LendingClub Loan Data](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv) y colocar `accepted_2007_to_2018Q4.csv` en la carpeta raíz.

### Pipeline (en este orden)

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

El Monte Carlo requiere al menos 4GB de RAM (`BLOCK_SIZE = 500`).

### Dashboard

```bash
streamlit run app/Inicio.py
```

---

## Stack tecnológico

- Python 3.12+
- pandas, numpy, scikit-learn, scipy
- xgboost, shap
- matplotlib, plotly, streamlit
- pyarrow, joblib

---

## Dataset

- **Fuente:** [LendingClub Loan Data 2007–2018 (Kaggle)](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv)
- **Tamaño original:** 1.55GB, 2.26M préstamos, 151 variables
- **Muestra utilizada:** 549,566 préstamos (muestreo estratificado), 37 variables

El dataset no está incluido en el repositorio por su tamaño.

---

*Contacto: [LinkedIn](https://www.linkedin.com/in/rolando-stiwan-rodriguez/)*