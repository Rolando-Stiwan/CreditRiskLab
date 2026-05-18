# ================================
# CreditRisk360 - SHAP Analysis
# ================================

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

if __name__ == "__main__":

    BASE_DIR   = Path(__file__).resolve().parent.parent
    DATA_DIR   = BASE_DIR / "data"
    MODEL_DIR  = BASE_DIR / "models"
    OUTPUT_DIR = BASE_DIR / "outputs"

    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # ================================
    # LOAD MODEL + DATA
    # ================================

    xgb_model = joblib.load(MODEL_DIR / "xgb_creditrisk.pkl")

    test     = pd.read_parquet(DATA_DIR / "test_processed.parquet")
    TARGET   = "default"
    FEATURES = [c for c in test.columns if c != TARGET]

    # Muestra para SHAP global — evita RAM excesiva
    X_test  = test[FEATURES]
    X_shap  = shap.sample(X_test, 2000, random_state=42)

    print(f"SHAP version : {shap.__version__}")
    print(f"X_test shape : {X_test.shape}")
    print(f"X_shap shape : {X_shap.shape}")

    # ================================
    # EXPLAINER
    # ================================

    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer(X_shap)

    print("SHAP values calculated ✓")
    print(f"Shape : {shap_values.values.shape}")

    # ================================
    # BEESWARM
    # ================================

    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("CreditRisk360 - SHAP Beeswarm (XGBoost)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ================================
    # FEATURE IMPORTANCE
    # ================================

    plt.figure()
    shap.plots.bar(shap_values, max_display=15, show=False)
    plt.title("CreditRisk360 - Feature Importance (SHAP)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ================================
    # DEPENDENCE PLOT
    # ================================

    try:
        plt.figure()
        shap.plots.scatter(
            shap_values[:, "sub_grade_enc"],
            color=shap_values[:, "int_rate"],
            show=False
        )
        plt.title("SHAP Dependence: sub_grade vs int_rate", fontsize=13)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "shap_dependence_subgrade.png", dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"Dependence plot skipped: {e}")

    # ================================
    # WATERFALL
    # ================================

    idx_high = np.argmax(shap_values.values.sum(axis=1))
    plt.figure()
    shap.plots.waterfall(shap_values[idx_high], show=False)
    plt.title("Cliente de Mayor Riesgo", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_waterfall_high.png", dpi=150, bbox_inches="tight")
    plt.close()

    idx_low = np.argmin(shap_values.values.sum(axis=1))
    plt.figure()
    shap.plots.waterfall(shap_values[idx_low], show=False)
    plt.title("Cliente de Menor Riesgo", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_waterfall_low.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("SHAP analysis completed ✓")