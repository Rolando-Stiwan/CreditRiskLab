# ================================
# CreditRisk360 - Model Evaluation
# ================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve
from pathlib import Path

if __name__ == "__main__":

    BASE_DIR   = Path(__file__).resolve().parent.parent
    DATA_DIR   = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR / "outputs"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    lr_proba  = np.load(DATA_DIR / "lr_proba.npy")
    xgb_proba = np.load(DATA_DIR / "xgb_proba.npy")
    y_test    = np.load(DATA_DIR / "y_test.npy")

    print(f"y_test shape : {y_test.shape}")
    print(f"Default rate : {y_test.mean():.1%}")

    # ================================
    # METRICS
    # ================================

    def ks_statistic(y_true, y_proba):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        return (tpr - fpr).max()

    def evaluate_model(name, y_true, y_proba):
        auc   = roc_auc_score(y_true, y_proba)
        ks    = ks_statistic(y_true, y_proba)
        gini  = 2 * auc - 1
        brier = brier_score_loss(y_true, y_proba)

        print(f"\n{'─'*44}")
        print(f"  {name}")
        print(f"{'─'*44}")
        print(f"  ROC-AUC : {auc:.4f}")
        print(f"  KS      : {ks:.4f}")
        print(f"  Gini    : {gini:.4f}")
        print(f"  Brier   : {brier:.4f}")

        return {"name": name, "auc": auc, "ks": ks, "gini": gini, "brier": brier}

    res_lr  = evaluate_model("Logística Baseline", y_test, lr_proba)
    res_xgb = evaluate_model("XGBoost",            y_test, xgb_proba)

    # ================================
    # PLOTS
    # ================================

    COLORS = {"lr": "#534AB7", "xgb": "#1D9E75"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ROC CURVE
    for res, proba, key in [
        (res_lr,  lr_proba,  "lr"),
        (res_xgb, xgb_proba, "xgb")
    ]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        axes[0].plot(fpr, tpr, color=COLORS[key], lw=2,
                     label=f"{res['name']} AUC={res['auc']:.3f} KS={res['ks']:.3f}")

    axes[0].plot([0,1],[0,1], "--", color="#aaa", lw=1)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=9)

    # SCORE DISTRIBUTION — fix alpha=0.0 bug
    for proba, key, label in [
        (lr_proba,  "lr",  "Logística"),
        (xgb_proba, "xgb", "XGBoost")
    ]:
        axes[1].hist(proba[y_test == 0], bins=60, alpha=0.35,
                     color=COLORS[key], label=f"{label} no-default")
        axes[1].hist(proba[y_test == 1], bins=60, alpha=0.55,
                     histtype="step", lw=2,
                     color=COLORS[key], label=f"{label} default")

    axes[1].set_title("Score Distribution (KS visual)")
    axes[1].set_xlabel("P(default)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend(fontsize=8)

    # CALIBRATION CURVE
    for proba, key, label in [
        (lr_proba,  "lr",  "Logística"),
        (xgb_proba, "xgb", "XGBoost")
    ]:
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10)
        axes[2].plot(mean_pred, frac_pos, "o-", color=COLORS[key], lw=2, label=label)

    axes[2].plot([0,1],[0,1], "--", color="#aaa", lw=1)
    axes[2].set_title("Calibration Curve")
    axes[2].set_xlabel("Predicted Probability")
    axes[2].set_ylabel("Observed Frequency")
    axes[2].legend(fontsize=9)

    plt.suptitle("CreditRisk360 - Model Evaluation", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ================================
    # SUMMARY TABLE
    # ================================

    summary = pd.DataFrame([res_lr, res_xgb]).set_index("name").round(4)
    print(summary)

    summary.to_csv(OUTPUT_DIR / "model_metrics.csv")
    print("Evaluation completed ✓")