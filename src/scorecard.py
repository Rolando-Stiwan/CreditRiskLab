# ================================
# CreditRisk360 - Scorecard
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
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

    lr_pipeline = joblib.load(MODEL_DIR / "lr_baseline.pkl")

    train = pd.read_parquet(DATA_DIR / "train_processed.parquet")
    test  = pd.read_parquet(DATA_DIR / "test_processed.parquet")

    TARGET   = "default"
    FEATURES = [c for c in train.columns if c != TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print(f"X_test shape : {X_test.shape}")

    # ================================
    # SCORE FUNCTION
    # ================================

    def prob_to_score(prob, pdo=20, odds_ref=1, score_ref=600):
        factor = pdo / np.log(2)
        offset = score_ref - factor * np.log(odds_ref)
        odds   = (1 - prob) / prob
        score  = offset + factor * np.log(odds)
        return np.clip(score, 300, 850).round().astype(int)

    # ================================
    # PREDICTIONS
    # ================================

    lr_proba  = lr_pipeline.predict_proba(X_test)[:, 1]
    lr_scores = prob_to_score(lr_proba)

    print(f"Score mínimo  : {lr_scores.min()}")
    print(f"Score máximo  : {lr_scores.max()}")
    print(f"Score mediana : {np.median(lr_scores):.0f}")
    print(f"Score media   : {lr_scores.mean():.0f}")

    # ================================
    # VISUALIZACIÓN
    # ================================

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(lr_scores[y_test == 0], bins=60, alpha=0.5, color="#534AB7", label="No default")
    axes[0].hist(lr_scores[y_test == 1], bins=60, alpha=0.5, color="#E24B4A", label="Default")
    axes[0].set(title="Distribución de scores por clase", xlabel="Score", ylabel="Frecuencia")
    axes[0].axvline(600, color="gray", linestyle="--")
    axes[0].legend()

    score_df = pd.DataFrame({"score": lr_scores, "default": y_test.values})
    score_df["tramo"] = pd.cut(
        score_df["score"],
        bins=[300, 450, 500, 550, 600, 650, 700, 750, 850],
        labels=["300-450","450-500","500-550","550-600",
                "600-650","650-700","700-750","750-850"]
    )

    default_rate = score_df.groupby("tramo", observed=True)["default"].mean() * 100
    counts       = score_df.groupby("tramo", observed=True)["default"].count()

    bars = axes[1].bar(range(len(default_rate)), default_rate.values, color="#534AB7", alpha=0.8)
    axes[1].set_xticks(range(len(default_rate)))
    axes[1].set_xticklabels(default_rate.index, rotation=45, ha="right")
    axes[1].set(title="Tasa de default por tramo de score", xlabel="Tramo", ylabel="Default rate (%)")

    for bar, count in zip(bars, counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3,
            f"n={count:,}", ha="center", fontsize=8
        )

    plt.suptitle("CreditRisk360 · Scorecard Logística", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "scorecard_distribution.png", dpi=150)
    plt.close()

    # ================================
    # SUMMARY TABLE
    # ================================

    summary = pd.DataFrame({
        "n":            counts,
        "default_rate": default_rate.round(1),
        "pct_total":    (counts / counts.sum() * 100).round(1)
    })

    summary.to_csv(OUTPUT_DIR / "scorecard_summary.csv")
    print("Scorecard summary guardado ✓")

    # ================================
    # COEFICIENTES
    # ================================

    lr_model = lr_pipeline.named_steps["lr"]
    scaler   = lr_pipeline.named_steps["scaler"]

    coef_df = pd.DataFrame({
        "feature":     FEATURES,
        "coef":        lr_model.coef_[0],
        "coef_scaled": lr_model.coef_[0] / scaler.scale_
    }).sort_values("coef", key=abs, ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(9, 6))

    colors = ["#E24B4A" if c > 0 else "#534AB7" for c in coef_df["coef"]]
    ax.barh(coef_df["feature"], coef_df["coef"], color=colors, alpha=0.85)
    ax.axvline(0, color="gray", lw=0.8)
    ax.invert_yaxis()
    ax.set(title="CreditRisk360 · Coeficientes Logística", xlabel="Coeficiente")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "scorecard_coeficientes.png", dpi=150)
    plt.close()

    print("Scorecard completed ✓")