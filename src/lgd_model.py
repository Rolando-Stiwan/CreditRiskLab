# ================================
# CreditRisk360 - LGD Model
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path

if __name__ == "__main__":

    BASE_DIR   = Path(__file__).resolve().parents[1]
    DATA_PATH  = BASE_DIR / "data" / "lgd_dataset.parquet"
    OUTPUT_DIR = BASE_DIR / "outputs"

    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': '#f8f8f8',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    # ================================
    # LOAD DATA
    # ================================

    df_def       = pd.read_parquet(DATA_PATH)
    df_def['term'] = df_def['term'].str.strip()

    # ================================
    # LGD SEGMENTATION
    # ================================

    lgd_grade_term = (
        df_def.groupby(['grade', 'term'])['lgd']
        .agg(['mean', 'std', 'count', 'median'])
        .reset_index()
    )
    lgd_grade_term.columns = ['grade', 'term', 'lgd_mean', 'lgd_std', 'n', 'lgd_median']

    lgd_grade = (
        df_def.groupby('grade')['lgd']
        .agg(['mean', 'std', 'count'])
        .reset_index()
    )
    lgd_grade.columns = ['grade', 'lgd_mean', 'lgd_std', 'n']

    lgd_global = df_def['lgd'].mean()
    print("LGD global:", lgd_global)

    # ================================
    # ASSIGN LGD ESTIMATION
    # ================================

    df_def = df_def.merge(
        lgd_grade_term[['grade', 'term', 'lgd_mean']].rename(
            columns={'lgd_mean': 'lgd_estimated'}
        ),
        on=['grade', 'term'],
        how='left'
    )

    lgd_map = lgd_grade.set_index('grade')['lgd_mean'].to_dict()

    df_def.loc[df_def['lgd_estimated'].isna(), 'lgd_estimated'] = (
        df_def['grade'].map(lgd_map)
    )
    df_def['lgd_estimated'] = df_def['lgd_estimated'].fillna(lgd_global)

    # ================================
    # EVALUATION
    # ================================

    df_def['issue_d_dt'] = pd.to_datetime(df_def['issue_d'], format='%b-%Y', errors='coerce')
    cutoff    = pd.Timestamp('2016-01-01')
    test_mask = df_def['issue_d_dt'] >= cutoff

    lgd_actual = df_def.loc[test_mask, 'lgd']
    lgd_pred   = df_def.loc[test_mask, 'lgd_estimated']

    mae = mean_absolute_error(lgd_actual, lgd_pred)
    r2  = r2_score(lgd_actual, lgd_pred)

    print(f"MAE : {mae:.4f}")
    print(f"R2  : {r2:.4f}")
    print("Nota: R2 bajo es esperado en estimador actuarial por segmentos (no predictivo).")

    # ================================
    # PLOTS
    # ================================

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle('CreditRisk360 — LGD Model', fontsize=14, fontweight='bold')

    # Grade plot
    ax     = axes[0]
    grades = lgd_grade.sort_values('grade')
    bars   = ax.bar(
        grades['grade'], grades['lgd_mean'],
        color=plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(grades)))
    )
    for bar, val in zip(bars, grades['lgd_mean']):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height(), f"{val:.3f}",
                ha='center', va='bottom', fontsize=8)
    ax.set_title("LGD por grade")
    ax.set_ylim(0, 1)

    # Heatmap
    ax    = axes[1]
    pivot = lgd_grade_term.pivot(index='grade', columns='term', values='lgd_mean')
    im    = ax.imshow(pivot.values, cmap='RdYlGn_r', aspect='auto')

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha='center', va='center', fontsize=8)

    ax.set_title("LGD grade x term")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Real vs Estimado
    ax = axes[2]
    ax.hist(lgd_actual, bins=60, alpha=0.6, label="Real")
    ax.hist(lgd_pred,   bins=60, alpha=0.4, label="Estimado")
    ax.set_title(f"Real vs Estimado\nMAE={mae:.4f}, R2={r2:.4f}")
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lgd_model.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ================================
    # SAVE OUTPUTS
    # ================================

    lgd_grade_term.to_csv(OUTPUT_DIR / "lgd_grade_term.csv", index=False)
    lgd_grade.to_csv(OUTPUT_DIR / "lgd_grade.csv", index=False)
    df_def[['lgd', 'lgd_estimated']].to_parquet(OUTPUT_DIR / "lgd_predictions.parquet")

    print("LGD pipeline completed ✓")