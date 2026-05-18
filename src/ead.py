# ================================
# CreditRisk360 - EAD Analysis
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

if __name__ == "__main__":

    BASE_DIR   = Path(__file__).resolve().parents[1]
    DATA_DIR   = BASE_DIR / "data"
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

    df_def = pd.read_parquet(DATA_DIR / "lgd_dataset.parquet")

    # ================================
    # EAD & CCF
    # ================================

    df_def['ead'] = (df_def['funded_amnt'] - df_def['total_rec_prncp']).clip(lower=0)
    df_def['ccf'] = (df_def['ead'] / df_def['funded_amnt']).clip(0, 1)

    print("=== EAD ===")
    print(df_def['ead'].describe().round(2))
    print(f"\nEAD media / funded_amnt media: {df_def['ead'].mean() / df_def['funded_amnt'].mean():.3f}")
    print("\n=== CCF (Credit Conversion Factor) ===")
    print(df_def['ccf'].describe().round(4))

    # ================================
    # CLEAN TERM
    # ================================

    df_def['term_clean'] = df_def['term'].astype(str).str.strip()

    # ================================
    # GROUP STATS
    # ================================

    ccf_grade = df_def.groupby('grade')['ccf'].agg(['mean','std','count']).reset_index()
    ccf_grade.columns = ['grade','ccf_mean','ccf_std','n']

    ccf_term = df_def.groupby('term_clean')['ccf'].agg(['mean','std','count']).reset_index()
    ccf_term.columns = ['term','ccf_mean','ccf_std','n']

    ccf_grade_term = df_def.groupby(['grade','term_clean'])['ccf'].agg(['mean','std','count']).reset_index()
    ccf_grade_term.columns = ['grade','term','ccf_mean','ccf_std','n']

    print("\n=== CCF por Grade ===")
    print(ccf_grade.to_string(index=False))
    print("\n=== CCF por Term ===")
    print(ccf_term.to_string(index=False))
    print("\n=== CCF por Grade x Term ===")
    print(ccf_grade_term.to_string(index=False))

    ead_grade_term = df_def.groupby(['grade','term_clean'])['ead'].agg(['mean','median']).reset_index()
    print("\n=== EAD media por Grade x Term ===")
    print(ead_grade_term.to_string(index=False))

    # ================================
    # PLOTS
    # ================================

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle('CreditRisk360 — EAD Analysis', fontsize=14, fontweight='bold')

    # Distribución EAD
    ax = axes[0]
    ax.hist(df_def['ead'], bins=80, color='#534AB7', edgecolor='white', linewidth=0.3, alpha=0.85)
    ax.axvline(df_def['ead'].mean(),   color='#D85A30', lw=1.5, linestyle='--',
               label=f"Media: {df_def['ead'].mean():,.0f}")
    ax.axvline(df_def['ead'].median(), color='#1D9E75', lw=1.5, linestyle=':',
               label=f"Mediana: {df_def['ead'].median():,.0f}")
    ax.set_title('Distribución EAD')
    ax.set_xlabel('EAD (USD)')
    ax.set_ylabel('Frecuencia')
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))
    ax.legend()

    # CCF por grade
    ax     = axes[1]
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(ccf_grade)))
    bars   = ax.bar(ccf_grade['grade'], ccf_grade['ccf_mean'], color=colors, edgecolor='white')
    for bar, val in zip(bars, ccf_grade['ccf_mean']):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.002,
                f'{val:.3f}', ha='center', fontsize=9)
    ax.set_title('CCF medio por grade')
    ax.set_xlabel('Grade')
    ax.set_ylabel('CCF')

    # Scatter EAD vs funded
    ax     = axes[2]
    sample = df_def.sample(min(5000, len(df_def)), random_state=42)
    ax.scatter(sample['funded_amnt'], sample['ead'], alpha=0.15, s=5, color='#534AB7')
    max_val = df_def['funded_amnt'].max()
    ax.plot([0, max_val], [0, max_val], 'r--', lw=1)
    ax.set_title(f'EAD vs Funded Amount\nCCF medio = {df_def["ccf"].mean():.3f}')
    ax.set_xlabel('Funded Amount')
    ax.set_ylabel('EAD')
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "07_ead_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ================================
    # SAVE OUTPUTS
    # ================================

    ccf_grade_term.to_csv(DATA_DIR / "ead_ccf_table.csv", index=False)

    ead_cols = df_def[['grade', 'term_clean', 'ead', 'ccf']].copy()
    ead_cols.to_parquet(DATA_DIR / "ead_results.parquet", index=False)

    print(f"\nEAD media:           ${df_def['ead'].mean():,.2f}")
    print(f"EAD mediana:         ${df_def['ead'].median():,.2f}")
    print(f"CCF medio:           {df_def['ccf'].mean():.4f}")
    print(f"EAD total portfolio: ${df_def['ead'].sum():,.0f}")
    print("\nArchivos guardados:")
    print(" - data/ead_ccf_table.csv")
    print(" - data/ead_results.parquet")
    print(" - outputs/07_ead_analysis.png")