# ================================
# CreditRisk360 - Monte Carlo
# ================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import time
import gc
from pathlib import Path

if __name__ == "__main__":

    np.random.seed(42)

    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor':   'white',
        'axes.grid':        True,
        'grid.alpha':       0.3,
        'font.size':        11,
    })

    BASE_DIR   = Path(__file__).resolve().parents[1]
    DATA_DIR   = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR / "outputs"

    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # ================================
    # LOAD DATA
    # ================================

    df = pd.read_parquet(DATA_DIR / "expected_loss.parquet")

    print(f"Shape          : {df.shape}")
    print(f"Nulls totales  : {df.isnull().sum().sum()}")
    print(f"PD  media      : {df['pd_score'].mean():.4f}")
    print(f"LGD media      : {df['lgd_estimated'].mean():.4f}")
    print(f"EAD media      : ${df['ead'].mean():>10,.0f}")
    print(f"EL  total      : ${df['el'].sum():>10,.0f}")
    print(f"EL/EAD ratio   : {df['el'].sum()/df['ead'].sum():.4f}")

    # ================================
    # PARÁMETROS
    # ================================

    N_SIMS   = 100_000
    GRADES   = ['A','B','C','D','E','F','G']
    N_GRADES = len(GRADES)
    grade_idx = {g: i for i, g in enumerate(GRADES)}

    rho_intra = np.array([0.20, 0.18, 0.15, 0.13, 0.12, 0.10, 0.08])
    rho_inter = 0.05

    # rho_inter llena la matriz; fill_diagonal sobreescribe con rho_intra
    corr_matrix = np.full((N_GRADES, N_GRADES), rho_inter)
    np.fill_diagonal(corr_matrix, rho_intra)
    corr_matrix = (corr_matrix + corr_matrix.T) / 2

    eigenvalues = np.linalg.eigvals(corr_matrix)
    print(f"Valor propio mínimo: {eigenvalues.min():.4f}")

    pd_arr  = df['pd_score'].values
    lgd_arr = df['lgd_estimated'].values
    ead_arr = df['ead'].values

    g_arr     = df['grade'].map(grade_idx).values.astype(int)
    rho_arr   = rho_intra[g_arr]
    threshold = norm.ppf(pd_arr)
    L         = np.linalg.cholesky(corr_matrix)
    N_LOANS   = len(df)

    print(f"Préstamos : {N_LOANS:,} · Simulaciones : {N_SIMS:,}")

    # ================================
    # MONTECARLO
    # ================================

    BLOCK_SIZE       = 500
    n_blocks         = N_SIMS // BLOCK_SIZE
    portfolio_losses = np.zeros(N_SIMS)

    t0 = time.time()

    for b in range(n_blocks):
        start  = b * BLOCK_SIZE
        end    = start + BLOCK_SIZE

        Z_raw  = np.random.randn(BLOCK_SIZE, N_GRADES)
        Z_corr = Z_raw @ L.T
        Z_loan = Z_corr[:, g_arr]
        eps    = np.random.randn(BLOCK_SIZE, N_LOANS)

        X           = np.sqrt(rho_arr) * Z_loan + np.sqrt(1 - rho_arr) * eps
        defaults    = X < threshold
        loss_matrix = defaults * (lgd_arr * ead_arr)

        portfolio_losses[start:end] = loss_matrix.sum(axis=1)

        del Z_raw, Z_corr, Z_loan, eps, X, defaults, loss_matrix
        gc.collect()

        if (b + 1) % 50 == 0:
            print(f"Bloque {b+1}/{n_blocks} - {time.time()-t0:.1f}s")

    print(f"\nSimulación completada en {time.time()-t0:.1f}s")

    # ================================
    # MÉTRICAS
    # ================================

    EL_analitico  = df['el'].sum()
    EL_simulado   = portfolio_losses.mean()
    EAD_total     = df['ead'].sum()

    VaR_99        = np.percentile(portfolio_losses, 99)
    VaR_999       = np.percentile(portfolio_losses, 99.9)
    ES_975        = portfolio_losses[portfolio_losses > np.percentile(portfolio_losses, 97.5)].mean()
    ES_99         = portfolio_losses[portfolio_losses > VaR_99].mean()
    Capital_econ  = VaR_99 - EL_analitico
    Capital_ratio = Capital_econ / EAD_total

    print(f"EL analítico : ${EL_analitico:,.0f}")
    print(f"EL simulado  : ${EL_simulado:,.0f}")
    print(f"VaR 99%      : ${VaR_99:,.0f}")
    print(f"VaR 99.9%    : ${VaR_999:,.0f}")
    print(f"CVaR 99%     : ${ES_99:,.0f}")
    print(f"Capital Econ : ${Capital_econ:,.0f}")

    # ================================
    # PLOT DISTRIBUCIÓN
    # ================================

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    ax1.hist(portfolio_losses / 1e6, bins=200, color='#378ADD', alpha=0.7,
             edgecolor='none', density=True)
    for val, label, color, ls in [
        (EL_analitico, f'EL ${EL_analitico/1e6:.0f}M',  '#1D9E75', '-'),
        (VaR_99,       f'VaR 99% ${VaR_99/1e6:.0f}M',   '#D85A30', '--'),
        (ES_99,        f'CVaR 99% ${ES_99/1e6:.0f}M',    '#993C1D', ':'),
    ]:
        ax1.axvline(val/1e6, color=color, lw=2, ls=ls, label=label)
    ax1.legend(fontsize=9)
    ax1.set_title("Distribución pérdidas")
    ax1.set_xlabel("Pérdida ($M)")
    ax1.set_ylabel("Densidad")

    ax2 = axes[1]
    tail_losses = portfolio_losses[portfolio_losses > np.percentile(portfolio_losses, 95)]
    ax2.hist(tail_losses / 1e6, bins=100, color='#D85A30', alpha=0.7, edgecolor='none')
    ax2.axvline(VaR_99  / 1e6, color='#993C1D', lw=2, ls='--', label=f'VaR 99% ${VaR_99/1e6:.0f}M')
    ax2.axvline(VaR_999 / 1e6, color='#712B13', lw=2, ls=':',  label=f'VaR 99.9% ${VaR_999/1e6:.0f}M')
    ax2.legend(fontsize=9)
    ax2.set_title("Tail Risk")
    ax2.set_xlabel("Pérdida ($M)")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mc_distribution.png", dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    # ================================
    # RIESGO POR GRADE
    # ================================

    results = []
    for g in GRADES:
        el_g  = df[df['grade'] == g]['el'].sum()
        ead_g = df[df['grade'] == g]['ead'].sum()
        results.append({"Grade": g, "EL": el_g, "EAD": ead_g, "EL/EAD": el_g / ead_g})

    pd.DataFrame(results).to_csv(DATA_DIR / "risk_by_grade.csv", index=False)

    # ================================
    # STRESS TEST
    # ================================

    stress_scenarios = [
        {"scenario": "base",    "mult": 1.0},
        {"scenario": "adverse", "mult": 1.5},
        {"scenario": "severe",  "mult": 2.0},
    ]

    stress_results = []

    for row in stress_scenarios:
        pd_s = np.clip(pd_arr * row["mult"], 0, 0.9999)
        thr  = norm.ppf(pd_s)

        N_STRESS        = 50_000
        n_blocks_stress = N_STRESS // BLOCK_SIZE
        losses          = np.zeros(N_STRESS)

        for i in range(n_blocks_stress):
            Z   = np.random.randn(BLOCK_SIZE, N_GRADES) @ L.T
            Z_l = Z[:, g_arr]
            eps = np.random.randn(BLOCK_SIZE, N_LOANS)
            X   = np.sqrt(rho_arr) * Z_l + np.sqrt(1 - rho_arr) * eps
            d   = X < thr
            losses[i*BLOCK_SIZE:(i+1)*BLOCK_SIZE] = (d * (lgd_arr * ead_arr)).sum(axis=1)
            del Z, Z_l, eps, X, d
            gc.collect()

        stress_results.append({
            "scenario": row["scenario"],
            "EL":       losses.mean(),
            "VaR99":    np.percentile(losses, 99),
            "CVaR99":   losses[losses > np.percentile(losses, 99)].mean(),
        })

    df_stress = pd.DataFrame(stress_results)
    df_stress.to_csv(DATA_DIR / "stress_results.csv", index=False)

    # ================================
    # STRESS PLOT
    # ================================

    fig, ax = plt.subplots(figsize=(9, 4))
    x, w = np.arange(len(df_stress)), 0.25

    ax.bar(x - w, df_stress['EL'],     w, label='EL',       color='#378ADD')
    ax.bar(x,     df_stress['VaR99'],  w, label='VaR 99%',  color='#D85A30')
    ax.bar(x + w, df_stress['CVaR99'], w, label='CVaR 99%', color='#993C1D')
    ax.set_xticks(x)
    ax.set_xticklabels(df_stress['scenario'])
    ax.set_title('Stress Testing — EL, VaR y CVaR por escenario')
    ax.set_ylabel('$')
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "stress_testing.png", dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    # ================================
    # SAVE METRICS
    # ================================

    pd.DataFrame([
        {'metric': 'EL_analitico',      'value_usd': EL_analitico, 'value_pct_ead': EL_analitico/EAD_total},
        {'metric': 'EL_simulado',       'value_usd': EL_simulado,  'value_pct_ead': EL_simulado/EAD_total},
        {'metric': 'VaR_99',            'value_usd': VaR_99,       'value_pct_ead': VaR_99/EAD_total},
        {'metric': 'VaR_999',           'value_usd': VaR_999,      'value_pct_ead': VaR_999/EAD_total},
        {'metric': 'CVaR_975',          'value_usd': ES_975,       'value_pct_ead': ES_975/EAD_total},
        {'metric': 'CVaR_99',           'value_usd': ES_99,        'value_pct_ead': ES_99/EAD_total},
        {'metric': 'Capital_Economico', 'value_usd': Capital_econ, 'value_pct_ead': Capital_ratio},
    ]).to_csv(DATA_DIR / "risk_metrics_mc.csv", index=False)

    pd.DataFrame([{
        'EL': EL_analitico, 'VaR_99': VaR_99,
        'VaR_999': VaR_999, 'ES_99': ES_99, 'Capital': Capital_econ,
    }]).to_csv(OUTPUT_DIR / "out_metrics.csv", index=False)

    print("MÉTRICAS GUARDADAS ✓")