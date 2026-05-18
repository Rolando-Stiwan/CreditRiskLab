# ================================
# CreditRisk360 - Expected Loss
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import joblib
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV

if __name__ == "__main__":

    BASE_DIR   = Path(__file__).resolve().parents[1]
    DATA_DIR   = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR / "outputs"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': '#f8f8f8',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    # ================================
    # LOAD MODELS / DATA
    # ================================

    xgb_model = joblib.load(BASE_DIR / 'models' / 'xgb_creditrisk.pkl')

    df_train  = pd.read_parquet(DATA_DIR / 'train_processed.parquet')
    df_test   = pd.read_parquet(DATA_DIR / 'test_processed.parquet')
    df_eda    = pd.read_parquet(DATA_DIR / 'creditrisk360_eda.parquet')
    lgd_table = pd.read_csv(OUTPUT_DIR / 'lgd_grade_term.csv')

    # ================================
    # CALIBRACIÓN ISOTÓNICA
    # ================================

    feature_cols = [c for c in df_train.columns if c != 'default']

    X_train = df_train[feature_cols]
    y_train = df_train['default']
    X_test  = df_test[feature_cols]

    calibrated = CalibratedClassifierCV(xgb_model, method='isotonic', cv='prefit')
    calibrated.fit(X_train, y_train)

    joblib.dump(calibrated, BASE_DIR / 'models' / 'xgb_creditrisk_calibrated.pkl')
    print("Modelo calibrado guardado ✓")

    # ================================
    # PD SCORES
    # ================================

    pd_scores = calibrated.predict_proba(X_test)[:, 1]

    print(f"PD media sin calibrar: {xgb_model.predict_proba(X_test)[:, 1].mean():.4f}")
    print(f"PD media calibrada:    {pd_scores.mean():.4f}")
    print(f"Default rate real:     {df_test['default'].mean():.4f}")

    # ================================
    # ALIGN DATASET
    # ================================

    df_eda_test = df_eda[df_eda['issue_year'] > 2016].reset_index(drop=True).copy()
    df_eda_test['term_clean'] = df_eda_test['term'].str.strip()

    assert len(df_eda_test) == len(df_test), \
        f"Mismatch: eda={len(df_eda_test)} vs test={len(df_test)}"

    # ================================
    # EAD
    # ================================

    DEFAULT_STATUS = [
        'Charged Off',
        'Late (31-120 days)',
        'Does not meet the credit policy. Status:Charged Off'
    ]

    mask_default         = df_eda_test['loan_status'].isin(DEFAULT_STATUS)
    df_eda_test['ead']   = df_eda_test['funded_amnt'].copy()

    df_eda_test.loc[mask_default, 'ead'] = (
        df_eda_test.loc[mask_default, 'funded_amnt']
        - df_eda_test.loc[mask_default, 'total_rec_prncp']
    ).clip(lower=0)

    print(f"EAD media: ${df_eda_test['ead'].mean():,.2f}")

    # ================================
    # LGD ESTIMATION
    # ================================

    lgd_table['term_clean'] = lgd_table['term'].str.strip()
    lgd_map = lgd_table.set_index(['grade', 'term_clean'])['lgd_mean'].to_dict()

    df_eda_test['lgd_estimated'] = (
        df_eda_test.set_index(['grade', 'term_clean'])
        .index.map(lgd_map)
    )

    lgd_grade_map = lgd_table.groupby('grade')['lgd_mean'].mean().to_dict()
    mask_nan      = df_eda_test['lgd_estimated'].isna()

    df_eda_test.loc[mask_nan, 'lgd_estimated'] = (
        df_eda_test.loc[mask_nan, 'grade'].map(lgd_grade_map)
    )

    lgd_global                   = lgd_table['lgd_mean'].mean()
    df_eda_test['lgd_estimated'] = df_eda_test['lgd_estimated'].fillna(lgd_global)

    print(f"NaN lgd_estimated restantes: {df_eda_test['lgd_estimated'].isna().sum()}")
    print(f"LGD media: {df_eda_test['lgd_estimated'].mean():.4f}")

    # ================================
    # EXPECTED LOSS
    # ================================

    df_eda_test['pd_score'] = pd_scores
    df_eda_test['el']       = df_eda_test['pd_score'] * df_eda_test['lgd_estimated'] * df_eda_test['ead']
    df_eda_test['el_rate']  = df_eda_test['pd_score'] * df_eda_test['lgd_estimated']

    print(f"\nEL total: ${df_eda_test['el'].sum():>15,.0f}")
    print(f"EL/EAD:   {df_eda_test['el'].sum() / df_eda_test['ead'].sum():.4f}")

    # ================================
    # SEGMENT ANALYSIS
    # ================================

    el_grade = df_eda_test.groupby('grade').agg(
        pd_media=('pd_score','mean'), lgd_media=('lgd_estimated','mean'),
        ead_media=('ead','mean'), el_media=('el','mean'),
        el_total=('el','sum'), n=('el','count')
    ).reset_index()
    el_grade['el_rate'] = el_grade['pd_media'] * el_grade['lgd_media']

    el_term = df_eda_test.groupby('term_clean').agg(
        pd_media=('pd_score','mean'), lgd_media=('lgd_estimated','mean'),
        ead_media=('ead','mean'), el_media=('el','mean'),
        el_total=('el','sum'), n=('el','count')
    ).reset_index()

    # ================================
    # VINTAGE
    # ================================

    df_eda_test['issue_d_dt'] = pd.to_datetime(df_eda_test['issue_d'], errors='coerce')
    df_eda_test['vintage']    = df_eda_test['issue_d_dt'].dt.year

    el_vintage = df_eda_test.groupby('vintage').agg(
        pd_media=('pd_score','mean'),
        el_total=('el','sum'),
        n=('el','count')
    ).reset_index()

    # ================================
    # PLOTS
    # ================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Expected Loss = PD × LGD × EAD', fontsize=14, fontweight='bold')

    axes[0, 0].bar(el_grade['grade'], el_grade['el_rate'] * 100,
                   color=plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(el_grade))))
    axes[0, 0].set_title('EL rate por grade')
    axes[0, 0].set_ylabel('EL rate (%)')

    x = np.arange(len(el_grade))
    axes[0, 1].bar(x, el_grade['pd_media'],  label='PD')
    axes[0, 1].bar(x, el_grade['lgd_media'], bottom=el_grade['pd_media'], label='LGD')
    axes[0, 1].set_title('PD y LGD por grade')
    axes[0, 1].legend()

    axes[1, 0].bar(el_vintage['vintage'], el_vintage['el_total'] / 1e6, color='#534AB7')
    axes[1, 0].set_title('EL total por vintage (MM USD)')
    axes[1, 0].set_ylabel('EL ($M)')

    axes[1, 1].hist(df_eda_test['el'], bins=80, color='#D85A30', alpha=0.85)
    axes[1, 1].set_title('Distribución EL por préstamo')
    axes[1, 1].set_xlabel('Expected Loss ($)')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '08_expected_loss.png', dpi=150)
    plt.close()

    # ================================
    # SAVE OUTPUTS
    # ================================

    df_eda_test.to_parquet(DATA_DIR / 'expected_loss.parquet', index=False)
    el_grade.to_csv(DATA_DIR / 'el_by_grade.csv',     index=False)
    el_vintage.to_csv(DATA_DIR / 'el_by_vintage.csv', index=False)

    print("\nExpected Loss pipeline completed ✔")