## ================================
# CreditRisk360 - Fase 1 EDA
# ================================

from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

if __name__ == "__main__":

    # ================================
    # CONFIGURACIÓN
    # ================================

    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_PATH = BASE_DIR.parent / "accepted_2007_to_2018Q4.csv"
    OUTPUT_DIR = BASE_DIR / "outputs"
    DATA_DIR = BASE_DIR / "data"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # ================================
    # COLUMNAS
    # ================================

    cols_target = [
        'id', 'loan_amnt', 'funded_amnt', 'term',
        'int_rate', 'installment', 'issue_d', 'loan_status'
    ]

    cols_borrower = [
        'grade', 'sub_grade', 'emp_length', 'home_ownership',
        'annual_inc', 'verification_status', 'purpose',
        'dti', 'delinq_2yrs', 'earliest_cr_line',
        'fico_range_low', 'fico_range_high',
        'inq_last_6mths', 'mths_since_last_delinq',
        'open_acc', 'pub_rec', 'revol_bal',
        'revol_util', 'total_acc', 'application_type',
        'mort_acc', 'pub_rec_bankruptcies'
    ]

    cols_performance = [
        'out_prncp', 'total_pymnt', 'total_rec_prncp',
        'total_rec_int', 'recoveries', 'total_rec_late_fee',
        'collection_recovery_fee', 'last_pymnt_amnt'
    ]

    cols_selected = cols_target + cols_borrower + cols_performance

    # ================================
    # CARGA + MUESTREO ESTRATIFICADO
    # ================================

    print("Loading loan_status...")

    df_status = pd.read_csv(
        DATA_PATH,
        usecols=['loan_status'],
        low_memory=False
    )

    model_states = [
        'Fully Paid', 'Charged Off', 'Default',
        'Does not meet the credit policy. Status:Fully Paid',
        'Does not meet the credit policy. Status:Charged Off',
        'Late (31-120 days)', 'Late (16-30 days)'
    ]

    mask     = df_status['loan_status'].isin(model_states)
    df_model = df_status[mask]

    sample_idx = (
        df_model
        .groupby('loan_status', group_keys=False)
        .apply(lambda x: x.sample(frac=0.40, random_state=42), include_groups=False)
        .index
    )

    del df_status, df_model

    print("Loading final sample...")

    df_full = pd.read_csv(DATA_PATH, usecols=cols_selected, low_memory=False)
    df      = df_full.loc[df_full.index.isin(sample_idx)].reset_index(drop=True)

    del df_full
    print(df.shape)

    # ================================
    # TARGET VARIABLE
    # ================================

    default_states = [
        'Charged Off', 'Default',
        'Does not meet the credit policy. Status:Charged Off',
        'Late (31-120 days)', 'Late (16-30 days)'
    ]

    df['default']    = df['loan_status'].isin(default_states).astype(int)
    df['issue_d']    = pd.to_datetime(df['issue_d'], format='%b-%Y')
    df['issue_year'] = df['issue_d'].dt.year

    print(f"Total loans:  {len(df):,}")
    print(f"Default rate: {df['default'].mean():.2%}")

    # ================================
    # CLEAN DTI
    # ================================

    dti_clean = df[(df['dti'] <= 100) & (df['dti'].notnull())].copy()
    dti_clean['dti_tramo'] = pd.cut(
        dti_clean['dti'],
        bins=[0,5,10,15,20,25,30,35,40,50,100],
        labels=['0-5','5-10','10-15','15-20','20-25','25-30','30-35','35-40','40-50','50+']
    )

    # ================================
    # PLOTS
    # ================================

    # Grade
    grade_stats = df.groupby('grade')['default'].mean().reset_index()
    plt.figure(figsize=(10, 5))
    plt.bar(grade_stats['grade'], grade_stats['default'] * 100)
    plt.title("Default Rate by Grade")
    plt.ylabel("Default %")
    plt.savefig(OUTPUT_DIR / "grade_default.png", bbox_inches='tight')
    plt.close()

    # DTI
    dti_stats = dti_clean.groupby('dti_tramo', observed=True)['default'].mean().reset_index()
    plt.figure(figsize=(10, 5))
    plt.bar(dti_stats['dti_tramo'].astype(str), dti_stats['default'] * 100)
    plt.xticks(rotation=45)
    plt.title("Default Rate by DTI")
    plt.ylabel("Default %")
    plt.savefig(OUTPUT_DIR / "dti_default.png", bbox_inches='tight')
    plt.close()

    # FICO
    df['fico_tramo'] = pd.cut(
        df['fico_range_low'],
        bins=[610,640,660,680,700,720,740,770,850],
        labels=['610-640','640-660','660-680','680-700','700-720','720-740','740-770','770+']
    )
    fico_stats = df.groupby('fico_tramo', observed=True)['default'].mean().reset_index()
    plt.figure(figsize=(10, 5))
    plt.bar(fico_stats['fico_tramo'].astype(str), fico_stats['default'] * 100)
    plt.xticks(rotation=45)
    plt.title("Default Rate by FICO")
    plt.ylabel("Default %")
    plt.savefig(OUTPUT_DIR / "fico_default.png", bbox_inches='tight')
    plt.close()

    # Purpose
    purpose_stats = df.groupby('purpose')['default'].mean().sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    purpose_stats.head(15).plot(kind='barh')
    plt.title("Default Rate by Purpose")
    plt.savefig(OUTPUT_DIR / "purpose_default.png", bbox_inches='tight')
    plt.close()

    # Year
    year_stats = df.groupby('issue_year')['default'].mean().reset_index()
    plt.figure(figsize=(10, 5))
    plt.bar(year_stats['issue_year'], year_stats['default'] * 100)
    plt.title("Default Rate by Year")
    plt.ylabel("Default %")
    plt.savefig(OUTPUT_DIR / "year_default.png", bbox_inches='tight')
    plt.close()

    # ================================
    # SAVE DATASET
    # ================================

    df.to_parquet(DATA_DIR / "creditrisk360_eda.parquet", index=False)
    print("EDA pipeline completed successfully")