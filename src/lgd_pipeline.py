# ================================
# CreditRisk360 - LGD Pipeline
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

if __name__ == "__main__":

    BASE_DIR   = Path(__file__).resolve().parent.parent
    DATA_DIR   = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR / "outputs"

    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # ================================
    # LOAD DATA
    # ================================

    df = pd.read_parquet(DATA_DIR / "creditrisk360_eda.parquet")

    DEFAULT_STATUS = [
        "Charged Off",
        "Late (31-120 days)",
        "Does not meet the credit policy. Status:Charged Off"
    ]

    df_def = df[df["loan_status"].isin(DEFAULT_STATUS)].copy()

    print(f"Total dataset: {len(df):,}")
    print(f"Default loans: {len(df_def):,}")

    # ================================
    # LGD CALCULATION
    # ================================

    df_def["recovery_total"] = (
        df_def["recoveries"].fillna(0).clip(lower=0) +
        df_def["total_rec_late_fee"].fillna(0).clip(lower=0)
    )

    df_def["recovery_rate"] = (
        df_def["recovery_total"] / df_def["funded_amnt"]
    ).clip(0, 1)

    df_def["lgd"] = 1 - df_def["recovery_rate"]

    print("\n--- LGD stats ---")
    print(df_def["lgd"].describe().round(4))

    # ================================
    # LGD DISTRIBUTION PLOTS
    # ================================

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].hist(df_def["lgd"], bins=100, color="#D85A30", alpha=0.85)
    axes[0].set_title("LGD distribution")

    lgd_mid = df_def[(df_def["lgd"] > 0) & (df_def["lgd"] < 1)]["lgd"]
    axes[1].hist(lgd_mid, bins=80, color="#1D9E75", alpha=0.85)
    axes[1].set_title("LGD (0,1) region")

    mass = [
        (df_def["lgd"] == 0).mean(),
        ((df_def["lgd"] > 0) & (df_def["lgd"] < 1)).mean(),
        (df_def["lgd"] == 1).mean()
    ]
    axes[2].bar(["0", "(0,1)", "1"], mass, color=["#1D9E75","#F2A65A","#D85A30"])
    axes[2].set_title("LGD mass points")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lgd_distribution.png")
    plt.close()

    # ================================
    # SEGMENT ANALYSIS
    # ================================

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, col in zip(axes, ["grade", "purpose", "term"]):
        if col == "purpose":
            top  = df_def["purpose"].value_counts().head(8).index
            data = df_def[df_def["purpose"].isin(top)]
        else:
            data = df_def

        seg = data.groupby(col)["lgd"].mean().sort_values()
        ax.barh(seg.index.astype(str), seg.values, color="#1D9E75")
        ax.set_title(f"LGD by {col}")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lgd_by_segment.png")
    plt.close()

    # ================================
    # CORRELATIONS
    # ================================

    features_corr = ["fico_range_low","int_rate","dti","annual_inc","revol_util","open_acc"]
    corr_vals = {}

    for f in features_corr:
        mask = df_def[f].notna() & df_def["lgd"].notna()
        r, _ = stats.spearmanr(df_def.loc[mask, f], df_def.loc[mask, "lgd"])
        corr_vals[f] = r

    corr_df = pd.DataFrame.from_dict(corr_vals, orient="index", columns=["rho"]).sort_values("rho")
    print("\nCorrelations LGD:")
    print(corr_df)

    # ================================
    # FEATURE ENGINEERING
    # ================================

    df_def["had_recovery"] = (df_def["lgd"] < 1).astype(int)

    grade_map = {'A':0,'B':1,'C':2,'D':3,'E':4,'F':5,'G':6}
    df_def["grade_enc"] = df_def["grade"].map(grade_map)

    df_def["log_dti"]        = np.log1p(df_def["dti"].clip(lower=0))
    df_def["log_annual_inc"] = np.log1p(df_def["annual_inc"].clip(lower=0))
    df_def["grade_dti"]      = df_def["grade_enc"] * df_def["log_dti"]

    df_def["fico_bin"] = pd.cut(
        df_def["fico_range_low"],
        bins=[0,580,620,660,700,740,780,850],
        labels=[1,2,3,4,5,6,7]
    ).astype(float)

    # ================================
    # DUMMIES
    # ================================

    df_def = pd.get_dummies(
        df_def,
        columns=["purpose", "home_ownership", "verification_status"],
        drop_first=True
    )

    # ================================
    # FEATURE LIST
    # ================================

    base_features = [
        "grade_enc","fico_range_low","int_rate",
        "log_dti","log_annual_inc","revol_util",
        "open_acc","delinq_2yrs","inq_last_6mths",
        "pub_rec","mort_acc","pub_rec_bankruptcies",
        "grade_dti","fico_bin"
    ]

    dummy_cols   = [c for c in df_def.columns if c.startswith(("purpose_","home_ownership_","verification_status_"))]
    feature_cols = [c for c in base_features + dummy_cols if c in df_def.columns]

    print(f"Total features LGD: {len(feature_cols)}")

    # ================================
    # SAVE DATASET
    # ================================

    df_def.to_parquet(DATA_DIR / "lgd_dataset.parquet")
    print("LGD dataset saved ✓")