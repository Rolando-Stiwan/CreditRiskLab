from pathlib import Path
import pandas as pd
import numpy as np

if __name__ == "__main__":

    # ================================
    # PATHS
    # ================================

    BASE_DIR  = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "creditrisk360_eda.parquet"
    OUTPUT_DIR = BASE_DIR / "data"

    df     = pd.read_parquet(DATA_PATH)
    TARGET = "default"

    FEATURES_ORDINAL = ["grade", "sub_grade", "term", "emp_length"]
    FEATURES_NUMERIC = [
        "fico_range_low", "int_rate", "dti", "revol_util",
        "annual_inc", "open_acc", "delinq_2yrs", "inq_last_6mths",
        "pub_rec", "mort_acc", "pub_rec_bankruptcies",
        "mths_since_last_delinq", "never_delinq"
    ]
    FEATURES_NOMINAL = ["purpose", "home_ownership", "verification_status"]

    df["emp_length"]          = df["emp_length"].fillna("unknown")
    df["mort_acc"]            = df["mort_acc"].fillna(0)
    df["pub_rec_bankruptcies"]= df["pub_rec_bankruptcies"].fillna(0)
    df["mths_since_last_delinq"] = df["mths_since_last_delinq"].fillna(999)
    df["never_delinq"]        = (df["mths_since_last_delinq"] == 999).astype(int)

    cutoff_year = 2016
    train_mask  = df["issue_year"] <= cutoff_year

    COLS_MEDIAN   = ["dti","revol_util","annual_inc","open_acc","delinq_2yrs","inq_last_6mths","pub_rec"]
    train_medians = df.loc[train_mask, COLS_MEDIAN].median()

    for col in COLS_MEDIAN:
        df[col] = df[col].fillna(train_medians[col])

    grade_order    = list("ABCDEFG")
    subgrade_order = [f"{g}{n}" for g in grade_order for n in range(1, 6)]
    term_order     = [" 36 months", " 60 months"]
    emp_order      = [
        "< 1 year","1 year","2 years","3 years","4 years",
        "5 years","6 years","7 years","8 years","9 years","10+ years","unknown"
    ]

    df["grade_enc"]      = df["grade"].map({g: i for i, g in enumerate(grade_order)})
    df["sub_grade_enc"]  = df["sub_grade"].map({sg: i for i, sg in enumerate(subgrade_order)})
    df["term_enc"]       = df["term"].map({t: i for i, t in enumerate(term_order)})
    df["emp_length_enc"] = df["emp_length"].map({e: i for i, e in enumerate(emp_order)})

    df["log_annual_inc"] = np.log1p(df["annual_inc"])
    df["log_dti"]        = np.log1p(df["dti"].clip(lower=0))
    df["revol_util"]     = df["revol_util"].clip(0, 100)

    df = pd.get_dummies(df, columns=FEATURES_NOMINAL, drop_first=True, dtype=int)

    dummy_cols = [
        c for c in df.columns
        if c.startswith(("purpose_", "home_ownership_", "verification_status_"))
    ]

    df["fico_bin"]  = pd.cut(
        df["fico_range_low"],
        bins=[0, 650, 670, 700, 720, 750, 850, 999],
        labels=[0, 1, 2, 3, 4, 5, 6]
    ).astype(int)
    df["grade_dti"] = df["grade_enc"] * df["log_dti"]

    train = df[df["issue_year"] <= cutoff_year].copy()
    test  = df[df["issue_year"] > cutoff_year].copy()

    ENCODED_FEATURES = (
        [
            "grade_enc", "sub_grade_enc", "term_enc", "emp_length_enc",
            "fico_range_low", "int_rate", "log_dti", "revol_util",
            "log_annual_inc", "open_acc", "delinq_2yrs", "inq_last_6mths",
            "pub_rec", "mort_acc", "pub_rec_bankruptcies",
            "mths_since_last_delinq", "never_delinq",
            "fico_bin", "grade_dti"
        ]
        + dummy_cols
    )

    X_train = train[ENCODED_FEATURES]
    y_train = train[TARGET]
    X_test  = test[ENCODED_FEATURES]
    y_test  = test[TARGET]

    print("NaNs train:", X_train.isnull().sum().sum())
    print("NaNs test :", X_test.isnull().sum().sum())
    print("Features:",   len(ENCODED_FEATURES))
    print("Train shape:", X_train.shape)
    print("Test shape :", X_test.shape)

    train[ENCODED_FEATURES + [TARGET]].to_parquet(OUTPUT_DIR / "train_processed.parquet", index=False)
    test[ENCODED_FEATURES + [TARGET]].to_parquet(OUTPUT_DIR / "test_processed.parquet",   index=False)

    print("Data preparation completed ✓")