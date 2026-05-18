# ================================
# CreditRisk360 - Model Training
# ================================

import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from pathlib import Path

if __name__ == "__main__":

    BASE_DIR  = Path(__file__).resolve().parent.parent
    DATA_DIR  = BASE_DIR / "data"
    MODEL_DIR = BASE_DIR / "models"

    os.makedirs(MODEL_DIR, exist_ok=True)

    train = pd.read_parquet(DATA_DIR / "train_processed.parquet")
    test  = pd.read_parquet(DATA_DIR / "test_processed.parquet")

    TARGET   = "default"
    FEATURES = [c for c in train.columns if c != TARGET]

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test,  y_test  = test[FEATURES],  test[TARGET]

    print(f"X_train : {X_train.shape}")
    print(f"X_test  : {X_test.shape}")
    print(f"Default rate train : {y_train.mean():.1%}")
    print(f"Default rate test  : {y_test.mean():.1%}")

    # ================================
    # LOGISTIC REGRESSION
    # ================================

    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=0.1, max_iter=1000,
            random_state=42, class_weight="balanced"
        ))
    ])

    lr_pipeline.fit(X_train, y_train)
    lr_proba = lr_pipeline.predict_proba(X_test)[:, 1]

    joblib.dump(lr_pipeline, MODEL_DIR / "lr_baseline.pkl")
    print("Logistic Regression trained ✓")

    # ================================
    # XGBOOST
    # ================================

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"scale_pos_weight : {scale_pos_weight:.2f}")

    val_size    = int(len(X_train) * 0.15)
    X_val       = X_train.iloc[-val_size:]
    y_val       = y_train.iloc[-val_size:]
    X_train_xgb = X_train.iloc[:-val_size]
    y_train_xgb = y_train.iloc[:-val_size]

    print(f"X_train_xgb : {X_train_xgb.shape}")
    print(f"X_val       : {X_val.shape}")

    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1
    )

    xgb_model.fit(
        X_train_xgb, y_train_xgb,
        eval_set=[(X_val, y_val)],
        verbose=50
    )

    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]

    joblib.dump(xgb_model, MODEL_DIR / "xgb_creditrisk.pkl")
    print("XGBoost trained ✓")

    # ================================
    # SAVE OUTPUTS
    # ================================

    np.save(DATA_DIR / "lr_proba.npy",  lr_proba)
    np.save(DATA_DIR / "xgb_proba.npy", xgb_proba)
    np.save(DATA_DIR / "y_test.npy",    y_test.values)

    print("Probabilities saved ✓")
    print("MODEL PIPELINE COMPLETED ✓")