"""
train.py
--------
Train the final tuned XGBoost model used for deployment simulation.

Outputs
-------
- data/processed/merged_dataset.csv
- data/processed/engineered_dataset.csv
- deployment/oil_model.pkl
- deployment/last_known_data.csv
- reports/figures/actual_vs_predicted.png

The deployed model matches the final notebook choice:
XGBoost: Price + GPR (Full Lags), target = Brent_change.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import build_merged_dataset
from features import engineer_features, FINAL_FEATURES, GPR_FEATURES, TARGET


BRENT_PATH = "data/raw/RBRTEd.xls"
PRODUCTION_PATH = "data/raw/oil-production-by-country.csv"
GPR_PATH = "data/raw/data_gpr_export.xls"

PROCESSED_DIR = "data/processed"
MERGED_OUT = os.path.join(PROCESSED_DIR, "merged_dataset.csv")
ENGINEERED_OUT = os.path.join(PROCESSED_DIR, "engineered_dataset.csv")

DEPLOYMENT_DIR = "deployment"
MODEL_PATH = os.path.join(DEPLOYMENT_DIR, "oil_model.pkl")
STATE_PATH = os.path.join(DEPLOYMENT_DIR, "last_known_data.csv")

FIGURES_DIR = "reports/figures"
FIGURE_PATH = os.path.join(FIGURES_DIR, "actual_vs_predicted.png")

TRAIN_SPLIT = 0.80
MODEL_FEATURES = FINAL_FEATURES + GPR_FEATURES

# Final tuned notebook params for: XGBoost: Price + GPR (Full Lags)
BEST_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=3,
    subsample=1.0,
    colsample_bytree=0.9,
    random_state=42,
    verbosity=0,
)


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    model = XGBRegressor(**BEST_PARAMS)
    model.fit(X_train, y_train)
    return model


def evaluate(model: XGBRegressor, X: pd.DataFrame, y: pd.Series, label: str):
    preds = model.predict(X)
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))

    print(f"\n-- {label} --")
    print(f"R2:   {r2:.4f}")
    print(f"MAE:  {mae:.4f} USD/barrel")
    print(f"RMSE: {rmse:.4f} USD/barrel")
    return preds, r2, mae, rmse


def plot_predictions(test: pd.DataFrame, preds: np.ndarray, save_path: str) -> None:
    plt.figure(figsize=(14, 5))
    plt.plot(test.index, test[TARGET].values, label="Actual", color="black", linewidth=1.5)
    plt.plot(test.index, preds, label="Predicted", color="steelblue", linestyle="--", linewidth=1.2)
    plt.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    plt.title("Actual vs Predicted Monthly Brent Change - Test Set")
    plt.ylabel("Brent Change (USD/barrel)")
    plt.xlabel("Date")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Figure saved: {save_path}")


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(DEPLOYMENT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 55)
    print("  Oil Market Nowcasting - Training Pipeline")
    print("=" * 55)

    print("\n[1/5] Building merged dataset...")
    df_raw = build_merged_dataset(BRENT_PATH, PRODUCTION_PATH, GPR_PATH)
    df_raw.to_csv(MERGED_OUT)
    print(f"Saved merged dataset: {MERGED_OUT}")

    print("\n[2/5] Engineering features...")
    df = engineer_features(df_raw)
    df.to_csv(ENGINEERED_OUT)
    print(f"Saved engineered dataset: {ENGINEERED_OUT}")
    print(f"Ready: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Feature count: {len(MODEL_FEATURES)}")

    split_idx = int(len(df) * TRAIN_SPLIT)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()

    print("\n[3/5] Train/test split")
    print(f"Train: {train.index.min().date()} -> {train.index.max().date()} ({len(train)} months)")
    print(f"Test:  {test.index.min().date()} -> {test.index.max().date()} ({len(test)} months)")

    X_train = train[MODEL_FEATURES]
    y_train = train[TARGET]
    X_test = test[MODEL_FEATURES]
    y_test = test[TARGET]

    print("\n[4/5] Training tuned XGBoost: Price + GPR (Full Lags)...")
    model = train_model(X_train, y_train)

    print("\n[5/5] Evaluation")
    _, r2_train, _, _ = evaluate(model, X_train, y_train, "Train")
    test_preds, r2_test, mae, rmse = evaluate(model, X_test, y_test, "Test")

    if r2_train - r2_test > 0.15:
        print(f"Warning: possible overfitting (train-test R2 gap = {r2_train - r2_test:.4f})")

    plot_predictions(test, test_preds, FIGURE_PATH)

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved: {MODEL_PATH}")

    state_cols = MODEL_FEATURES + ["Brent_Price", TARGET]
    state = df[state_cols].tail(12)
    state.to_csv(STATE_PATH)
    print(f"State saved: {STATE_PATH} ({len(state)} rows)")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
