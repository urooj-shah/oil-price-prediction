"""
train.py
--------
Trains the final XGBoost model (Model 2: Price + GPR, Full Lags) on the
full engineered dataset, evaluates it on a held-out temporal test set,
and saves:
  - deployment/oil_model.pkl          (trained model for scoring)
  - deployment/last_known_data.csv    (last 12 rows, rolling state for score.py)
  - reports/figures/actual_vs_predicted.png

Model selection rationale
--------------------------
Model 2 (PRICE_FEATURES + GPR_FEATURES) was selected as the final model
because it achieved the highest mean CV R² (0.8089) with the lowest
variance (± 0.1437) across 5-fold walk-forward cross-validation, and
consistently outperformed Model 1 (price only) across all market regimes
in the bias analysis (crisis, normal, high volatility, low volatility).

Hyperparameters
---------------
Best parameters found via RandomizedSearchCV with TimeSeriesSplit(n_splits=5)
during the experimentation phase in the notebook. These are hardcoded here
to ensure reproducibility without re-running the search.

Usage:
    python src/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import build_merged_dataset
from features import engineer_features, FINAL_FEATURES, GPR_FEATURES, TARGET


# ── Paths ─────────────────────────────────────────────────────────────────────

BRENT_PATH      = "data/raw/RBRTEd.xls"
PRODUCTION_PATH = "data/raw/oil-production-by-country.csv"
GPR_PATH        = "data/raw/data_gpr_export.xls"

DEPLOYMENT_DIR  = "deployment"
MODEL_PATH      = os.path.join(DEPLOYMENT_DIR, "oil_model.pkl")
STATE_PATH      = os.path.join(DEPLOYMENT_DIR, "last_known_data.csv")
FIGURES_DIR     = "reports/figures"


# ── Config ────────────────────────────────────────────────────────────────────

TRAIN_SPLIT = 0.80   # 80% train, 20% test (temporal — no shuffle)

# Final model feature set: full price lags + GPR features
# This matches Model 2 from the ablation study in the notebook.
MODEL_FEATURES = FINAL_FEATURES + GPR_FEATURES

# Best hyperparameters from RandomizedSearchCV (TimeSeriesSplit, n_splits=5).
# Found during notebook experimentation — hardcoded here for reproducibility.
BEST_PARAMS = dict(
    n_estimators     = 500,
    learning_rate    = 0.05,
    max_depth        = 4,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    random_state     = 42,
    verbosity        = 0,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    """Fit XGBoost with best hyperparameters and return trained model."""
    model = XGBRegressor(**BEST_PARAMS)
    model.fit(X_train, y_train)
    return model


def evaluate(
    model: XGBRegressor,
    X: pd.DataFrame,
    y: pd.Series,
    label: str = "Evaluation",
) -> tuple:
    """
    Run model.predict and print R², MAE, RMSE.

    Returns
    -------
    preds : np.ndarray of predictions
    r2, mae, rmse : float metrics
    """
    preds = model.predict(X)
    r2    = r2_score(y, preds)
    mae   = mean_absolute_error(y, preds)
    rmse  = np.sqrt(mean_squared_error(y, preds))

    print(f"\n── {label} ──")
    print(f"  R²:   {r2:.4f}")
    print(f"  MAE:  {mae:.4f} USD/barrel")
    print(f"  RMSE: {rmse:.4f} USD/barrel")
    return preds, r2, mae, rmse


def plot_predictions(
    test: pd.DataFrame,
    preds: np.ndarray,
    save_path: str = None,
) -> None:
    """
    Plot actual vs predicted monthly price change over the test period.

    A good model should track the direction and approximate magnitude of
    changes, though crisis-period spikes are expected to be underpredicted.
    """
    plt.figure(figsize=(14, 5))
    plt.plot(test.index, test[TARGET].values,
             label="Actual",    color="black",     linewidth=1.5)
    plt.plot(test.index, preds,
             label="Predicted", color="steelblue", linestyle="--", linewidth=1.2)
    plt.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    plt.title("Actual vs Predicted Monthly Price Change — Test Set (Model 2)")
    plt.ylabel("Price Change (USD/barrel)")
    plt.xlabel("Date")
    plt.legend()
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Figure saved: {save_path}")
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(DEPLOYMENT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR,    exist_ok=True)

    # 1. Load and engineer features
    print("=" * 55)
    print("  Oil Price Prediction — Training Pipeline")
    print("=" * 55)

    print("\n[1/5] Loading and merging raw data...")
    df_raw = build_merged_dataset(BRENT_PATH, PRODUCTION_PATH, GPR_PATH)

    print("\n[2/5] Engineering features...")
    df = engineer_features(df_raw)
    print(f"      Ready: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"      Features used for training: {len(MODEL_FEATURES)}")
    print(f"      Feature list: {MODEL_FEATURES}")

    # 2. Temporal train / test split (no shuffle — must preserve time order)
    split_idx = int(len(df) * TRAIN_SPLIT)
    train     = df.iloc[:split_idx]
    test      = df.iloc[split_idx:]

    print(f"\n[3/5] Train/test split ({int(TRAIN_SPLIT*100)}/{int((1-TRAIN_SPLIT)*100)})")
    print(f"      Train: {train.index.min().date()} → {train.index.max().date()} ({len(train)} months)")
    print(f"      Test:  {test.index.min().date()}  → {test.index.max().date()} ({len(test)} months)")

    X_train = train[MODEL_FEATURES]
    y_train = train[TARGET]
    X_test  = test[MODEL_FEATURES]
    y_test  = test[TARGET]

    # 3. Train
    print("\n[4/5] Training XGBoost (Model 2: Price + GPR, tuned params)...")
    model = train_model(X_train, y_train)

    # 4. Evaluate
    print("\n[5/5] Evaluation:")
    _, r2_train, _, _ = evaluate(model, X_train, y_train, label="Train (in-sample)")
    test_preds, r2_test, mae, rmse = evaluate(model, X_test, y_test, label="Test (out-of-sample)")

    if r2_train - r2_test > 0.15:
        print("\n  ⚠  Warning: large train/test R² gap — possible overfitting.")
        print(f"     Train R²={r2_train:.4f}, Test R²={r2_test:.4f}")

    # 5. Plot actual vs predicted
    plot_predictions(
        test, test_preds,
        save_path=f"{FIGURES_DIR}/actual_vs_predicted.png"
    )

    # 6. Save trained model
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved:  {MODEL_PATH}")

    # 7. Save last 12 rows as rolling state for score.py
    # score.py reads this to build lag features for the next prediction.
    # We save FINAL_FEATURES + Brent_Price + TARGET so score.py has
    # everything it needs to simulate the next month.
    state_cols = MODEL_FEATURES + ["Brent_Price", TARGET]
    state = df[state_cols].tail(12)
    state.to_csv(STATE_PATH)
    print(f"State saved:  {STATE_PATH}  ({len(state)} rows)")

    print("\n✓ Training complete.\n")
    return model


if __name__ == "__main__":
    main()