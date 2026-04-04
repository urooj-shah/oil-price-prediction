"""
score.py
--------
Deployment scoring script. Simulates one new month of incoming market data,
runs it through the trained XGBoost model, and logs the prediction.

This script updates:
- deployment/predictions_log.csv
- deployment/last_known_data.csv

The dashboard can use:
- historical Brent price from the merged dataset
- next-month outlook from predictions_log.csv

Usage
-----
    python src/score.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from features import FINAL_FEATURES, GPR_FEATURES

MODEL_FEATURES = FINAL_FEATURES + GPR_FEATURES

DEPLOYMENT_DIR = os.path.join(BASE_DIR, "deployment")
MODEL_PATH = os.path.join(DEPLOYMENT_DIR, "oil_model.pkl")
STATE_PATH = os.path.join(DEPLOYMENT_DIR, "last_known_data.csv")
LOG_PATH = os.path.join(DEPLOYMENT_DIR, "predictions_log.csv")

PRICE_NOISE_STD = 2.5
RANDOM_SEED = None


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run train.py first to generate the model."
        )
    obj = joblib.load(MODEL_PATH)
    return obj["model"] if isinstance(obj, dict) else obj


def load_state() -> pd.DataFrame:
    if not os.path.exists(STATE_PATH):
        raise FileNotFoundError(
            f"State not found: {STATE_PATH}\n"
            "Refresh the state file from the latest processed modeling dataset."
        )
    return pd.read_csv(STATE_PATH, index_col=0, parse_dates=True)


def simulate_new_month(history: pd.DataFrame):
    """
    Build one new month's feature row from the last known state.

    Price moves by a small Gaussian random walk.
    GPR values are carried forward from the last known month.
    """
    if RANDOM_SEED is not None:
        np.random.seed(RANDOM_SEED)

    prices = history["Brent_Price"].values
    last_price = float(prices[-1])
    last_date = history.index[-1]
    new_date = last_date + pd.offsets.MonthEnd(1)

    noise = np.random.normal(0, PRICE_NOISE_STD)

    price_row = {
        "Brent_lag1": last_price,
        "Brent_lag3": float(prices[-3]) if len(prices) >= 3 else last_price,
        "Brent_lag6": float(prices[-6]) if len(prices) >= 6 else last_price,
        "Brent_lag12": float(prices[-12]) if len(prices) >= 12 else last_price,
        "Brent_roll3": float(np.mean(prices[-3:])) if len(prices) >= 3 else last_price,
        "Brent_roll6": float(np.mean(prices[-6:])) if len(prices) >= 6 else last_price,
        "Brent_pct_change": noise / last_price,
    }

    gpr_row = {
        col: float(history[col].iloc[-1])
        for col in GPR_FEATURES
        if col in history.columns
    }

    new_row = pd.DataFrame({**price_row, **gpr_row}, index=[new_date])
    return new_row, last_price, new_date


def append_to_log(
    forecast_date: pd.Timestamp,
    last_price: float,
    predicted_change: float,
    predicted_price: float,
    gpr_level: float,
) -> None:
    entry = pd.DataFrame([{
        "date": forecast_date.strftime("%B %Y"),
        "last_known_price": round(last_price, 2),
        "predicted_change": round(predicted_change, 2),
        "predicted_price": round(predicted_price, 2),
        "gpr_level": round(gpr_level, 2),
        "run_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }])

    if os.path.exists(LOG_PATH):
        existing = pd.read_csv(LOG_PATH)
        log = pd.concat([existing, entry], ignore_index=True)
    else:
        log = entry

    log.to_csv(LOG_PATH, index=False)



def update_state(
    history: pd.DataFrame,
    new_row: pd.DataFrame,
    predicted_change: float,
) -> None:
    """
    Roll state forward and keep only last 12 rows.
    This makes the next run forecast one month further ahead.
    """
    new_row = new_row.copy()
    new_row["Brent_Price"] = history["Brent_Price"].iloc[-1] + predicted_change
    new_row["Brent_change"] = predicted_change
    pd.concat([history, new_row]).tail(12).to_csv(STATE_PATH)


def main():
    print("=" * 50)
    print("  Oil Price Prediction - Scoring Script")
    print("=" * 50)

    model = load_model()
    history = load_state()

    last_price = float(history["Brent_Price"].iloc[-1])
    last_date = history.index[-1].strftime("%B %Y")

    print(f"\nModel loaded:      {MODEL_PATH}")
    print(f"Last known price:  ${last_price:.2f}/barrel  ({last_date})")

    new_row, last_price, forecast_date = simulate_new_month(history)
    print(f"Predicting for:    {forecast_date.strftime('%B %Y')}")

    predicted_change = float(model.predict(new_row[MODEL_FEATURES])[0])
    predicted_price = last_price + predicted_change
    simulated_actual = last_price + np.random.normal(0, PRICE_NOISE_STD)

    direction = "UP" if predicted_change >= 0 else "DOWN"
    print(f"\n{'-' * 42}")
    print(f"  Predicted change:  {direction} ${predicted_change:+.2f}/barrel")
    print(f"  Predicted price:   ${predicted_price:.2f}/barrel")
    print(f"  Simulated actual:  ${simulated_actual:.2f}/barrel  (demo only)")
    print(f"{'-' * 42}")

    append_to_log(
        forecast_date,
        last_price,
        predicted_change,
        predicted_price,
        float(new_row["GPR"].iloc[0])
        )
    update_state(history, new_row, predicted_change)


    print(f"\nLog updated: {LOG_PATH}")
    print(f"State updated: {STATE_PATH}")
    print("Done.\n")


if __name__ == "__main__":
    main()
