"""
features.py
-----------
Takes the merged dataset from preprocess.py and engineers all features
used across the four model configurations in this project.

Feature groups
--------------
  1. Price lags         — Brent_lag1, lag3, lag6, lag12
  2. Rolling averages   — Brent_roll3, Brent_roll6
                          (computed on shift(1) to prevent data leakage)
  3. Price momentum     — Brent_pct_change
  4. Volatility         — Brent_vol3, Brent_vol12
                          (rolling std of lagged price, used in volatility models)
  5. GPR lags           — GPR_lag1, GPR_lag3, GPR_lag6
  6. Crisis flag        — binary indicator for known geopolitical shock periods
  7. Target variable    — Brent_change (price − lag1, i.e. monthly price change)
  8. Volatility target  — Brent_abs_change (|Brent_change|, used in Section 10)

Canonical feature lists
-----------------------
PRICE_FEATURES, GPR_FEATURES, PRODUCTION_FEATURES, FINAL_FEATURES, TARGET
are imported by train.py and score.py to guarantee consistency between
training, evaluation, and deployment.

Data leakage note
-----------------
Rolling averages and std devs are computed on shift(1) — i.e. the window
only ever includes past prices, never the current row. Without shift(1),
roll3 at time t would include price at t, which leaks into the change target.

Usage (standalone):
    python src/features.py
    → prints shape and available columns after engineering
"""

import pandas as pd


# ── Crisis periods ────────────────────────────────────────────────────────────
# Each tuple is (start, end) inclusive. These are used to create the
# binary crisis_flag feature — 1 during known geopolitical shock periods,
# 0 otherwise. Dates are chosen to capture the onset and immediate aftermath
# of each event based on the GPR literature.

CRISIS_PERIODS = [
    ("1990-08-01", "1991-03-31"),   # Gulf War
    ("2001-09-01", "2002-03-31"),   # 9/11 & aftermath
    ("2008-07-01", "2009-03-31"),   # Global Financial Crisis
    ("2011-01-01", "2011-12-31"),   # Arab Spring
    ("2020-01-01", "2020-12-31"),   # COVID-19 pandemic
    ("2022-02-01", "2023-06-30"),   # Russia-Ukraine war
]


# ── Canonical feature lists ───────────────────────────────────────────────────
# Import these in train.py and score.py — do not redefine them there.
# Changing feature lists here automatically propagates to all downstream scripts.

# Full price feature set — dominant predictors in all experiments
PRICE_FEATURES = [
    "Brent_lag1",
    "Brent_lag3",
    "Brent_lag6",
    "Brent_lag12",
    "Brent_roll3",
    "Brent_roll6",
    "Brent_pct_change",
]

# Reduced price feature set — used in ablation study (Models 3 & 4)
# to remove price dominance and expose GPR signal
PRICE_REDUCED = [
    "Brent_lag3",
    "Brent_lag6",
]

# GPR feature set — global index, lagged versions, key country scores,
# and the crisis flag derived from known event dates
GPR_FEATURES = [
    "GPR",
    "GPR_lag1",
    "GPR_lag3",
    "GPR_lag6",
    "GPRC_RUS",
    "GPRC_USA",
    "GPRC_SAU",
    "GPRC_UKR",
    "crisis_flag",
]

# Production features — monthly kbpd for major OPEC+ and non-OPEC producers
PRODUCTION_FEATURES = [
    "Algeria", "Canada", "China", "Egypt", "Iran", "Iraq",
    "Kazakhstan", "Kuwait", "Libya", "Mexico", "Nigeria", "Norway",
    "Oman", "Qatar", "Russia", "Saudi Arabia", "United Arab Emirates",
    "United Kingdom", "United States", "Venezuela",
]

# Volatility features — rolling std of lagged price (Section 10)
VOLATILITY_FEATURES = [
    "Brent_vol3",
    "Brent_vol12",
]

# Final deployed model uses full price features (best single-split and CV R²)
# This is what train.py and score.py use
FINAL_FEATURES = PRICE_FEATURES

# Target: monthly price change (signed direction)
TARGET = "Brent_change"

# Volatility target: magnitude of price change (Section 10 analysis)
TARGET_VOL = "Brent_abs_change"


# ── Engineering function ──────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all engineered features to the merged monthly dataset.

    This function is the single source of truth for feature engineering.
    All features used in any model in this project are created here.

    Parameters
    ----------
    df : merged DataFrame from preprocess.build_merged_dataset()
         Must contain at least: Brent_Price, GPR

    Returns
    -------
    df : DataFrame with all feature columns added and NaN rows dropped.
         Shape will be smaller than input due to lag-introduced NaNs
         (dropna removes first 12 rows due to Brent_lag12).

    Notes
    -----
    - Rolling features use .shift(1) before .rolling() to prevent leakage.
      See module docstring for explanation.
    - Crisis flag uses date-range indexing on the DatetimeIndex.
    - Brent_change is defined as Brent_Price - Brent_lag1 (not pct_change).
    """
    df = df.copy()

    # ── 1. Price lags ──────────────────────────────────────────────────────
    # Simple lags of Brent price — the most powerful predictors in the study.
    # Brent_lag1 = last month's price, etc.
    df["Brent_lag1"]  = df["Brent_Price"].shift(1)
    df["Brent_lag3"]  = df["Brent_Price"].shift(3)
    df["Brent_lag6"]  = df["Brent_Price"].shift(6)
    df["Brent_lag12"] = df["Brent_Price"].shift(12)

    # ── 2. Rolling averages (leakage-safe) ────────────────────────────────
    # shift(1) ensures the window at time t only includes t-1, t-2, t-3.
    # Without shift(1), roll3 at t would include price at t — leaking the
    # current value into a feature used to predict change at t.
    df["Brent_roll3"] = df["Brent_Price"].shift(1).rolling(window=3).mean()
    df["Brent_roll6"] = df["Brent_Price"].shift(1).rolling(window=6).mean()

    # ── 3. Price momentum ─────────────────────────────────────────────────
    # Month-over-month percentage change in price.
    df["Brent_pct_change"] = df["Brent_Price"].pct_change()

    # ── 4. Volatility features (leakage-safe) ────────────────────────────
    # Rolling standard deviation of lagged price — captures market
    # uncertainty and regime volatility. Used in Section 10 volatility models.
    df["Brent_vol3"]  = df["Brent_Price"].shift(1).rolling(window=3).std()
    df["Brent_vol12"] = df["Brent_Price"].shift(1).rolling(window=12).std()

    # ── 5. GPR lags ───────────────────────────────────────────────────────
    # Lagged GPR captures delayed market response to geopolitical events.
    # Prior work (Caldara & Iacoviello, 2022) finds 3-6 month lags are
    # most predictive for commodity prices.
    df["GPR_lag1"] = df["GPR"].shift(1)
    df["GPR_lag3"] = df["GPR"].shift(3)
    df["GPR_lag6"] = df["GPR"].shift(6)

    # ── 6. Crisis flag ────────────────────────────────────────────────────
    # Binary indicator: 1 during known geopolitical shock periods, 0 otherwise.
    # Based on the CRISIS_PERIODS list defined at the top of this module.
    # Note: this uses known event dates — it is a regime indicator, not a
    # real-time predictive signal. Appropriate for training but cannot be
    # used for true out-of-sample forecasting without an event detector.
    df["crisis_flag"] = 0
    for start, end in CRISIS_PERIODS:
        df.loc[start:end, "crisis_flag"] = 1

    # ── 7. Target variable ────────────────────────────────────────────────
    # Brent_change = signed monthly price change (USD/barrel).
    # Predicting change rather than level avoids non-stationarity issues
    # in the price series.
    df[TARGET] = df["Brent_Price"] - df["Brent_lag1"]

    # ── 8. Volatility target ──────────────────────────────────────────────
    # Absolute value of price change — used to test whether GPR predicts
    # magnitude of disruption rather than direction (Section 10).
    df[TARGET_VOL] = df[TARGET].abs()

    # Drop NaN rows introduced by lags (first 12 rows lost due to Brent_lag12)
    df = df.dropna()

    return df


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from preprocess import build_merged_dataset

    df_raw = build_merged_dataset(
        "data/raw/RBRTEd.xls",
        "data/raw/oil-production-by-country.csv",
        "data/raw/data_gpr_export.xls",
    )
    df = engineer_features(df_raw)

    print(f"\nDataset after feature engineering: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Date range: {df.index.min().date()} → {df.index.max().date()}")
    print(f"\nTarget column '{TARGET}' — mean: {df[TARGET].mean():.3f}, std: {df[TARGET].std():.3f}")
    print(f"\nAll columns:\n{list(df.columns)}")

    out_path = "data/processed/engineered_dataset.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path)
    print(f"\nSaved: {out_path}")