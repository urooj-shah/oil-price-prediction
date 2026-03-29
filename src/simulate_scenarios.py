"""
simulate_scenarios.py
---------------------
Generates realistic scenario-based oil price simulations for the Power BI
dashboard. Each scenario is grounded in real current geopolitical events
and modelled with event-specific GPR shocks anchored to real starting values.

Key design decisions
--------------------
- GPR multipliers are applied to the INITIAL GPR values (from last_known_data.csv),
  not the rolling history. This prevents compounding — a 1.6x multiplier always
  means 1.6x the January 2024 baseline, never 1.6x of last month's already-spiked value.
- Each scenario runs as a continuous multi-month sequence with distinct phases
  (escalation → peak → recovery), matching how real geopolitical events unfold.
- All scenarios start from the same baseline price and GPR, so the P&L columns
  are directly comparable across scenarios in Power BI.

Scenarios
---------
1. Baseline          — stable market, no shocks (12 months)
2. Strait of Hormuz  — Iran blocks oil chokepoint (9 months)
3. Saudi Supply Cut  — OPEC+ deepens cuts (6 months)
4. Russia Escalation — renewed conflict, energy infrastructure hit (8 months)
5. Demand Shock      — global recession, prices collapse (6 months)

Output
------
deployment/scenario_predictions.csv

Key columns for Power BI:
  scenario              — use as slicer
  date                  — x-axis
  predicted_price       — main price line
  cumulative_pnl        — running profit/loss from scenario start
  profit_loss_per_barrel— monthly P&L
  pct_change_from_start — % move from starting price
  phase                 — colour-code escalation/peak/recovery
  gpr_level             — secondary axis to show risk

Usage
-----
    python src/simulate_scenarios.py
    (Run train.py first)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from features import FINAL_FEATURES, GPR_FEATURES

MODEL_FEATURES = FINAL_FEATURES + GPR_FEATURES

DEPLOYMENT_DIR = os.path.join(BASE_DIR, "deployment")
MODEL_PATH     = os.path.join(DEPLOYMENT_DIR, "oil_model.pkl")
STATE_PATH     = os.path.join(DEPLOYMENT_DIR, "last_known_data.csv")
OUTPUT_PATH    = os.path.join(DEPLOYMENT_DIR, "scenario_predictions.csv")

np.random.seed(42)  # reproducible output


# ── Scenario definitions ──────────────────────────────────────────────────────
#
# price_shock : (mean, std) of monthly price noise in USD/barrel
#               mean > 0 = upward pressure, mean < 0 = downward pressure
#
# gpr_multipliers : applied to INITIAL GPR values (not rolling)
#                   only spike the countries relevant to each event
#                   columns not listed get small random drift only
#
# crisis_flag : 1 during escalation and peak, 0 during recovery

SCENARIOS = {

    # ── 1. Baseline ───────────────────────────────────────────────────────────
    "Baseline": {
        "description": "Stable market — no major geopolitical shocks",
        "phases": [
            {
                "name":            "stable",
                "months":          12,
                "price_shock":     (0.0, 2.0),
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR": 1.0, "GPRT": 1.0, "GPRA": 1.0,
                    "GPRC_SAU": 1.0, "GPRC_RUS": 1.0, "GPRC_USA": 1.0,
                    "GPRC_UKR": 1.0, "GPRC_NOR": 1.0,
                },
            },
        ],
    },

    # ── 2. Strait of Hormuz ───────────────────────────────────────────────────
    # Iran blocks / threatens the Strait of Hormuz (~20% of global oil supply).
    # Real precedent: 2019 tanker attacks, 2012 Iranian threats.
    # Middle East GPR spikes sharply; US GPR rises (military response).
    "Strait of Hormuz": {
        "description": "Iran blocks Strait of Hormuz — 20% of global oil supply at risk",
        "phases": [
            {
                "name":            "escalation",
                "months":          2,
                "price_shock":     (6.0, 3.0),
                "crisis_flag":     1,
                "gpr_multipliers": {
                    "GPR":      1.4,
                    "GPRT":     1.6,   # threat component spikes first
                    "GPRA":     1.2,
                    "GPRC_SAU": 1.5,   # Saudi Arabia — adjacent to strait
                    "GPRC_EGY": 1.4,   # Egypt — Red Sea / Suez proximity
                    "GPRC_USA": 1.3,   # US military presence in Gulf
                    "GPRC_RUS": 1.1,   # Russia watches, benefits
                    "GPRC_UKR": 1.0,   # unrelated
                },
            },
            {
                "name":            "peak",
                "months":          3,
                "price_shock":     (3.0, 4.0),
                "crisis_flag":     1,
                "gpr_multipliers": {
                    "GPR":      1.6,
                    "GPRT":     1.5,
                    "GPRA":     1.8,   # acts component rises as conflict continues
                    "GPRC_SAU": 1.6,
                    "GPRC_EGY": 1.5,
                    "GPRC_USA": 1.4,
                    "GPRC_RUS": 1.1,
                    "GPRC_UKR": 1.0,
                },
            },
            {
                "name":            "recovery",
                "months":          4,
                "price_shock":     (-2.0, 2.5),
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR":      1.2,
                    "GPRT":     1.1,
                    "GPRA":     1.0,
                    "GPRC_SAU": 1.1,
                    "GPRC_EGY": 1.0,
                    "GPRC_USA": 1.0,
                    "GPRC_RUS": 1.0,
                    "GPRC_UKR": 1.0,
                },
            },
        ],
    },

    # ── 3. Saudi Supply Cut ───────────────────────────────────────────────────
    # Saudi Arabia leads OPEC+ in deepening voluntary production cuts.
    # Real precedent: 2023 Saudi 1 million bpd voluntary cut.
    # Low GPR (supply decision not conflict) but Saudi GPR slightly elevated.
    "Saudi Supply Cut": {
        "description": "OPEC+ deepens production cuts — Saudi-led supply squeeze",
        "phases": [
            {
                "name":            "announcement",
                "months":          1,
                "price_shock":     (5.0, 2.0),   # immediate market reaction
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR":      1.1,
                    "GPRT":     1.0,
                    "GPRA":     1.0,
                    "GPRC_SAU": 1.2,
                    "GPRC_RUS": 1.1,   # Russia also cutting
                    "GPRC_USA": 1.0,
                },
            },
            {
                "name":            "sustained cut",
                "months":          4,
                "price_shock":     (1.5, 2.0),   # slow grind upward
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR":      1.05,
                    "GPRT":     1.0,
                    "GPRA":     1.0,
                    "GPRC_SAU": 1.15,
                    "GPRC_RUS": 1.1,
                    "GPRC_USA": 1.05,  # US diplomatic pressure
                },
            },
            {
                "name":            "tapering",
                "months":          1,
                "price_shock":     (-1.0, 1.5),  # OPEC+ signals easing
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR":      1.0,
                    "GPRT":     1.0,
                    "GPRA":     1.0,
                    "GPRC_SAU": 1.0,
                    "GPRC_RUS": 1.0,
                },
            },
        ],
    },

    # ── 4. Russia Escalation ─────────────────────────────────────────────────
    # Renewed intensity in Russia-Ukraine conflict — energy infrastructure
    # targeted, Western sanctions tightened, Russian exports disrupted.
    # Real precedent: February 2022 invasion oil shock.
    "Russia Escalation": {
        "description": "Russia-Ukraine conflict intensifies — energy infrastructure targeted",
        "phases": [
            {
                "name":            "escalation",
                "months":          2,
                "price_shock":     (7.0, 4.0),
                "crisis_flag":     1,
                "gpr_multipliers": {
                    "GPR":      1.5,
                    "GPRT":     1.7,   # threat component leads
                    "GPRA":     1.4,
                    "GPRC_RUS": 1.8,
                    "GPRC_UKR": 2.0,   # Ukraine directly involved
                    "GPRC_NOR": 1.2,   # Norway — alternative supplier
                    "GPRC_USA": 1.2,
                    "GPRC_SAU": 1.0,
                },
            },
            {
                "name":            "peak",
                "months":          3,
                "price_shock":     (2.0, 5.0),   # high volatility
                "crisis_flag":     1,
                "gpr_multipliers": {
                    "GPR":      1.6,
                    "GPRT":     1.5,
                    "GPRA":     1.7,
                    "GPRC_RUS": 1.9,
                    "GPRC_UKR": 2.1,
                    "GPRC_NOR": 1.3,
                    "GPRC_USA": 1.3,
                    "GPRC_SAU": 1.0,
                },
            },
            {
                "name":            "ceasefire talks",
                "months":          3,
                "price_shock":     (-3.0, 3.0),  # prices ease on diplomacy
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR":      1.2,
                    "GPRT":     1.1,
                    "GPRA":     1.0,
                    "GPRC_RUS": 1.3,
                    "GPRC_UKR": 1.4,
                    "GPRC_NOR": 1.0,
                    "GPRC_USA": 1.1,
                    "GPRC_SAU": 1.0,
                },
            },
        ],
    },

    # ── 5. Demand Shock ───────────────────────────────────────────────────────
    # Global recession — US/China slowdown drives oil demand collapse.
    # Real precedent: 2008-09 financial crisis, COVID April 2020.
    # Low GPR (economic shock, not geopolitical) but prices drop sharply.
    "Demand Shock": {
        "description": "Global recession — oil demand collapses, prices fall sharply",
        "phases": [
            {
                "name":            "initial shock",
                "months":          2,
                "price_shock":     (-8.0, 4.0),
                "crisis_flag":     1,
                "gpr_multipliers": {
                    "GPR":      1.1,
                    "GPRT":     1.0,
                    "GPRA":     1.0,
                    "GPRC_USA": 1.2,   # US recession epicentre
                    "GPRC_CHN": 1.3,   # China demand slowdown
                    "GPRC_SAU": 1.0,
                    "GPRC_RUS": 1.0,
                },
            },
            {
                "name":            "sustained low demand",
                "months":          3,
                "price_shock":     (-2.0, 3.0),
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR":      1.0,
                    "GPRT":     1.0,
                    "GPRA":     1.0,
                    "GPRC_USA": 1.1,
                    "GPRC_CHN": 1.2,
                },
            },
            {
                "name":            "stabilisation",
                "months":          1,
                "price_shock":     (1.0, 2.0),   # floor found, small bounce
                "crisis_flag":     0,
                "gpr_multipliers": {
                    "GPR":      1.0,
                    "GPRT":     1.0,
                    "GPRA":     1.0,
                    "GPRC_USA": 1.0,
                    "GPRC_CHN": 1.0,
                },
            },
        ],
    },
}


# ── Simulation engine ─────────────────────────────────────────────────────────

def build_feature_row(
    history: pd.DataFrame,
    new_date: pd.Timestamp,
    price_shock: tuple,
    gpr_multipliers: dict,
    crisis_flag: int,
    initial_gpr: pd.Series,
) -> pd.DataFrame:
    """
    Build one month's feature row for the model.

    GPR values are computed as: initial_gpr[col] * multiplier + small noise.
    Using initial_gpr (not history) prevents compounding across months.

    Parameters
    ----------
    history         : rolling last-12-months state
    new_date        : timestamp for the new row
    price_shock     : (mean, std) price noise in USD/barrel
    gpr_multipliers : scenario-specific multipliers per GPR column
    crisis_flag     : 0 or 1
    initial_gpr     : Series — the GPR values at scenario start (anchor)
    """
    prices     = history["Brent_Price"].values
    last_price = float(prices[-1])
    noise      = np.random.normal(price_shock[0], price_shock[1])

    price_row = {
        "Brent_lag1":       last_price,
        "Brent_lag3":       float(prices[-3])  if len(prices) >= 3  else last_price,
        "Brent_lag6":       float(prices[-6])  if len(prices) >= 6  else last_price,
        "Brent_lag12":      float(prices[-12]) if len(prices) >= 12 else last_price,
        "Brent_roll3":      float(np.mean(prices[-3:])) if len(prices) >= 3 else last_price,
        "Brent_roll6":      float(np.mean(prices[-6:])) if len(prices) >= 6 else last_price,
        "Brent_pct_change": noise / last_price,
    }

    gpr_row = {}
    for col in GPR_FEATURES:
        if col == "crisis_flag":
            gpr_row[col] = crisis_flag
        elif col in initial_gpr.index:
            base = float(initial_gpr[col])
            mult = gpr_multipliers.get(col, 1.0)
            gpr_row[col] = base * mult + np.random.normal(0, 2)
        else:
            gpr_row[col] = 100.0

    return pd.DataFrame({**price_row, **gpr_row}, index=[new_date])


def run_scenario(
    scenario_name: str,
    scenario_def: dict,
    model,
    initial_history: pd.DataFrame,
) -> pd.DataFrame:
    """
    Simulate all phases of a scenario and return a DataFrame of monthly results.

    Parameters
    ----------
    scenario_name    : label string e.g. "Strait of Hormuz"
    scenario_def     : dict from SCENARIOS
    model            : loaded XGBoost model
    initial_history  : last 12 months from last_known_data.csv

    Returns
    -------
    DataFrame with one row per simulated month
    """
    history     = initial_history.copy()
    rows        = []
    start_price = float(history["Brent_Price"].iloc[-1])
    initial_gpr = history.iloc[-1]   # anchor — GPR multipliers applied to this
    cumulative  = 0.0

    print(f"\n  Scenario: {scenario_name}")
    print(f"  {scenario_def['description']}")

    for phase in scenario_def["phases"]:
        phase_name  = phase["name"]
        n_months    = phase["months"]
        price_shock = phase["price_shock"]
        crisis_flag = phase["crisis_flag"]
        gpr_mults   = phase["gpr_multipliers"]

        print(f"    Phase: {phase_name:20s} {n_months} months  "
              f"price μ={price_shock[0]:+.1f}  σ={price_shock[1]:.1f}")

        for _ in range(n_months):
            last_date  = history.index[-1]
            new_date   = last_date + pd.offsets.MonthEnd(1)
            last_price = float(history["Brent_Price"].iloc[-1])

            new_row = build_feature_row(
                history, new_date, price_shock, gpr_mults, crisis_flag, initial_gpr
            )

            predicted_change = float(model.predict(new_row[MODEL_FEATURES])[0])
            predicted_price  = last_price + predicted_change
            cumulative      += predicted_change

            rows.append({
                "date":                   new_date.strftime("%Y-%m-%d"),
                "scenario":               scenario_name,
                "phase":                  phase_name,
                "crisis_flag":            crisis_flag,
                "gpr_level":              round(float(new_row["GPR"].iloc[0]), 2),
                "last_known_price":       round(last_price, 2),
                "predicted_change":       round(predicted_change, 2),
                "predicted_price":        round(predicted_price, 2),
                "profit_loss_per_barrel": round(predicted_change, 2),
                "cumulative_pnl":         round(cumulative, 2),
                "start_price":            round(start_price, 2),
                "pct_change_from_start":  round(
                    (predicted_price - start_price) / start_price * 100, 2
                ),
            })

            # Roll history forward
            new_row_state                = new_row.copy()
            new_row_state["Brent_Price"] = predicted_price
            new_row_state["Brent_change"] = predicted_change
            history = pd.concat([history, new_row_state]).tail(12)

    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 58)
    print("  Oil Price Prediction — Scenario Simulation")
    print("=" * 58)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nRun train.py first.")
    model = joblib.load(MODEL_PATH)
    print(f"\nModel loaded: {MODEL_PATH}")

    if not os.path.exists(STATE_PATH):
        raise FileNotFoundError(f"State not found: {STATE_PATH}\nRun train.py first.")
    initial_history = pd.read_csv(STATE_PATH, index_col=0, parse_dates=True)

    start_price = float(initial_history["Brent_Price"].iloc[-1])
    start_date  = initial_history.index[-1].strftime("%B %Y")
    print(f"Starting price:  ${start_price:.2f}/barrel  ({start_date})")
    print(f"Simulating {len(SCENARIOS)} scenarios...")

    all_results = []
    for name, definition in SCENARIOS.items():
        result = run_scenario(name, definition, model, initial_history)
        all_results.append(result)

    combined = pd.concat(all_results, ignore_index=True)
    os.makedirs(DEPLOYMENT_DIR, exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)

    # Summary table
    print(f"\n{'─' * 62}")
    print(f"{'Scenario':<25} {'Months':>6} {'Start $':>8} {'End $':>8} {'Total P&L':>12}")
    print(f"{'─' * 62}")
    for name in combined["scenario"].unique():
        s         = combined[combined["scenario"] == name]
        end_price = s["predicted_price"].iloc[-1]
        total_pnl = s["cumulative_pnl"].iloc[-1]
        arrow     = "▲" if total_pnl >= 0 else "▼"
        print(f"{name:<25} {len(s):>6} ${start_price:>6.2f} ${end_price:>6.2f}  "
              f"{arrow} ${abs(total_pnl):>8.2f}/bbl")
    print(f"{'─' * 62}")
    print(f"\nSaved {len(combined)} rows → {OUTPUT_PATH}")
    print("Load scenario_predictions.csv into Power BI.")
    print("Use 'scenario' as a slicer, 'date' on x-axis.\n")


if __name__ == "__main__":
    main()