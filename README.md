# Oil Price Prediction: A Geopolitical Risk Analysis

**DSAI 4103 — Business Analytics**  
Urooj Shah — 60300832

---

## Overview

This project develops an end-to-end machine learning pipeline to predict monthly changes in Brent crude oil prices using historical price data, geopolitical risk indicators, and oil production data. The analytical focus is on whether geopolitical risk adds incremental signal beyond price history, while the deployment layer demonstrates simulated monthly scoring and scenario-based forecasting for dashboard consumption.

---

## Research Question

> Can geopolitical risk indicators improve the prediction of monthly Brent crude oil price changes beyond what historical price dynamics alone can explain?

**Finding:** Historical price lags dominate prediction (R² = 0.90). When price dominance is reduced, GPR features contribute a meaningful +0.31 improvement in R², confirming that geopolitical risk is embedded in market dynamics rather than acting as a direct independent predictor.

---

## Stakeholders

The most credible stakeholders for this project are market-facing teams that need directional views on oil price risk rather than exact physical scheduling decisions:

- Commodity trading and market risk teams at integrated energy companies such as Shell and TotalEnergies
- Trading houses and refiners exposed to Brent-linked positions
- Airlines and large logistics firms managing fuel-cost risk
- Government and policy teams in oil-linked economies
- Banks, hedge funds, and commodity research teams evaluating scenario exposure

In practice, this project is best positioned as a decision-support and scenario analysis tool for risk management, market monitoring, and strategic planning.

---

## Repository Structure

```
oil-price-prediction/
│
├── data/
│   ├── raw/                        # Original data files (not committed)
│   │   ├── RBRTEd.xls              # Brent crude daily prices (EIA)
│   │   ├── oil-production-by-country.csv
│   │   └── data_gpr_export.xls     # GPR Index (Caldara & Iacoviello)
│   └── processed/
│       └── merged_dataset.csv      # Output of preprocess.py
│
├── notebooks/
│   └── project.ipynb               # Full analysis notebook
│
├── src/
│   ├── preprocess.py               # Data loading & merging
│   ├── features.py                 # Feature engineering
│   ├── train.py                    # Model training & evaluation
│   └── score.py                    # Live scoring / simulation script
│
├── deployment/
│   ├── oil_model.pkl               # Trained XGBoost model
│   ├── last_known_data.csv         # Rolling state for scoring
│   └── predictions_log.csv        # Cumulative prediction log (Power BI source)
│
├── powerbi/
│   └── dashboard.pbix              # Power BI dashboard file
│
├── reports/
│   └── figures/                    # Exported plots
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Data Sources

| Dataset | Source | Coverage |
|---|---|---|
| Brent Crude Spot Price | U.S. Energy Information Administration (EIA) | May 1987 – Mar 2026 (daily) |
| Oil Production by Country | Our World in Data | 1900 – 2024 (annual) |
| Geopolitical Risk Index | Caldara & Iacoviello (2022) | 1900 – 2026 (monthly) |

---

## Methodology

### 1. Preprocessing
- Brent daily prices resampled to monthly averages
- Production data pivoted to wide format, forward-filled to monthly frequency
- GPR index filtered to 21 country-level signals covering producers, consumers, and transit chokepoints
- All datasets merged on month-end index (1987–2024)

### 2. Feature Engineering
| Feature Group | Features |
|---|---|
| Price lags | Brent_lag1, lag3, lag6, lag12 |
| Rolling averages | Brent_roll3, Brent_roll6 |
| Price momentum | Brent_pct_change |
| GPR signals | GPR, GPRT, GPRA + 10 country-level indices + lags |
| Crisis flag | Binary — 1 during 6 major geopolitical crises |
| Target | Brent_change (monthly price change in USD) |

### 3. Modelling
Four XGBoost models were compared:

| Model | Features | R² |
|---|---|---|
| Model 1 — Baseline | Price lags only (full) | 0.901 |
| Model 2 — GPR added | Price lags + GPR | 0.898 |
| Model 3 — Reduced baseline | Price lags (lag3, lag6 only) | -0.360 |
| Model 4 — Reduced + GPR | Reduced lags + GPR | -0.104 |

R² improvement from GPR when price dominance is reduced: **+0.31**

### 4. SHAP Explainability
TreeExplainer used to identify feature contributions. Price lags dominate in Model 1; GPR features (particularly `GPRC_RUS`, `GPR_lag1`, `crisis_flag`) become the leading drivers in Model 4.

### 5. Bias Analysis
| Condition | R² | MAE |
|---|---|---|
| Normal periods | 0.978 | $0.48 |
| Crisis periods | 0.855 | $2.33 |

The model performs significantly worse during crises — consistent with the unpredictable nature of black swan events.

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/oil-price-prediction.git
cd oil-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add raw data files
Place the three data files in `data/raw/`:
- `RBRTEd.xls`
- `oil-production-by-country.csv`
- `data_gpr_export.xls`

### 4. Train the model
```bash
python src/train.py
```
This saves `deployment/oil_model.pkl` and `deployment/last_known_data.csv`.

---

## Deployment — Live Scoring Demo

Each run of `score.py` simulates one new month of incoming data, predicts the price change, and updates the Power BI dashboard source file.

```bash
python src/score.py
```

**Expected output:**
```
==================================================
  Oil Price Prediction — Scoring Script
==================================================
Model loaded: deployment/oil_model.pkl
Last known price: $79.34/barrel (January 2024)

Simulating new month: February 2024

────────────────────────────────────────
  Predicted change: ▲ +$1.82/barrel
  Predicted price:  $81.16/barrel
  Simulated actual: $80.44/barrel
────────────────────────────────────────

Log updated: deployment/predictions_log.csv
Refresh Power BI to see the new data point.
```

Then open Power BI Desktop and click **Refresh** — the new month appears on the dashboard instantly.

---

## Power BI Dashboard

The dashboard connects to `deployment/predictions_log.csv` and shows:
- **Line chart** — predicted vs simulated actual price over time
- **KPI card** — latest predicted Brent price
- **KPI card** — predicted monthly change (colour-coded)
- **Full log table** — all simulated months with timestamps

---

## Key References

- Caldara, D. & Iacoviello, M. (2022). *Measuring Geopolitical Risk.* American Economic Review.
- U.S. Energy Information Administration — Brent Crude Spot Price
- Our World in Data — Oil Production by Country
