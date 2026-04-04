# Brent Risk Monitor: Geopolitical Risk and Oil Market Nowcasting

**DSAI 4103 - Business Analytics**  
Urooj Shah - 60300832

## Overview

This repository contains an end-to-end oil market monitoring and nowcasting pipeline for **monthly Brent crude oil price changes**. The project combines:

- historical Brent price dynamics
- geopolitical risk indicators
- oil production context
- simulated deployment scoring
- scenario stress testing for dashboard use

The project is framed as a **market-monitoring and nowcasting system**, not a pure long-horizon ex ante forecast. That framing is important because the final model uses contemporaneous market-movement information such as `Brent_pct_change`.

The final output is designed to support a one-page Power BI dashboard for:

- commodity trading teams
- market risk teams
- strategy teams at integrated energy companies such as Shell and TotalEnergies
- trading houses and refiners
- energy analysts and policy stakeholders

## Research Question

> Do geopolitical risk indicators add incremental predictive value for monthly Brent crude oil price changes beyond autoregressive price features in a short-horizon oil market monitoring and nowcasting pipeline?

## Final Project Positioning

The strongest overall interpretation of the results is:

- historical Brent price dynamics drive most headline predictive accuracy
- geopolitical risk adds only a small uplift in the full autoregressive setup
- geopolitical risk becomes much more important when dominant price-history features are reduced
- GPR is therefore best interpreted as a **contextual regime and disruption signal**, not the main unconditional driver of oil-price prediction

## Final Results Summary

### Main untuned benchmark

| Model | R2 | MAE | RMSE |
|---|---:|---:|---:|
| XGBoost: Price + GPR + Production | 0.9069 | 1.0732 | 2.1090 |
| XGBoost: Price + GPR (Full Lags) | 0.8984 | 1.1230 | 2.2024 |
| XGBoost: Price Only (Full Lags) | 0.8981 | 1.1693 | 2.2062 |

### Main tuned XGBoost comparison

| Model | R2 | MAE | RMSE |
|---|---:|---:|---:|
| XGBoost: Price Only (Full Lags) | 0.9321 | 0.8707 | 1.8013 |
| XGBoost: Price + GPR (Full Lags) | 0.9284 | 0.9817 | 1.8490 |
| XGBoost: Price + GPR + Production | 0.9214 | 0.9544 | 1.9377 |

### GPR ablation evidence

| Comparison | R2 change |
|---|---:|
| Full model: add GPR to price history | +0.0004 |
| Full model: add production on top of price + GPR | +0.0084 |
| Reduced model: add GPR after weakening price dominance | +0.2551 |

### Error and bias takeaways

- the `Price + GPR` model beats the `Price Only` model in **17 out of 29 crisis months**
- crisis-period error is slightly lower with GPR than without it
- the largest misses are concentrated in extreme shock months such as COVID-19 and the Russia-Ukraine disruption period

## Repository Structure

```text
oil-price-prediction/
|
|-- data/
|   |-- raw/
|   |   |-- RBRTEd.xls
|   |   |-- oil-production-by-country.csv
|   |   `-- data_gpr_export.xls
|   `-- processed/
|       |-- merged_dataset.csv
|       |-- engineered_dataset.csv
|       |-- merged_oil_market_monthly.csv
|       `-- oil_market_modeling_dataset.csv
|
|-- deployment/
|   |-- oil_model.pkl
|   |-- last_known_data.csv
|   |-- predictions_log.csv
|   `-- scenario_predictions.csv
|
|-- models/
|   `-- xgb_brent_change_gpr_nowcasting_tuned.pkl
|
|-- notebooks/
|   |-- project.ipynb
|   `-- project_final.ipynb
|
|-- powerbi/
|   `-- dashboard.pbix
|
|-- reports/
|   `-- figures/
|
|-- src/
|   |-- preprocess.py
|   |-- features.py
|   |-- train.py
|   |-- score.py
|   `-- simulate_scenarios.py
|
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Data Sources

| Dataset | Source | Frequency |
|---|---|---|
| Brent crude spot price | U.S. Energy Information Administration (EIA) | Daily, resampled to monthly |
| Oil production by country | Our World in Data | Annual, forward-filled to monthly |
| Geopolitical Risk Index | Caldara & Iacoviello | Monthly |

## Core Methodology

### 1. Preprocessing

- Brent daily prices are converted to monthly averages
- production data is filtered to major producing countries, pivoted wide, and forward-filled to monthly frequency
- GPR data is filtered and aligned to month-end
- all three sources are merged on the monthly date index

### 2. Feature engineering

Main feature groups:

- Brent lags: `Brent_lag1`, `Brent_lag3`, `Brent_lag6`, `Brent_lag12`
- rolling averages: `Brent_roll3`, `Brent_roll6`
- contemporaneous market movement: `Brent_pct_change`
- GPR features: `GPR`, lagged GPR values, and selected country-level GPR indicators
- regime indicator: `crisis_flag`
- volatility features: `Brent_vol3`, `Brent_vol12`

Main target:

- `Brent_change` = monthly Brent price change in USD/barrel

Supporting target:

- `Brent_abs_change` = absolute monthly Brent price change

### 3. Modeling

The benchmark section compares:

- naive baselines
- linear regression and ridge regression
- XGBoost
- LightGBM
- reduced-price ablation models

The final saved notebook artifact is:

- `models/xgb_brent_change_gpr_nowcasting_tuned.pkl`

The deployment simulation model is:

- `deployment/oil_model.pkl`

Both represent the same final project choice: **XGBoost: Price + GPR (Full Lags)**.

### 4. Explainability

SHAP is used to interpret:

- the full-lag `Price + GPR` model
- the reduced-price `Price + GPR` model

Main SHAP finding:

- price features dominate in the full-lag model
- GPR features such as `GPRC_UKR`, `GPRC_RUS`, and `GPRC_SAU` become much more prominent in the reduced-price model

### 5. Bias and error analysis

The notebook evaluates performance across:

- crisis periods
- normal periods
- high-volatility periods
- low-volatility periods

This is **market-regime robustness analysis**, not demographic fairness.

## How To Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place raw data in `data/raw/`

Required files:

- `RBRTEd.xls`
- `oil-production-by-country.csv`
- `data_gpr_export.xls`

### 3. Run the notebook

Main notebook:

- `notebooks/project_final.ipynb`

This contains:

- preprocessing
- feature engineering
- benchmarking
- SHAP explainability
- bias analysis
- error analysis
- model saving

### 4. Regenerate processed data and deployment artifacts

If you want to refresh the pipeline from scripts rather than the notebook:

```bash
python src/train.py
```

This script:

- rebuilds the merged dataset
- rebuilds the engineered dataset
- trains the final tuned `Price + GPR (Full Lags)` XGBoost model
- saves:
  - `data/processed/merged_dataset.csv`
  - `data/processed/engineered_dataset.csv`
  - `deployment/oil_model.pkl`
  - `deployment/last_known_data.csv`

### 5. Simulate one new scoring run

```bash
python src/score.py
```

This script:

- loads `deployment/oil_model.pkl`
- reads `deployment/last_known_data.csv`
- simulates one new month of market input
- predicts the next Brent change
- appends a row to `deployment/predictions_log.csv`
- updates `deployment/last_known_data.csv`

Use this when you want your dashboard’s latest prediction cards to change.

### 6. Generate scenario data

```bash
python src/simulate_scenarios.py
```

This script generates:

- Baseline
- Strait of Hormuz
- Saudi Supply Cut
- Russia Escalation
- Demand Shock

and writes them to:

- `deployment/scenario_predictions.csv`

Use this when you want your scenario visuals in Power BI to refresh.

## Power BI Dashboard Data Sources

Recommended imports:

- `data/processed/merged_dataset.csv`
- `deployment/predictions_log.csv`
- `deployment/scenario_predictions.csv`

Optional:

- `data/processed/engineered_dataset.csv`

### What each file is used for

`merged_dataset.csv`
- historical Brent trend
- GPR trends
- production context
- crisis overlays

`predictions_log.csv`
- latest simulated prediction
- predicted Brent change
- predicted Brent price
- run timestamp

`scenario_predictions.csv`
- scenario comparison
- projected price paths
- cumulative P&L / impact

## Deployment Note

This project simulates deployment locally rather than using a real cloud endpoint. The intended deployment logic is:

- retrain or refresh the model with `train.py`
- simulate one new monthly score with `score.py`
- generate updated scenario paths with `simulate_scenarios.py`
- refresh Power BI

That is sufficient for demonstrating an end-to-end deployment workflow in an academic project without provisioning cloud infrastructure.

## Important Caveats

- this is a **nowcasting and market-monitoring** system, not a pure long-horizon forecast
- the project uses contemporaneous market-movement information through `Brent_pct_change`
- `crisis_flag` is useful for retrospective analysis but is not a true ex ante deployment signal
- scenario outputs should be interpreted as **stress testing and decision support**, not causal certainty

## Key Files To Know

- [project_final.ipynb](notebooks/project_final.ipynb)
- [train.py](src/train.py)
- [score.py](src/score.py)
- [simulate_scenarios.py](src/simulate_scenarios.py)
- [merged_dataset.csv](data/processed/merged_dataset.csv)
- [engineered_dataset.csv](data/processed/engineered_dataset.csv)
- [predictions_log.csv](deployment/predictions_log.csv)
- [scenario_predictions.csv](deployment/scenario_predictions.csv)

## References

- Caldara, D. and Iacoviello, M. (2022). *Measuring Geopolitical Risk.*
- U.S. Energy Information Administration - Brent Crude Spot Price
- Our World in Data - Oil Production by Country
