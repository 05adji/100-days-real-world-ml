# Day 17: Urban Bike-Sharing Hourly Demand & Fleet Rebalancing Engine

## Executive Summary
Urban micromobility operators must rebalance bicycles across stations ahead of commuter rush hours and changing weather conditions. This project builds an EDA-first hourly demand forecasting pipeline on `17,379` Capital Bikeshare logs (`2011–2012`), eliminating exact target leakage (`casual + registered == cnt`), encoding bimodal commuter/leisure hour regimes, enforcing **Chronological Out-of-Time validation**, and evaluating **Log-Target LightGBM** with **RMSLE** and **SHAP explainability**.

## Business Problem
In hourly fleet operations, forecasting errors at low-volume overnight hours carry a different operational penalty than errors at peak rush hours. The objectives of this project are to:
1. Audit raw sensor and ridership logs prior to cleaning to remove target-leakage sub-counts (`casual`, `registered`) and collinear temperature duplicates (`atemp`).
2. Enforce a realistic **Out-of-Time split** (training on Jan 2011 – Aug 2012, testing on unseen Sep – Dec 2012) to reflect year-over-year ridership growth.
3. Minimize **RMSLE (Root Mean Squared Logarithmic Error)** alongside **MAE** and **RMSE**.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [Bike Sharing Dataset (`lakshmi25npathi/bike-sharing-dataset` on Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset) (`hour.csv`)
* **Raw Dimensions**: 17,379 hourly records across 17 attributes (`0` standard nulls, `0` duplicate rows).
* **Critical EDA Discoveries**:
  1. **100% Target Leakage (`casual + registered == cnt`)**: Verified `max(|cnt - (casual + registered)|) == 0`; retaining sub-counts causes trivial leakage.
  2. **Bimodal Commuter vs. Weekend Regimes**: Working days display sharp dual peaks at **8:00 AM** and **5:00–6:00 PM**, whereas weekends/holidays form a single broad midday peak (**12:00–4:00 PM**).
  3. **Sensor Anomalies & Collinearity**: `temp` and `atemp` exhibit `r = 0.99` collinearity, and `windspeed == 0.0` appears in `~12.5%` of hours (representing unrecorded anemometer dropouts).
  4. **Strong Secular Growth**: Ridership grew substantially from `2011` (`yr == 0`) to `2012` (`yr == 1`), making random splitting invalid for real-world deployment.

## Methodology & Architecture
1. **Evidence-Based Cleaning**: Dropped `casual`, `registered`, `instant`, and `atemp`; sorted chronologically; and flagged `windspeed == 0.0` dropouts (`is_windspeed_missing_zero`).
2. **Temporal & Behavioral Feature Engineering**:
   * `hr_sin`, `hr_cos`, `mnth_sin`, `mnth_cos`: Cyclical trigonometric encodings preserving 24-hour and 12-month continuity.
   * `is_workday_commute_peak` & `is_weekend_afternoon_peak`: Explicit regime flags capturing divergent hourly usage shapes.
   * `temp_humidity_ratio`: Environmental comfort index balancing warmth against humidity.
3. **Log-Target Out-of-Time Benchmarking**: Benchmarked `Log-Target Ridge` against `Log-Target LightGBM` using `TransformedTargetRegressor(log1p / expm1)` aligned directly with RMSLE optimization.

## Key Results & Evaluation Metrics (Out-of-Time Test Set: Sep–Dec 2012)

| Model | RMSLE (Primary) | MAE (Bikes/Hr) | RMSE (Bikes/Hr) | R² Score |
| :--- | :--- | :--- | :--- | :--- |
| **Log-Target Ridge Regression (Baseline)** | 0.5481 | 62.95 | 93.45 | 0.8157 |
| **Log-Target LightGBM (Direct `cnt`)** | 0.4045 | 54.81 | 82.49 | 0.8564 |
| **Log-Target LightGBM (`Casual + Registered` Sum)** | **0.3980** | **54.62** | **81.55** | **0.8597** |

## Business Impact & Fleet Operations Recommendations
1. **Regime-Specific Rebalancing Schedules**: SHAP confirms `hr`, `workingday`, `yr`, `temp`, and `weathersit` as top demand drivers. Dispatch trucks should pre-stage bicycles at residential hubs before `07:00 AM` and at transit/office hubs before `04:30 PM` on clear working days.
2. **Weather-Triggered Fleet Scaling**: Rain/snow conditions (`weathersit >= 3`) sharply depress demand across all hours, enabling dynamic reduction in midday rebalancing shifts.

## How to Run
1. Download `hour.csv` from [Kaggle Bike Sharing Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset) and place it in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb