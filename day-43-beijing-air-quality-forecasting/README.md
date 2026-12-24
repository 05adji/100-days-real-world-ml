# Day 43 — Multivariate Air Quality (PM2.5) Forecasting & Smog Early Warning

## Business Problem & Objective
Severe `PM2.5` smog spikes trigger acute respiratory health risks. This project builds a **6-hour-ahead multivariate time series forecaster** on 5 years of hourly Beijing air quality and meteorological sensor data (`2010–2014`), runs a controlled **Univariate vs. Multivariate ablation** to quantify the exact value of exogenous weather physics, and audits **Unhealthy Smog Early-Warning (`PM2.5 >= 150 µg/m³`)** across horizons from `1h` to `24h` on the full-year **2014** out-of-sample test set.

## Dataset
- **Source**: [Beijing PM2.5 Data Data Set — Kaggle](https://www.kaggle.com/datasets/djhavera/beijing-pm25-data-data-set)
- **File**: `PRSA_data_2010.1.1-2014.12.31.csv` (`43,824` continuous hourly rows × `13` columns, `2010-01-01` to `2014-12-31`)

## Key EDA Findings & Data Quality Insights
- **Sensor Outage Blocks**: `pm2.5` has `2,067` missing hours (`4.72%`) across `214` outage blocks (median `1h`, max continuous outage **`155h`**). Only short feature gaps (`<= 6h`) were linearly interpolated for lag calculation; **evaluation strictly used raw, uninterpolated ground-truth targets**.
- **Heavy Right Tail & Smog Prevalence**: `pm2.5` ranges from `0` to `994 µg/m³` (median `72.0`, skew `1.80`, `4.25%` IQR outliers); **`21.78%`** of valid hours (`9,093` hrs) exceed the US EPA Unhealthy threshold (`>= 150 µg/m³`) and `4.25%` exceed `300 µg/m³`.
- **Zero-Leakage Horizon**: All lag, rolling, and weather-delta features (`PRES_diff_6h`, `Iws_diff_3h`, `dew_point_spread`) are strictly computed at or before origin `t`.

## 6-Hour-Ahead Ablation Benchmark (`Full Year 2014 Test Set`)

| Model | MAE (µg/m³) | RMSE (µg/m³) | Alert Prec (`>=150`) | Alert Rec (`>=150`) | Alert F1 (`>=150`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multivariate LightGBM (`PM2.5` + Weather)** | **34.06** | **54.16** | **82.8%** | 57.5% | **67.9%** |
| Persistence Baseline (`t -> t+6h`) | 38.65 | 61.14 | 68.1% | **67.6%** | 67.8% |
| Univariate LightGBM (`PM2.5` Only) | 38.83 | 61.33 | 83.4% | 47.3% | 60.4% |

- **Proof of Exogenous Weather Value**: Univariate LightGBM (`RMSE 61.33`) fails to beat simple Persistence (`61.14`). Adding weather physics cuts RMSE by **-11.4%** (`54.16`), MAE by **-11.9%** (`34.06`), and lifts Alert F1 by **+7.5 pp** over Univariate (`60.4% → 67.9%`).
- **SHAP Physics Verification**: Immediately behind `pm25_lag_0`, ranks **#2–#5** are all meteorological features: **`cbwd`** (wind direction), **`PRES_diff_6h`** (barometric front indicator), **`is_NW_wind`**, and **`Iws_diff_3h`**.

## Multi-Horizon Degradation Audit (`1h → 24h`, Full Year 2014)

| Horizon | Test Hours | Persist RMSE | LGBM RMSE | RMSE Gain | LGBM MAE | Persist Alert F1 | LGBM Alert F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1h | 8,504 | 22.01 | **20.44** | +7.1% | 11.24 | 90.1% | **90.2%** |
| 3h | 8,492 | 42.16 | **38.54** | +8.6% | 22.98 | 79.1% | **79.2%** |
| **6h (Peak Gain)** | 8,484 | 61.14 | **54.37** | **+11.1%** | 34.18 | 67.8% | 67.4% |
| 12h | 8,478 | 81.86 | **74.40** | +9.1% | 48.38 | **56.6%** | 38.5% |
| 24h | 8,466 | 98.23 | **90.73** | +7.6% | 60.13 | **45.9%** | 9.5% |

- **Critical Production Insight (Regression-to-the-Mean Alert Collapse)**: While Multivariate LightGBM beats Persistence on RMSE at **every horizon**, thresholding a `log1p` point regression collapses Alert F1 at `12h` (`38.5%`) and `24h` (`9.5%`) due to conditional-mean shrinkage under high uncertainty. Production long-horizon smog warning systems should pair point forecasts with **Quantile Regression (`α = 0.80`)** or a **dedicated binary classifier (`P(PM2.5 >= 150)`)**.

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d djhavera/beijing-pm25-data-data-set -p data\raw --unzip
jupyter notebook src\notebook.ipynb