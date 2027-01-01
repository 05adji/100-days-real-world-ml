# Day 50 — Hourly Air Quality (PM2.5) Forecasting & Smog Alert System (Beijing)

## Business Problem & Objective
Municipal environmental agencies, public transit operators, and hospitals need accurate short-horizon PM2.5 forecasts to trigger timely smog advisories and health interventions. Real-world air-quality telemetry contains multi-hour sensor calibration gaps, heavy right-skewed pollution spikes, and cumulative wind counters. This project builds a **strictly causal hourly forecasting pipeline (`t+1h` & `t+6h`)** across 5 years of Beijing monitoring logs, fixes cumulative wind-speed resets during EDA, and benchmarks **Direct, `log1p`, and Residual (`ΔPM2.5`) models** against **Persistence (`lag_1h`)** on both regression accuracy and **severe-smog alert detection (`PM2.5 >= 150 µg/m³`)**.

## Dataset
- **Source**: [Beijing PM2.5 Data Data Set — Kaggle](https://www.kaggle.com/datasets/djhavera/beijing-pm25-data-data-set)
- **Files**: `PRSA_data_2010.1.1-2014.12.31.csv` (`43,824` hourly rows spanning `2010-01-01` to `2014-12-31`, `0` missing hours, `0` duplicate timestamps, `2,067` missing `pm2.5` readings)

## Key EDA Findings & Data Quality Insights
- **Sensor Calibration Gaps**: `pm2.5` contains **`2,067` missing hours (`4.72%`)** concentrated in `2010–2012` (`669`, `728`, `489` hours vs. `82` in `2013` and `99` in `2014`), including an initial 24-hour leading gap; causal forward-fill was applied strictly to input lags while excluding missing targets from evaluation.
- **Cumulative Wind-Speed Resets**: `Iws` records *cumulated* wind speed rather than hourly intensity, triggering **`8,283` negative diffs** whenever wind direction (`cbwd`: `SE 15,290`, `NW 14,150`, `cv 9,387`, `NE 4,997`) shifts; derived causal hourly step wind speed (`ws_hourly`) to remove reset artifacts.
- **Extreme Right Skew & Smog Spikes**: `pm2.5` spans `0.0` to **`994.0 µg/m³`** (median `72.0`, 95th percentile `284.0`, skew **`1.80`**, **`1,773` IQR outliers**), motivating a direct comparison between raw and `log1p` targets.

## Out-of-Sample Next-Hour PM2.5 Benchmark (Full-Year 2014 Test Set)

| Model | MAE (µg/m³) | RMSE (µg/m³) | WMAPE (%) | Alert Prec | Alert Rec | Alert F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Same-Hour Yesterday (`lag_24h`) | 67.67 | 99.50 | 69.24% | 0.452 | 0.455 | 0.454 |
| Persistence (`lag_1h`) | 11.96 | 22.14 | 12.24% | 0.901 | 0.901 | 0.901 |
| LightGBM Direct (`raw`) | 11.57 | 20.71 | 11.84% | 0.914 | **0.904** | **0.909** |
| **LightGBM `log1p` (`expm1`)** | **11.38** | **20.38** | **11.65%** | **0.926** | 0.888 | 0.907 |

- **Top SHAP Drivers**: `pm_lag_1h` (dominant), `pm_roll_mean_3h`, `pm_lag_2h`, `ws_hourly_lag_1h` (engineered from cumulative `Iws`), `pm_diff_1h`, `wind_SE`, `hour_sin`, and `dew_spread_lag_1h`.

## Residual Learning (ΔPM2.5) & 6-Hour Early-Warning Benchmark (`t+1h` vs. `t+6h`)

### Part A — `t+1h` Direct vs. Residual Benchmark
| Model | MAE (µg/m³) | RMSE (µg/m³) | WMAPE (%) | Alert F1 | RMSE Gain vs. Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM `log1p` (`expm1`)** | **11.38** | **20.38** | **11.65%** | 0.907 | **+7.95%** |
| LightGBM Direct (`raw`) | 11.57 | 20.71 | 11.84% | **0.909** | +6.46% |
| Residual LightGBM (`Δ + lag_1h`) | 11.45 | 20.71 | 11.72% | 0.908 | +6.46% |
| Residual Ridge (`Δ + lag_1h`) | 11.81 | 21.18 | 12.08% | 0.905 | +4.34% |
| Persistence (`lag_1h`) | 11.96 | 22.14 | 12.24% | 0.901 | 0.00% |

### Part B — `t+6h` Early-Warning Horizon
| Model | MAE (µg/m³) | RMSE (µg/m³) | WMAPE (%) | Alert Prec | Alert Rec | Alert F1 | RMSE Gain vs. Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM Direct (`t+6h`)** | 35.12 | **54.10** | 35.92% | 0.753 | **0.706** | **0.729** | **+12.29%** |
| Residual LightGBM (`t+6h`) | **34.97** | 54.31 | **35.77%** | 0.747 | 0.704 | 0.725 | +11.95% |
| LightGBM `log1p` (`t+6h`) | 37.10 | 60.02 | 37.95% | **0.817** | 0.501 | 0.621 | +2.69% |
| Persistence (`6h lead`) | 38.85 | 61.68 | 39.74% | 0.678 | 0.678 | 0.678 | 0.00% |

- **Horizon-Dependent Target Selection**: While `LightGBM log1p` won at `t+1h` (**RMSE `20.38`**, `+7.95%`), it suffered severe **log-space shrinkage (Jensen's inequality)** at `t+6h`, collapsing Alert Recall to `0.501` (`F1 0.621`—worse than Persistence `0.678`). At `t+6h`, **Direct LightGBM (`raw`)** dominated (**RMSE `54.10`**, **`+12.29%`**, **Alert F1 `0.729`**) alongside **Residual LightGBM** (**MAE `34.97`**, **F1 `0.725`**).

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d djhavera/beijing-pm25-data-data-set -p data\raw --unzip
jupyter notebook src\notebook.ipynb