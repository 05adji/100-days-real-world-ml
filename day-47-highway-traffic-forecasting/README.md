# Day 47 — Urban Highway Traffic Forecasting & Rush-Hour Congestion Alert (I-94)

## Business Problem & Objective
Intelligent Transportation Systems require accurate hourly traffic forecasts to manage dynamic lanes, variable signage, and rush-hour congestion alerts. This project builds a **strictly causal LightGBM forecaster** on MnDOT I-94 westbound telemetry (`2012–2018`), resolving real-world sensor glitches and timestamp duplicates before modeling, benchmarking against **Seasonal Naive (`lag_168h`)**, and auditing **direct multi-horizon degradation (`t+1h → t+24h`)** with **SHAP explainability**.

## Dataset
- **Source**: [Interstate Traffic Dataset (US) — Kaggle](https://www.kaggle.com/datasets/anshtanwar/metro-interstate-traffic-volume/data) (MnDOT ATR Station 301, CC BY 4.0)
- **Coverage**: `48,204` raw rows (`40,575` unique hours, `2012-10-02 09:00` to `2018-09-30 23:00`); `23.56%` (`11,356` hrs) exceed the `5,000 veh/hr` heavy congestion threshold.

## Key EDA Findings & Data Quality Insights
- **Date Format & `"None"` Holiday Trap**: Parsed `DD-MM-YYYY HH:MM` timestamps with `dayfirst=True` and loaded with `keep_default_na=False` so literal `"None"` holidays were not misclassified as nulls.
- **Physical Sensor Glitches**: Audited and fixed **`10` impossible `0 K` temperature dropouts** and **`1` extreme `9,831.30 mm/hr` rainfall glitch** (`skew = 219.39`).
- **Duplicate Hourly Timestamps**: Collapsed **`7,629` multi-condition weather duplicates** (including `17` exact duplicate rows) into one clean hourly observation so `shift(1)` lags never leak same-hour traffic.

## Out-of-Sample Next-Hour (`t+1h`) Benchmark (Last 20% Hours)

| Model | MAE | RMSE | WMAPE (%) | Congestion Precision | Congestion Recall | Congestion F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (`lag_168h`) | 571.7 | 1,033.7 | 17.27% | 0.728 | 0.730 | 0.729 |
| **LightGBM Forecaster (`t+1h`)** | **145.6** | **233.2** | **4.40%** | **0.921** | **0.921** | **0.921** |

- **Improvement vs. Baseline**: **-77.4% RMSE**, **-74.5% MAE**, and **+19.2 pp Congestion F1**.
- **Top SHAP Drivers**: `hour_cos`, `lag_1h`, `hour_sin`, `diff_1h`, `dow_sin`, `lag_2h`, and `roll_std_24h`.

## Direct Multi-Horizon Degradation (`t+1h → t+24h`)

| Horizon | Test Hours | MAE | RMSE | LightGBM WMAPE | Naive WMAPE | Cong. Precision | Cong. Recall | Cong. F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1h** | 8,082 | 151.4 | 234.9 | **4.57%** | 17.27% | 0.915 | 0.911 | **0.913** |
| **3h** | 8,081 | 225.4 | 352.1 | **6.81%** | 17.27% | 0.876 | 0.895 | **0.885** |
| **6h** | 8,081 | 288.6 | 463.0 | **8.72%** | 17.27% | 0.870 | 0.860 | **0.865** |
| **24h** | 8,077 | 407.1 | 612.6 | **12.29%** | 17.28% | 0.891 | 0.707 | **0.789** |

*Even 24 hours ahead, Direct LightGBM cuts WMAPE by **-28.9%** vs. Seasonal Naive while keeping rush-hour congestion precision near `0.89`.*

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d anshtanwar/metro-interstate-traffic-volume -p data\raw --unzip
jupyter notebook src\notebook.ipynb