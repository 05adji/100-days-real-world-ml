# Day 49: Daily Climate & Next-Day Temperature Forecasting (Delhi, India)

> **Phase 3 — Time Series Forecasting & Sequential Data** | *100 Days of Real-World Machine Learning*

---

## 1. Business Context & Problem Statement

Accurate next-day temperature forecasting is critical for urban power-grid load dispatch, agricultural irrigation scheduling, and municipal heat-stress advisories in high-variance climates like New Delhi. On compact multi-year daily weather datasets (~1,500 observations), standard gradient-boosted tree models trained directly on raw temperature levels ($T_t$) frequently underperform a simple persistence baseline ($T_{t-1}$) because piecewise-constant splits struggle to extrapolate smooth seasonal warming trends.

This project builds a strictly causal forecasting pipeline on official multi-year Delhi meteorological logs and systematically benchmarks **direct level forecasting ($T$)** against **residual-learning ($\Delta T = T_t - T_{t-1}$)** architectures.

---

## 2. Dataset Overview

- **Source:** [Daily Climate Time Series Data (Kaggle)](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)
- **Files:** `DailyDelhiClimateTrain.csv` & `DailyDelhiClimateTest.csv`
- **Combined Scope:** `1,576` daily records spanning `2013-01-01` to `2017-04-24`
- **Variables:** `meantemp` (°C, target), `humidity` (%), `wind_speed` (km/h), `meanpressure` (hPa)
- **Chronological Split:** Official 2017 holdout test set (`2017-01-01` to `2017-04-24`), capturing the steep winter-to-pre-monsoon warming transition (`~11 °C` to `~34 °C`)

---

## 3. Key EDA Findings & Data Quality Insights

Deep exploratory data analysis conducted strictly **prior** to cleaning uncovered critical data integrity issues hidden beneath `0%` nominal missingness:

- **Train/Test Boundary Overlap:** Date continuity auditing detected `1` duplicate boundary date (`2017-01-01`) present in both the official training and test files. Chronological deduplication was enforced to prevent boundary data leakage.
- **Physically Impossible Barometric Glitches:** Range validation (`< 980 hPa` or `> 1035 hPa`) exposed **10 corrupted `meanpressure` sensor readings** (`9` in train, `1` in test) driving extreme positive skewness (`34.65`):
  - Severe under-readings: `-3.04 hPa` (`2016-08-16`), `12.05 hPa` (`2016-11-28`), `59.00 hPa` (`2017-01-01`, test set), `310.44 hPa` (`2016-08-02`), `633.90 hPa` (`2016-08-14`)
  - Severe over-readings: `7,679.33 hPa` (`2016-03-28`), `1,352.62 hPa` (`2016-09-24`), `1,350.30 hPa` (`2016-11-17`)
- **Distribution & Autocorrelation Profile:** Daily `meantemp` spans `6.00 °C` to `38.71 °C` (median `27.17 °C`, skew `-0.38`), `humidity` spans `13.43%` to `100.00%` (median `62.44%`), and `wind_speed` spans `0.00` to `42.22 km/h` (median `6.36 km/h`, skew `1.37`).

---

## 4. Methodology & Causal Pipeline

1. **Deep EDA & Forensic Profiling:** Schema audit, null/duplicate verification, date continuity check, physical range validation, and distribution analysis before any transformation.
2. **Evidence-Based Cleaning:** Deduplicated the `2017-01-01` train/test overlap; masked all `10` physically impossible `meanpressure` values (`< 980` or `> 1035 hPa`) as `NaN` and imputed via strictly causal forward-fill (`ffill`).
3. **Strictly Causal Feature Engineering:** Engineered lagged weather states (`temp_lag_1d`, `2d`, `3d`, `7d`, `365d`, `hum_lag_1d`), short- and medium-term rolling statistics (`temp_roll_mean_7d`, `30d`, `temp_roll_std_7d`), 1-day momentum (`temp_diff_1d`), and cyclical seasonality encodings (`doy_sin`, `doy_cos`) using only past observations (`t-1` and earlier).
4. **Model Training & Residual-Learning Benchmark:** Evaluated six models chronologically on the official 2017 test set—Same-Day Last Year (`lag_365d`), Persistence (`lag_1d`), Direct LightGBM ($T$), 70/30 Persistence + Direct LightGBM Blend, Residual LightGBM ($\Delta T + \text{lag\_1d}$), and Residual Ridge ($\Delta T + \text{lag\_1d}$) with `StandardScaler` fit strictly on training data.
5. **Explainability:** Quantified global feature attributions via TreeSHAP (`shap.TreeExplainer`).

---

## 5. Model Benchmark & Evaluation Results (Official 2017 Test Set)

| Model | MAE (°C) | RMSE (°C) | MAPE (%) | RMSE Gain vs. Persistence |
| :--- | :---: | :---: | :---: | :---: |
| **Residual Ridge ($\Delta T + \text{lag\_1d}$)** | **1.244** | **1.578** | **6.25%** | **+6.29%** |
| 70/30 Persistence + Direct LightGBM Blend | 1.296 | 1.646 | 6.53% | +2.26% |
| Residual LightGBM ($\Delta T + \text{lag\_1d}$) | 1.328 | 1.656 | 6.68% | +1.66% |
| Persistence Baseline (`lag_1d`) | 1.314 | 1.684 | 6.65% | 0.00% |
| Direct LightGBM ($T$) | 1.341 | 1.691 | 6.66% | -0.42% |
| Same-Day Last Year (`lag_365d`) | 2.615 | 3.249 | 13.63% | -92.93% |

---

## 6. Key Analytical & Operational Insights

- **Why Direct Trees Lost to Persistence:** Direct LightGBM (`1.691 °C` RMSE) underperformed naive persistence (`1.684 °C`) by `-0.42%`. Because tree splits approximate targets with step functions, predicting raw temperature levels on a ~1,460-row series introduces step-lag bias during rapid seasonal warming.
- **Why Residual Learning ($\Delta T$) Won:** Predicting the daily delta ($\Delta T = T_t - T_{t-1}$) and anchoring back to `temp_lag_1d` removed the non-stationary level effect. Both Residual LightGBM (`1.656 °C`, `+1.66%`) and **Residual Ridge (`1.578 °C`, `+6.29%`)** beat persistence, with Residual Ridge delivering the lowest error across all metrics (`MAE 1.244 °C`, `MAPE 6.25%`) and the tightest residual distribution around `0 °C`.
- **SHAP Feature Drivers:** `temp_lag_1d` dominates next-day predictions, followed by `temp_roll_mean_7d`, cyclical seasonality (`doy_cos`), `temp_lag_7d`, `temp_roll_mean_30d`, and `hum_lag_1d`—confirming that short-term thermal inertia plus seasonal drift drive Delhi's daily temperature dynamics.

---

## 7. Repository Structure

```text
day-49-delhi-climate-forecasting/
├── data/
│   └── raw/                  # Raw Kaggle CSVs (gitignored)
├── outputs/                  # Saved EDA, SHAP, and residual benchmark plots
├── src/
│   └── notebook.ipynb        # End-to-end EDA, cleaning, modeling & residual benchmark
├── requirements.txt
└── README.md