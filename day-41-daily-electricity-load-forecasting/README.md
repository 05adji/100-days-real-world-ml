# Day 41 — Daily Electricity Load Forecasting (PJM East)

## Business Problem & Objective
Grid operators must balance electricity supply and demand daily. Under-forecasting triggers costly spot-market purchases or outage risks, while over-forecasting wastes generation capacity. Kicking off **Phase 3 (Time Series Forecasting)**, this project forecasts **daily average electricity load (`MW`)** on the PJM East grid (`2017-01-01` to `2018-08-02`) with strict chronological validation, leak-free lag/rolling features, SHAP explainability, and a seasonal peak-load stress test.

## Dataset
- **Source**: [Hourly Energy Consumption — Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- **File**: `PJME_hourly.csv` (`145,366` hourly rows, `2002-01-01 01:00:00` to `2018-08-03 00:00:00`, Megawatts)

## Key EDA Findings & Data Quality Insights
- **Unsorted Raw Timestamps**: `is_monotonic_increasing` was `False` on raw ingestion, requiring chronological sorting before resampling or lagging.
- **Daylight Saving Time (DST) Duplicates & Gaps**: Audited **4 duplicate timestamps** (all at `02:00:00` fall-back transitions, e.g., `2014-11-02`, `2015-11-01`, `2016-11-06`) collapsed via hourly mean, plus **30 missing hourly slots** interpolated on a continuous hourly grid before daily aggregation.
- **Load Distribution**: Hourly demand ranges from `14,544 MW` to `62,009 MW` (mean `32,080.2 MW`, `3,455` IQR peak outliers = `2.38%`, `0` zero/negative readings), with pronounced summer/winter dual peaks.
- **Zero-Leakage Discipline**: All rolling features are strictly shifted by 1 day (`shift(1)`), partial days (`< 24` hours) are excluded, and train/test splitting is strictly chronological (`< 2017-01-01` vs. `>= 2017-01-01`).

## Forecasting Benchmark (`Test Period >= 2017-01-01`)

| Model | MAE (MW) | RMSE (MW) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **LightGBM (1-Day-Ahead, best iter=184)** | **1,518.5** | **1,977.8** | **4.82%** |
| Persistence Baseline (`lag_1`) | 1,919.9 | 2,507.4 | 6.18% |
| Seasonal Naive (`lag_7`) | 3,243.3 | 4,333.1 | 10.20% |
| Holt-Winters (Additive, `s=7`, Multi-Step) | 3,933.9 | 4,640.5 | 13.17% |

- **Error Reduction**: LightGBM cuts RMSE by **-21.1%** vs. Persistence (`lag_1`) and **-54.4%** vs. Seasonal Naive (`lag_7`).
- **SHAP Drivers**: Dominated by `lag_1`, followed by `dayofweek`, `roll_mean_7`, `lag_2`, `lag_364`, and cyclical `dow_sin`/`doy_cos`.

## Residual Stress Test & Operational Insights
- **Near-Zero Global Bias**: Mean signed error `-7.9 MW` (`47.2%` under-forecast days).
- **Peak-Load Under-Forecasting**: Residual scatter against actual load reveals systematic positive residuals (under-forecasting) above `40,000 MW`, where sudden weather shocks cannot be inferred from historical load alone.
- **Seasonal & Weekday Variance**: Highest error occurs in **June** (`MAPE 6.47%`, `MAE 2,079.7 MW`) and **Saturday** (`MAPE 5.63%`, `MAE 1,662.3 MW`), while shoulder months **November** (`2.63%`) and **April** (`3.04%`) are easiest to forecast.
- **Worst Misses**: Driven by abrupt temperature swings and holiday transitions—e.g., `2017-05-20` (`-7,747.7 MW`, `29.5%` APE following the `2017-05-18` `+6,416.7 MW` heat spike), `2018-07-07` (`-6,962.7 MW`), and the `2018-01-05` winter cold snap (`+5,394.0 MW` at `44,197.8 MW` actual load).
- **Production Next Step**: Integrate exogenous weather forecasts (Heating/Cooling Degree Days) and US federal holiday flags to eliminate peak-load under-forecasting.

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d robikscube/hourly-energy-consumption -p data\raw --unzip
jupyter notebook src\notebook.ipynb