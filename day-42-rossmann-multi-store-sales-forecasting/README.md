# Day 42 — Rossmann Multi-Store Sales Forecasting (1,115 Stores)

## Business Problem & Objective
Retail operations across 1,115 Rossmann stores require accurate **6-week daily sales forecasts** to optimize staffing, inventory replenishment, and promotional budgets. This project trains a single **Global Cross-Store LightGBM** model on `log1p(Sales)` to align directly with the industry-standard **RMSPE (Root Mean Squared Percentage Error)** metric under a strict chronological 6-week validation split, paired with SHAP explainability and a per-store tail-error audit.

## Dataset
- **Source**: [Rossmann Store Sales — Kaggle](https://www.kaggle.com/datasets/pratyushakar/rossmann-store-sales)
- **Files**: `train.csv` (`1,017,209` daily rows across `1,115` stores, `2013-01-01` to `2015-07-31`) and `store.csv` (`1,115` store profiles)

## Key EDA Findings & Data Quality Insights
- **Future Leakage Trap (`Customers`)**: Daily foot traffic is unknown 6 weeks in advance and was dropped immediately from modeling features.
- **Closed & Zero-Sales Filtering**: Audited `172,817` closed-store rows (`16.99%`) plus `54` anomalous open-store rows with `Sales == 0`; retained `844,338` open positive-sales records (mean `€6,955.5`, median `€6,369.0`, `3.64%` IQR outliers).
- **Missing Store Metadata**: `CompetitionDistance` (`0.27%` missing) imputed via median; `CompetitionOpenSince*` (`31.75%`) and `Promo2*` (`48.79%`) explicitly flagged and zero-filled.
- **Leak-Free Store Aggregates**: Historical `Store × DayOfWeek × Promo` medians, store means, and standard deviations were computed **strictly from `< 2015-06-19`**.

## 6-Week Validation Benchmark (`>= 2015-06-19`, 1,115 Stores)

| Model | RMSPE (%) | MAE (€) | RMSE (€) |
| :--- | :---: | :---: | :---: |
| Historical Median (`Store × DOW × Promo`) | 14.40% | €760.4 | €1,140.9 |
| **Global LightGBM (`log1p` target, 1,500 trees)** | **12.26%** | **€591.5** | **€867.3** |

- **Improvement over Baseline**: **-2.14 pp RMSPE** (-14.9% relative), **-22.2% MAE**, and **-24.0% RMSE**.
- **Top SHAP Drivers**: `Hist_Median_SDP`, `Hist_Store_Mean`, `Day` (capturing end-of-month payday spikes), `Promo`, `Year`, and `DayOfWeek`.

## Store-Level Error Audit & Business Insights
- **Tight Core Accuracy vs. Renovation Outliers**: Across all 1,115 stores, **median per-store RMSPE is `10.48%`** (IQR `9.09% – 12.72%`, P90 `15.66%`), while global RMSPE (`12.26%`) is pulled upward by a few tail anomalies.
- **Partial-Closure / Renovation Effect**: 3 of the top 4 worst stores—**Store 292 (`110.10%`, 19 open days)**, **Store 909 (`83.21%`, 23 open days)**, and **Store 876 (`43.75%`, 23 open days)**—operated far fewer than the standard `37` validation days, reflecting renovation/reopening demand shocks.
- **Promo Lift & Predictability**: Active promos lift average daily sales by **+42.9%** (`€8,437.7` vs. `€5,905.4`), yet LightGBM achieves **lower percentage error on Promo days (`11.68%` vs. `12.68%`)**.
- **StoreType Performance**: Type `b` (`17` high-volume stores, avg `€10,831.5`) achieves the lowest RMSPE (`10.62%`), followed by `d` (`11.61%`), `c` (`12.29%`), and `a` (`12.66%`).

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d pratyushakar/rossmann-store-sales -p data\raw --unzip
jupyter notebook src\notebook.ipynb