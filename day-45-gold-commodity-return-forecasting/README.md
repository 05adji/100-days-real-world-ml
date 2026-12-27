# Day 45 — Gold Commodity Return Forecasting & Transaction-Cost Backtest

## Business Problem & Objective
Naive commodity tutorials predict raw non-stationary price levels with same-day features, producing illusory $R^2 \approx 0.99$ leakage. This project models **next-day (`t+1`) stationary Gold ETF (`GLD`) log-returns** strictly from lagged (`<= t`) cross-asset macro returns (S&P 500, Dow Jones, Oil, Gold Miners, Silver, Platinum, EUR/USD, US Dollar Index), testing out-of-sample predictability against the **Random Walk (Zero-Return) baseline** and auditing **real-world transaction-cost drag (`0 / 5 / 10 bps`)**.

## Dataset
- **Source**: [Gold Price Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/sid321axn/gold-price-prediction-dataset)
- **File**: `FINAL_USO.csv` (`1,718` trading days × `81` cross-asset columns, `2011-12-15` to `2018-12-31`, `0` nulls, `0` duplicates)

## Key EDA Findings & Data Quality Insights
- **Leptokurtic Fat Tails**: Daily Gold log-returns span `-9.19%` to `+7.20%` with **excess kurtosis `9.12`** and `84` IQR tail shocks (`4.89%`).
- **Near-50/50 Directionality**: `858` Up days (`49.97%`) vs. `859` Down/flat days (`50.03%`), reflecting high market efficiency.
- **Strictly Causal Features**: All cross-asset returns, momentum, and volatility windows are strictly `<= t` under a chronological 80/20 split.

## Out-of-Sample Return Benchmark (Last 20% Trading Days, Pre-Fees)

| Model | RMSE (bps) | MAE (bps) | Dir. Acc (%) | Cum. Return (%) | Ann. Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold / Zero-Return Baseline** | **61.37** | **46.98** | **50.00%** | -1.01% | -0.08 |
| LightGBM (Shallow Regularized) | 61.39 | 47.09 | 48.24% | 0.00% | 0.00 |
| Ridge Regression (`α=500`) | 61.84 | 47.62 | 47.35% | -0.17% | -0.02 |

- **Empirical EMH Confirmation**: Neither Ridge nor LightGBM beat the `61.37 bps` Zero-Return Random Walk on daily lagged public prices.
- **Regularization-Scale Audit (SHAP = `0.00`)**: Because daily returns are $\mathcal{O}(10^{-3})$, L1 penalty `reg_alpha=1.0` pruned every split, causing LightGBM to predict the constant negative training mean (staying 100% in Cash / `0` trades)—an important practical lesson on scaling targets to basis points before applying L1 penalties in GBDTs.

## Transaction Cost Sensitivity Audit (`0` vs. `5` vs. `10` bps per Switch)

| Strategy | Trades | 0 bps Return (Sharpe / Max DD) | 5 bps Return (Sharpe) | 10 bps Return (Sharpe / Max DD) | 10 bps Fee Drag |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold Gold** | 1 | -1.01% (-0.08 / -13.76%) | -1.06% (-0.08) | **-1.11%** (-0.09 / -13.76%) | -0.10% |
| LightGBM Long/Cash | 0 | 0.00% (0.00 / 0.00%) | 0.00% (0.00) | 0.00% (0.00 / 0.00%) | 0.00% |
| Ridge Long/Cash | **110** | -0.17% (-0.02 / -6.36%) | -5.51% (-0.78) | **-10.57%** (-1.54 / -12.52%) | **-10.40%** |

**Key Takeaway**: Before costs, Ridge appeared to outperform Buy & Hold while halving Max Drawdown (`-6.36%` vs `-13.76%`). After realistic `10 bps` friction, `110` position switches imposed a **`-10.40%` fee drag**, turning Sharpe to **`-1.54`**—proving why turnover control and cost-aware backtesting are mandatory in quantitative finance.

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d sid321axn/gold-price-prediction-dataset -p data\raw --unzip
jupyter notebook src\notebook.ipynb