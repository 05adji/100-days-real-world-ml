# Day 30: Credit Card Holder Behavioral Segmentation

## Business Problem & Objective
Credit card issuers must tailor credit limit adjustments, rewards, and delinquency interventions to distinct customer behaviors rather than sending generic campaigns. This project segments **8,950 active credit card holders** using **PCA dimensionality reduction**, **K-Means**, **Gaussian Mixture Models (GMM)**, and **Agglomerative Clustering**, then explains the resulting segments transparently with a **Surrogate LightGBM + SHAP** pipeline.

## Dataset & Key EDA Findings
- **Source:** [Credit Card Dataset for Clustering (`arjunbhasin2013/ccdata`)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) (`CC GENERAL.csv`, 8,950 rows × 18 behavioral variables).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Identified missing values in `MINIMUM_PAYMENTS` (313 rows) and `CREDIT_LIMIT` (1 row); imputed both with **median** rather than mean due to severe right-skewness.
  - Preserved high-spending outliers (representing VIP cardholders) and applied `np.log1p` transformation + standardization instead of dropping them.
  - Engineered banking domain ratios (`CREDIT_UTILIZATION`, `PAYMENT_TO_MIN_RATIO`, `MONTHLY_AVG_PURCHASE`, `CASH_ADVANCE_SHARE`) prior to 85%-variance PCA compression.

## Clustering Benchmark Results (`k = 3–7` on 85%-Variance PCA Factors)
| Model | Best `k` | Silhouette Score | Davies-Bouldin Index |
| :--- | :---: | :---: | :---: |
| **K-Means** | **3** | **0.2575** | **1.5068** |
| Agglomerative (Ward) | 3 | 0.2159 | 1.6089 |
| GMM (Full) | 3 | 0.1949 | 2.0476 |

### Discovered Cardholder Personas (K-Means, `k = 3`)
- **Cluster 0 (3,244 customers, 36.25%) — *High-Value Active Shoppers*:** Highest retail spend (`$2,277.89`), highest credit limit (`$5,632.49`), strong payments (`$2,641.33`), moderate utilization (`0.46`). Target for rewards, travel miles, and tier upgrades.
- **Cluster 1 (2,842 customers, 31.75%) — *Disciplined Low-Risk Payers*:** Lowest balance (`$201.40`), lowest utilization (`0.10`), minimal cash advance (`$22.21`), highest full-payment rate (`28%`). Target for 0% installment promos to grow spend volume.
- **Cluster 2 (2,864 customers, 32.00%) — *Cash-Advance Revolvers (High Risk)*:** Highest balance (`$2,322.14`) and utilization (`0.59`), near-zero retail purchases (`$75.79`), **94% cash-advance share** (`$2,133.11`), and only `3%` full-payment rate. Priority segment for credit-risk monitoring and limit controls.

## Surrogate Explainability (LightGBM + SHAP)
- **Surrogate Fidelity (Holdout Test, 1,790 customers):** **97.15% Accuracy**, **0.9715 Macro F1** (Cluster 0 F1: `0.9715`, Cluster 1 F1: `0.9663`, Cluster 2 F1: `0.9766`).
- **Top Behavioral Drivers (Mean |SHAP|):** Engineered feature `CASH_ADVANCE_SHARE` (`1.5245`) ranked #1 by a wide margin, followed by `BALANCE` (`0.9345`), `PURCHASES` (`0.6950`), `PURCHASES_TRX` (`0.6595`), and `PURCHASES_FREQUENCY` (`0.4321`).

## Key Visuals
- `outputs/eda_cc_distributions.png` — Symmetric-log monetary distributions and feature correlation matrix.
- `outputs/cc_clusters_personas.png` — 2D PCA cluster projection and standardized Z-score behavioral heatmap.
- `outputs/surrogate_shap_clusters.png` — Top 12 SHAP behavioral drivers separating the three cardholder segments.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d