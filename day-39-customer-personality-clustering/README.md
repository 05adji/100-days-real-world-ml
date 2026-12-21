# Day 39 — Customer Personality Segmentation & Campaign ROI Simulation

## Business Problem & Objective
Mass-marketing promotions erode ROI and increase customer fatigue. Using the **Customer Personality Analysis** dataset from Kaggle, this project segments 2,054 cleaned retail customers strictly on demographic, spending, and channel behavior (holding out historical campaign response flags for **leak-free external business validation**) and simulates campaign profitability using the dataset's unit economics.

## Dataset
- **Source**: [Customer Personality Analysis — Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)
- **File**: `marketing_campaign.csv` (tab-separated, 2,240 raw rows × 29 columns → 2,054 rows after cleaning)
- **Clustering Features**: Income, Age, Customer Tenure, Total Children, Partner Status, Total Spend, Total Purchases, Recency, Monthly Web Visits, and Product/Channel Share ratios (`Wine_Share`, `Meat_Share`, `Deal_Share`, `Web_Share`, `Catalog_Share`).
- **Held-Out External Validation Metrics**: `Response` and `AcceptedCmp1–5` (strictly excluded from clustering).

## Key EDA Findings & Data Quality Insights
- **Hidden Delimiter Trap**: Despite the `.csv` extension, the raw file is **tab-separated (`\t`)**.
- **Missing Values**: `Income` contained missing entries, imputed via grouped median within each `Education_Level` tier to prevent global distortion.
- **Zero-Variance Columns**: `Z_CostContact` (`$3`) and `Z_Revenue` (`$11`) are constant across all rows—dropped from clustering, then reused for campaign ROI simulation.
- **Implausible Outliers & Noisy Categories**: Removed biologically impossible birth years (`Year_Birth < 1920`), extreme income outliers (`Income > $200,000`), and consolidated anomalous `Marital_Status` values (`Alone`, `Absurd`, `YOLO`) into `Single`.
- **Skewness**: Monetary and count features were `log1p`-transformed and standardized before PCA (retaining ≥85% variance).

## Methodology & Benchmark Results
Evaluated **K-Means**, **Agglomerative Clustering (Ward)**, and **Gaussian Mixture Models (GMM)** across `k = 2..7` in PCA space:

| Model | k | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :--- | :---: | :---: | :---: | :---: |
| K-Means | 2 | 0.2404 | 1.5992 | 750.42 |
| GMM (Full Cov) | 2 | 0.2326 | 1.6347 | 716.36 |
| Agglomerative (Ward) | 2 | 0.2224 | 1.6872 | 672.84 |
| **K-Means (Selected)** | **3** | **0.2036** | **1.6460** | **628.70** |
| GMM (Full Cov) | 3 | 0.1852 | 1.7411 | 562.20 |
| Agglomerative (Ward) | 3 | 0.1624 | 1.7941 | 512.60 |

- **Surrogate Explainability (Random Forest + SHAP)**: 5-fold CV accuracy **95.52% (±0.33%)**. Top cluster drivers: `Total_Spent`, `Total_Purchases`, `Income`, `NumWebVisitsMonth`, `Deal_Share`, and `Catalog_Share`.
- **2D PCA Projection**: PC1 (`31.4%`) and PC2 (`14.6%`) capture `46.0%` of variance.

## Customer Persona Profiles & External Validation

| Cluster | Persona | Customers (Share) | Avg Income | Avg Spend | Revenue Share | Deal Share | Catalog / Web Share | Held-Out Response |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Affluent Catalog Loyalists | 532 (25.9%) | $74,922 | $1,275.61 | **54.5%** | 6.6% | 28.9% / 23.0% | **25.56%** |
| **2** | Middle-Income Wine Enthusiasts | 729 (35.5%) | $56,750 | $698.71 | 40.9% | 17.7% | 13.5% / 32.2% | 13.85% |
| **1** | Budget Discount-Seekers | 793 (38.6%) | $32,365 | $72.71 | 4.6% | 26.2% | 4.8% / 24.4% | 9.58% |

*Overall baseline response rate: **15.2%** (313 / 2,054). Cluster 0 converts at **1.68×** baseline and **2.67×** Cluster 1.*

## Campaign ROI Simulation (`$3` Cost / `$11` Revenue)
Break-even conversion rate is **27.27%** (`$3 / $11`):

| Strategy / Segment | Contacted | Contact Cost | Gross Revenue | Net Profit | ROI | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cluster 0 | 532 | $1,596 | $1,496 | -$100 | -6.3% | SKIP |
| Cluster 2 | 729 | $2,187 | $1,111 | -$1,076 | -49.2% | SKIP |
| Cluster 1 | 793 | $2,379 | $836 | -$1,543 | -64.9% | SKIP |
| **Mass Blast (All)** | **2,054** | **$6,162** | **$3,443** | **-$2,719** | **-44.1%** | — |
| **Targeted (Profit > $0)** | **0** | **$0** | **$0** | **$0** | **0.0%** | **100% Saved** |

**Business Recommendation**: Under current unit economics, **no segment clears the 27.27% break-even threshold**. Avoid mass-blasting campaigns; instead, either lower per-contact cost (digital email/push channels) or train a supervised propensity model inside **Cluster 0** (only 1.71 pp shy of break-even).

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d imakash3011/customer-personality-analysis -p data\raw --unzip
jupyter notebook src\notebook.ipynb