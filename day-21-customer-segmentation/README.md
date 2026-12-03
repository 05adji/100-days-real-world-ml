# Day 21: E-Commerce Customer Segmentation (RFM + K-Means & Hierarchical Clustering)

## Executive Summary
Blanket promotional discounts erode e-commerce margins when sent indiscriminately to both loyal wholesale buyers and dormant one-time shoppers. Opening **Phase 2 (Unsupervised Learning & Recommender Systems)**, this project builds an EDA-first **RFM (Recency, Frequency, Monetary)** segmentation pipeline on `541,909` UK online retail transactions (`4,330+` unique identified customers), resolving encoding issues, cancellation invoices, non-product codes, and severe monetary skewness before benchmarking **K-Means** against **Agglomerative Hierarchical Clustering**.

## Business Problem
Without ground-truth customer tier labels, marketing teams need an unsupervised behavioral segmentation framework to:
1. Sanitize raw point-of-sale logs by removing guest checkouts, duplicate entries, returns/cancellations, and administrative fees.
2. Prevent wholesale outlier spending (`£100k–£280k`) from collapsing Euclidean distance clustering.
3. Quantify cluster quality via **Silhouette Score** and **Davies-Bouldin Index** and translate clusters into actionable lifecycle personas.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [E-Commerce Data (`carrie1/ecommerce-data` on Kaggle)](https://www.kaggle.com/datasets/carrie1/ecommerce-data) (`data.csv`, `ISO-8859-1` encoding).
* **Raw Dimensions**: 541,909 line-item transactions across 8 attributes (Dec 2010 – Dec 2011).
* **Critical EDA Discoveries**:
  1. **Missing Customer IDs & Duplicate Line Items**: `135,080` rows (`24.93%`) lacked a `CustomerID` (guest transactions), alongside `5,268` exact duplicate rows that would inflate `Frequency` and `Monetary` totals.
  2. **Cancellations & Non-Product Noise**: Identified `9,288` cancellation invoices (`InvoiceNo` starting with `'C'`, negative `Quantity`), non-positive `UnitPrice <= 0` rows, and administrative `StockCode` entries (`POST`, `DOT`, `M`, `BANK CHARGES`).
  3. **Extreme Monetary Skewness (`skewness > 19`)**: Raw customer spend ranges from `< £10` to `£280,000+` (B2B wholesalers). Applying `log1p()` compression prior to `StandardScaler()` is essential so K-Means produces balanced, interpretable clusters.

## Methodology & Architecture
1. **Evidence-Based Cleaning**: Removed duplicates and null `CustomerID` records, excluded `'C*'` cancellations, `Quantity <= 0`, `UnitPrice <= 0`, and alphabetic non-product `StockCode`s.
2. **RFM Feature Aggregation & Log-Scaling**: Computed `Recency` (days since last purchase), `Frequency` (unique invoices), and `Monetary` (total valid spend in GBP) per customer, followed by `np.log1p()` + `StandardScaler()`.
3. **Unsupervised Benchmarking**: Evaluated $K \in [2..8]$ across **K-Means (`k-means++`)** and **Agglomerative Clustering (Ward linkage)** using **Elbow Inertia**, **Silhouette Score**, and **Davies-Bouldin Index**, selecting $K=4$ for actionable marketing personas and visualizing via **RFM Snake Plots** and **2D PCA**.

## Key Results & Cluster Evaluation (`K = 4` across 4,335 Unique Customers)

| Algorithm (`K = 4`) | Silhouette Score (Higher = Better) | Davies-Bouldin Index (Lower = Better) |
| :--- | :--- | :--- |
| **K-Means (`k-means++`)** | **0.3367** | **1.0143** |
| **Agglomerative Clustering (Ward)** | 0.2551 | 1.2571 |

### Customer Persona Breakdown (`K = 4` K-Means, 2D PCA Explained Variance: 93.8%)

| Cluster | Persona Name | Customers | Share (%) | Avg Recency (Days) | Avg Frequency | Avg Monetary (£) | Revenue Share (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **3** | **Champions / VIP Wholesalers** | 704 | 16.24% | 11.75 | 13.74 | £8,004.15 | **64.44%** |
| **2** | **Loyal / Cooling Mid-Tier** | 1,175 | 27.10% | 68.88 | 4.14 | £1,791.92 | 24.08% |
| **0** | **Promising / Recent Low-Spend** | 850 | 19.61% | 19.14 | 2.07 | £525.18 | 5.11% |
| **1** | **Hibernating / One-Time Buyers** | 1,606 | 37.05% | 184.57 | 1.32 | £346.98 | 6.37% |

### DBSCAN Density-Based Whale Detection (`eps = 0.5, min_samples = 15`)

| DBSCAN Group | Customers | Customer Share (%) | Avg Frequency | Avg Monetary (£) | Revenue Share (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Outlier / Whale (`-1`)** | 107 | **2.47%** | 25.56 | £28,786.22 | **35.23%** |
| **Regular Customer (`>= 0`)** | 4,228 | 97.53% | 3.71 | £1,339.63 | 64.77% |

## Business Impact & Lifecycle Marketing Strategy
1. **Champions / VIP Wholesalers**: High frequency and highest revenue share—assign dedicated account managers, early stock previews, and volume-tier loyalty perks rather than margin-cutting discount coupons.
2. **Loyal Core**: Recent, repeat buyers—target with cross-sell product bundles to lift average order value.
3. **At-Risk / Cooling Customers**: Previously frequent buyers with rising `Recency`—trigger automated win-back email sequences before churn occurs.
4. **Hibernating / One-Time Buyers**: High `Recency`, single-order low spend—exclude from costly paid retargeting and retain only on low-cost seasonal newsletters.

## How to Run
1. Download `data.csv` from [Kaggle E-Commerce Data](https://www.kaggle.com/datasets/carrie1/ecommerce-data) and place it in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb