# Day 19: E-Commerce Shipping SLA & Delivery Delay Risk Engine

## Executive Summary
Late parcel deliveries drive customer support escalations and erode marketplace retention. This project builds an EDA-first delivery-timeliness classifier on `10,999` e-commerce shipments, resolving a common target-encoding trap (`1 = Delayed`, `0 = On Time`), uncovering a sharp `10%` promotional discount fulfillment cliff, benchmarking **Logistic Regression** against depth-regularized **LightGBM**, and quantifying operational delay drivers via **SHAP**.

## Business Problem
Predicting which orders will breach their delivery SLA enables warehouse managers to prioritize dispatch queues or upgrade shipping modes proactively. The objectives of this project are to:
1. Audit raw shipment logs prior to modeling to expose promotional bottlenecks and bimodal parcel-weight regimes.
2. Separate deterministic promotional delays (`Discount_offered > 10%`) from stochastic regular-order variance.
3. Evaluate performance via **ROC-AUC**, **PR-AUC**, and **F1-Score** without relying on post-shipment leakage.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [E-Commerce Shipping Data (`prachi13/customer-analytics` on Kaggle)](https://www.kaggle.com/datasets/prachi13/customer-analytics) (`Train.csv`)
* **Raw Dimensions**: 10,999 shipments across 12 attributes (`0` missing values, `0` duplicate rows).
* **Target Distribution (`Reached.on.Time_Y.N`)**: `59.67%` Delayed (`1`) vs. `40.33%` On-Time (`0`).
* **Critical EDA Discoveries**:
  1. **Target Label Convention**: `Reached.on.Time_Y.N == 1` indicates the shipment **did NOT arrive on time** (`Delayed`); renaming it explicitly to `is_delayed` prevents inverted business logic.
  2. **The `10%` Promotional Discount Cliff**: 100% of orders with `Discount_offered > 10%` experienced delivery delays, reflecting severe warehouse congestion during heavy promotional campaigns.
  3. **Bimodal Parcel Weight**: `Weight_in_gms` clusters sharply into two distinct regimes (`1,000–2,000 g` and `4,000–6,000 g`), interacting strongly with discount depth and product cost.

## Methodology & Architecture
1. **Evidence-Based Cleaning**: Removed the sequential `ID` column and renamed `Reached.on.Time_Y.N` to `is_delayed`.
2. **Supply Chain Feature Engineering**:
   * `is_heavy_promo_discount`: Captures the `> 10%` discount fulfillment bottleneck threshold.
   * `value_per_kg`, `discount_amount_usd`, & `net_product_cost`: Encodes unit value density and effective promotional margin.
   * `is_heavy_parcel`: Flags the upper bimodal weight cluster (`>= 4,000 g`).
3. **Regularized Benchmarking**: Benchmarked `LogisticRegression(C=0.5)` against depth-regularized `LGBMClassifier(max_depth=4, reg_lambda=5.0)`.

## Key Results & Evaluation Metrics (Test Set: 2,200 Shipments)

| Model | ROC-AUC | PR-AUC | Accuracy | Precision (Delayed) | Recall (Delayed) | F1-Score (Delayed) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression (Baseline)** | 0.7348 | 0.8511 | **0.6850** | 0.87 | **0.55** | **0.68** |
| **LightGBM (Shipping SLA Engine)** | **0.7470** | **0.8551** | 0.6823 | **0.92** | 0.51 | 0.66 |

### Sub-Population Audit: Promo vs. Regular Orders (LightGBM)

| Segment | Orders | Delay Rate (%) | ROC-AUC | PR-AUC | Accuracy | F1-Score (Delayed) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **All Test Orders (Combined)** | 2,200 | 59.68% | 0.7470 | 0.8551 | 0.6823 | 0.6589 |
| **Promo Orders (`Discount > 10%`)** | 521 | 100.00% | N/A (Single Class) | 1.0000 | 1.0000 | 1.0000 |
| **Regular Orders (`Discount <= 10%`)** | 1,679 | 47.17% | 0.5805 | 0.6013 | 0.5837 | 0.3059 |

*Key Insight*: Global metrics (`ROC-AUC: 0.7470`) are heavily inflated by the deterministic `Discount > 10%` warehouse bottleneck. Predicting delays on regular orders (`ROC-AUC: 0.5805`, `Recall: 0.19`) is fundamentally bottlenecked by missing transit features (route distance, carrier SLA history, and live warehouse backlog).

## Business Impact & Logistics Recommendations
1. **Separate SLA Buffers for Flash Sales**: Because `Discount_offered > 10%` guarantees SLA breaches under current warehouse capacity, e-commerce checkout pages should automatically extend promised delivery windows (+2 days) on heavily discounted SKUs to prevent expectation mismatch.
2. **Pre-Dispatch Priority Triage**: For regular orders (`Discount_offered <= 10%`), SHAP highlights `Weight_in_gms`, `Cost_of_the_Product`, and `Customer_care_calls` as top signals—flagging high-value parcels before courier handoff.

## How to Run
1. Download `Train.csv` from [Kaggle E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics) and place it in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb