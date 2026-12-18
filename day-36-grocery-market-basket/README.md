# Day 36: Retail Market Basket Analysis & Association Rule Mining

## Business Problem & Objective
Supermarket merchandising teams aim to increase Average Order Value (AOV) through strategic product placement, combo bundles, and checkout recommendations. This project mines **trip-level grocery baskets** (`14,963` trips across `167` unique items) using **FP-Growth** and **Apriori**, benchmarks algorithm speedups, and audits how wrong basket definitions inflate spurious cross-sell signals.

## Dataset & Key EDA Findings
- **Source:** [Groceries Dataset (`heeraldedhia/groceries-dataset`)](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) (`Groceries_dataset.csv`).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Deduplicated exact `(Member_number, Date, itemDescription)` entries and normalized item text before binary one-hot encoding (`1.52%` matrix density, `2.54` average unique items per trip).
  - Defined a realistic shopping trip as `(Member_number, Date)` rather than pooling a customer's entire multi-year purchase history.

## Algorithm Benchmark (`min_support = 0.001`, Trip-Level)
| Algorithm | Frequent Itemsets | Runtime (sec) | Speedup |
| :--- | :---: | :---: | :---: |
| Apriori | 750 | 1.1071 | 1.00× |
| **FP-Growth** | **750** | **0.3143** | **3.52×** |

## Top Association Rules (`142` Rules Total, `lift >= 1.1`)
| Antecedent | Consequent | Support | Confidence | Lift |
| :--- | :--- | :---: | :---: | :---: |
| `whole milk, yogurt` | `sausage` | 0.0015 | 0.1317 | **2.1829** |
| `sausage, whole milk` | `yogurt` | 0.0015 | 0.1642 | 1.9118 |
| `specialty chocolate` | `citrus fruit` | 0.0014 | 0.0879 | 1.6538 |
| `sausage, yogurt` | `whole milk` | 0.0015 | **0.2558** | 1.6199 |
| `flour` | `tropical fruit` | 0.0011 | 0.1096 | 1.6171 |
| `beverages` | `sausage` | 0.0015 | 0.0927 | 1.5368 |

## Basket Definition Audit: Trip-Level vs. Customer-Level (`max_len = 2`, `lift >= 1.1`)
| Basket Definition | Total Baskets | Avg Items | Density | Pairwise Rules | Mean Support | Mean Confidence | Mean Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trip-Level (`Member + Date`)** | 14,963 | 2.54 | 1.52% | **118** | 0.0015 | 0.0524 | 1.2629 |
| Customer-Level (`Member Only, 2 Yrs`) | 3,898 | 8.92 | 5.34% | 7,970 *(67.5×)* | 0.0078 | 0.1222 *(2.33×)* | 1.4901 |

Across **110 shared pairwise rules**, pooling purchases across two years inflated **Support by 9.15×–12.00×** (e.g., `tropical fruit -> flour` jumped **12.00×**, `citrus fruit -> specialty chocolate` **11.15×**), demonstrating how misdefined basket boundaries generate severe false cross-selling recommendations.

## Key Visuals
- `outputs/eda_groceries.png` — Top 15 items, trip-level basket size distribution, and monthly sales volume.
- `outputs/market_basket_rules.png` — Support vs. Confidence colored by Lift and pairwise cross-sell Lift heatmap.
- `outputs/trip_vs_customer_basket_audit.png` — Visual proof of rule-count and confidence inflation under customer-level pooling.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d heeraldedhia/groceries-dataset -p data/raw --unzip
jupyter notebook src/notebook.ipynb