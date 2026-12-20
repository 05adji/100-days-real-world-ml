# Day 37: Movie Recommender System (Collaborative Filtering & SVD Matrix Factorization)

## Business Problem & Objective
Streaming platforms rely on personalized recommendations to boost retention and watch time. Using **MovieLens Small** (`100,836` ratings across `610` users), this project enforces a **leakage-free chronological 80/20 per-user split** (predicting each user's latest `20%` ratings from their earliest `80%`), benchmarks four recommenders, audits **cold-start / long-tail errors**, and sweeps SVD latent dimensions to expose overfitting.

## Dataset & Key EDA Findings
- **Source:** [Movie Lens Small Latest Dataset (`shubhammehta21/movie-lens-small-latest-dataset`)](https://www.kaggle.com/datasets/shubhammehta21/movie-lens-small-latest-dataset) (`ratings.csv`, `movies.csv`).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Identified extreme user-item sparsity (`~98.3%` empty) and heavy long-tail popularity skew across movies.
  - Enforced a per-user **chronological 80/20 split** on `timestamp`, exposing **`1,702` cold-start test ratings** (unseen movies in train).

## Model Benchmark (Chronological Test Set)
| Model | RMSE | MAE | Improvement vs. Global Mean (RMSE) |
| :--- | :---: | :---: | :---: |
| **Item-Item Cosine kNN (`k=15`)** | **0.9031** | **0.6888** | **-15.5%** |
| Bias + TruncatedSVD (`k=20`) | 0.9064 | 0.6955 | -15.2% |
| Regularized User+Item Bias | 0.9134 | 0.7017 | -14.5% |
| Global Mean Baseline | 1.0684 | 0.8367 | Baseline |

## Cold-Start & Long-Tail Error Audit (`Bias + TruncatedSVD, k=20`)
| Popularity Bucket (Train Ratings) | Test Ratings | RMSE |
| :--- | :---: | :---: |
| Cold-Start (`0`) | 1,702 | **1.0028** |
| Rare (`1–5`) | 3,905 | 0.9370 |
| **Niche (`6–20`)** | 5,003 | **0.8756** |
| Popular (`21–50`) | 5,113 | 0.8858 |
| Blockbuster (`>50`) | 4,694 | 0.8983 |

## SVD Latent Factor Tuning (`k`) vs. Overfitting Audit
| Latent Factors (`k`) | Explained Variance (%) | Train RMSE | Test RMSE | Overfit Gap |
| :---: | :---: | :---: | :---: | :---: |
| 5 | 10.77% | 0.7855 | 0.9070 | 0.1214 |
| 10 | 17.47% | 0.7484 | 0.9073 | 0.1589 |
| **20** | **27.63%** | **0.6935** | **0.9064** | **0.2130** |
| 40 | 42.06% | 0.6069 | 0.9076 | 0.3007 |
| 80 | 59.97% | 0.4852 | 0.9103 | 0.4251 |
| 120 | 71.26% | 0.3935 | 0.9116 | **0.5181** |

Increasing `k` beyond `20` slashes Train RMSE to `0.3935` while degrading chronological Test RMSE to `0.9116`, widening the overfitting gap to **`0.5181`**.

## Key Visuals
- `outputs/eda_movielens.png` — Rating distribution, log-scale long-tail movie popularity, and user activity skew.
- `outputs/recommender_benchmark_audit.png` — RMSE model comparison and cold-start error breakdown by popularity bucket.
- `outputs/svd_latent_k_tuning.png` — Train vs. Test RMSE curve pinpointing the `k=20` sweet spot.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d shubhammehta21/movie-lens-small-latest-dataset -p data/raw --unzip
jupyter notebook src/notebook.ipynb