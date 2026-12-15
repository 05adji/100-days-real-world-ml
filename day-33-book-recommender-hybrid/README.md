# Day 33: Hybrid Book Recommendation System (Sparse CF + Content TF-IDF)

## Business Problem & Objective
Online bookstores face severe interaction sparsity and cold-start challenges across hundreds of thousands of ISBNs, compounded by implicit shelf clicks (`Book-Rating == 0`) mixed into explicit review logs. This project builds a **leakage-free Hybrid Recommender** combining **Mean-Centered Item-Based Collaborative Filtering** (`scipy.sparse`) with **TF-IDF Title + Author Content Similarity**, evaluated via Leave-One-Out **HitRate@10** and **NDCG@10** across **1,272 held-out readers** and **2,324 canonical book titles**.

## Dataset & Key EDA Findings
- **Source:** [Book Recommendation Dataset (`arashnic/book-recommendation-dataset`)](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset) (`Books.csv`, `Ratings.csv`, `Users.csv`).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Discovered that over **60% of raw ratings equal `0`** (implicit shelf interactions rather than negative reviews), which severely skew average scores if left unfiltered.
  - Caught shifted CSV rows where publisher strings leaked into `Year-Of-Publication`.
  - Canonicalized ratings from `ISBN` to **`Book-Title`** level (`40,357` training interactions across `2,324` books) so hardcover/paperback editions never create duplicate recommendations.

## Leave-One-Out Evaluation Benchmark (`Top-10`, `1,272` Holdout Users)
| Model | HitRate@10 (%) | NDCG@10 | Lift vs. Popularity (NDCG) |
| :--- | :---: | :---: | :---: |
| **Tuned Hybrid (`50% Item-CF + 50% Content`)** | **11.40%** | **0.0656** | **4.82×** |
| Tuned Hybrid (`30% Item-CF + 70% Content`) | **11.56%** | 0.0639 | 4.70× |
| Pure Content (`TF-IDF Title + Author`) | 11.32% | 0.0590 | 4.34× |
| Initial Hybrid (`75% Item-CF + 25% Content`) | 9.04% | 0.0558 | 4.10× |
| Pure Item-Based CF (`Cosine`) | 5.03% | 0.0332 | 2.44× |
| Popularity Baseline (`Bayesian WR`) | 2.75% | 0.0136 | 1.00× |

**Key Takeaway (`alpha_cf` Grid Search):** Untuned 75/25 CF-heavy blending initially trailed Pure Content due to strong author loyalty and sparse book ratings. Sweeping `alpha_cf ∈ [0.0, 1.0]` revealed a clear inverted-U optimum at **`alpha_cf = 0.50`**, lifting `NDCG@10` to **`0.0656`** (+11.2% over Pure Content, +97.6% over Pure Item-CF, and 4.82× over Popularity).

## Key Visuals
- `outputs/eda_book_ratings_sparsity.png` — Implicit (`0`) vs. explicit (`1–10`) rating spike and long-tail ISBN sparsity.
- `outputs/book_recommender_benchmark.png` — Initial Leave-One-Out HitRate@10 and NDCG@10 comparison.
- `outputs/hybrid_alpha_tuning.png` — Grid-search curve proving the `alpha_cf = 0.50` hybrid optimum.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d arashnic/book-recommendation-dataset -p data/raw --unzip
jupyter notebook src/notebook.ipynb