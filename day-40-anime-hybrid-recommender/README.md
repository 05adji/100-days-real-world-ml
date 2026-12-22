# Day 40 — Anime Hybrid Recommender System (Phase 2 Capstone)

## Business Problem & Objective
Streaming platforms must balance **personalization accuracy** against **catalog discovery** so long-tail titles are not buried by popularity bias. As the **Phase 2 Capstone**, this project builds a **Hybrid Recommender System** combining **User-Centered TruncatedSVD (Collaborative Filtering)** and **TF-IDF Genre/Type Metadata Soup (Content-Based)** on 7.8M+ MyAnimeList interactions, audited with **HitRate@10**, **NDCG@10**, **Catalog Coverage**, **Average Recommendation Popularity**, and a **popularity-penalized diversity re-ranker**.

## Dataset
- **Source**: [Anime Recommendations Database — Kaggle](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database)
- **Files**: `anime.csv` (12,294 titles × 7 columns) and `rating.csv` (7,813,737 interactions × 3 columns).
- **Memory Optimization**: Downcasted `rating.csv` dtypes (`int32`/`int8`) and built sparse CSR matrices for fast laptop execution.

## Key EDA Findings & Data Quality Insights
- **Implicit Feedback Sentinel (`-1`) Trap**: `rating == -1` denotes a watched-but-unrated title and must be separated from explicit ratings (`1..10`) to prevent severely distorting latent user embeddings.
- **Metadata Hygiene**: Handled missing values in `genre`, `type`, and `rating`, decoded HTML entities in anime titles (e.g., `&#039;`), and coerced `"Unknown"` strings in `episodes`.
- **Long-Tail Popularity Skew**: Community membership is heavily skewed, motivating both coverage and average-popularity auditing alongside Top-10 ranking metrics.

## Benchmark Results (1,000 Users, Leave-3-Out Liked Items)
SVD (`k=40` latent factors) explains **19.10%** of variance in the user-centered training matrix.

| Model | HitRate@10 | NDCG@10 | Catalog Coverage | Avg Rec Popularity |
| :--- | :---: | :---: | :---: | :---: |
| Popularity Baseline | 26.3% | 0.0727 | 1.41% | 2,649.8 |
| Pure Content (`alpha=0.0`) | 10.0% | 0.0263 | 24.86% | 382.0 |
| Hybrid (`alpha=0.25`) | 13.0% | 0.0378 | 24.92% | 417.0 |
| Hybrid (`alpha=0.50`) | 19.1% | 0.0669 | 24.94% | 523.6 |
| Hybrid (`alpha=0.70`) | 32.5% | 0.1160 | 22.91% | 850.3 |
| **Hybrid (`alpha=0.85`, Champion)** | **41.6%** | **0.1449** | **14.81%** | **1,306.8** |
| Pure SVD CF (`alpha=1.0`) | 39.4% | 0.1288 | 7.70% | 1,466.4 |

*Key takeaway*: Adding just 15% content signal (`alpha=0.85`) beats **both** Pure SVD CF (+12.5% NDCG@10, 1.92× wider coverage) and the Popularity Baseline (+99.3% NDCG@10, 10.5× wider coverage).

## Diversity Boost: Popularity-Penalized Re-Ranking
Applying `score_reranked = score_hybrid - λ * item_pop_norm` on the `alpha=0.85` hybrid champion:

| Lambda (`λ`) | HitRate@10 | NDCG@10 | NDCG Δ vs `λ=0` | Catalog Coverage | Coverage Gain | Avg Rec Popularity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 41.6% | 0.1449 | 0.00% | 14.81% | +0.00 pp | 1,306.8 |
| **0.05 (Sweet Spot)** | **37.9%** | **0.1360** | **-6.14%** | **18.99%** | **+4.18 pp** | **1,108.7** |
| 0.10 | 35.3% | 0.1280 | -11.66% | 21.91% | +7.10 pp | 923.8 |
| 0.20 | 28.2% | 0.1043 | -28.02% | 25.48% | +10.67 pp | 605.7 |
| 0.35 | 19.1% | 0.0717 | -50.52% | 26.95% | +12.14 pp | 316.5 |

*At `λ=0.05`, the re-ranked hybrid still outperforms Pure SVD CF on **both** NDCG@10 (`0.1360` vs `0.1288`) and Catalog Coverage (`18.99%` vs `7.70%` — **2.47× wider**).*

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d CooperUnion/anime-recommendations-database -p data\raw --unzip
jupyter notebook src\notebook.ipynb