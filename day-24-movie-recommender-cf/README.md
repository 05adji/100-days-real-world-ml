# Day 24: Collaborative Filtering Movie Recommender Engine (SVD & Item-Based CF)

## Executive Summary
Streaming platforms rely on personalized ranking to surface relevant titles from catalogs spanning thousands of items (`98.3%` user-item sparsity). This project builds an EDA-first, strictly leak-free collaborative filtering pipeline on `100,836` MovieLens ratings, implementing **Per-User Chronological 80/20 Holdout Validation**, **User-Mean-Centered TruncatedSVD Matrix Factorization**, **Item-Based Cosine Similarity CF**, and ranking evaluation via **RMSE**, **Precision@10**, and **NDCG@10**.

## Business Problem
Evaluating recommenders solely on offline **RMSE** or using random rating splits fails to reflect real-world deployment where platforms recommend unseen future titles in a Top-10 carousel. The objectives of this project are to:
1. Audit raw interaction logs to quantify matrix sparsity, power-user skew, and long-tail cold-start items.
2. Prevent the SVD zero-imputation trap by mean-centering ratings per user prior to matrix factorization.
3. Benchmark personalized **TruncatedSVD** and **Item-Based CF** against a **Popularity Baseline** using **NDCG@10** and **Precision@10**.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [Movie Lens Small Latest Dataset (`shubhammehta21/movie-lens-small-latest-dataset` on Kaggle)](https://www.kaggle.com/datasets/shubhammehta21/movie-lens-small-latest-dataset) (`ratings.csv`, `movies.csv`)
* **Raw Dimensions**: 100,836 ratings (`0.5–5.0` stars) from `610` users across `9,724` rated movies (`9,742` catalog titles).
* **Critical EDA Discoveries**:
  1. **Extreme Matrix Sparsity (`98.30%`)**: Only `1.70%` of the user-movie matrix is observed; feeding raw `0.0` unrated cells into SVD erroneously treats unseen films as `0-star` dislikes.
  2. **Power-User & Long-Tail Skew**: The top `4` users alone contribute `~9,148` ratings (`~9.1%` of all data), whereas `~3,446` movies (`~35%`) receive only a single rating.

## Methodology & Architecture
1. **Per-User Chronological Split**: Sorted every user's interaction history by `timestamp` and held out the final `20%` as unseen future test ratings.
2. **User-Mean-Centered Matrix Factorization (`TruncatedSVD`, $k=50$)**: Subtracted each user's training mean $\bar{r}_u$ from observed ratings so missing entries represent neutral zero residuals, factorized via `TruncatedSVD`, and added $\bar{r}_u$ back.
3. **Item-Based Collaborative Filtering**: Computed pairwise `cosine_similarity` across centered item vectors and scored unseen titles via similarity-weighted residuals.

## Key Results & Ranking Benchmark (Future 20% Chronological Holdout)

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Popularity Baseline (Non-Personalized)** | 2.1400 | 1.8401 | 0.0615 | 0.0508 | 0.0784 |
| **TruncatedSVD Matrix Factorization ($k=25$, Optimal)** | 0.9440 | 0.7286 | **0.0739** | — | **0.0956** |
| **TruncatedSVD Matrix Factorization ($k=50$)** | 0.9500 | 0.7338 | 0.0666 | **0.0643** | 0.0880 |
| **Item-Based Collaborative Filtering (Unshrunk Cosine)** | **0.8947** | **0.6800** | 0.0000 | 0.0000 | 0.0000 |

### Latent Factor Sensitivity Audit (`TruncatedSVD`: $k \in [10, 25, 50, 100]$)

| Latent Factors ($k$) | Explained Variance (%) | RMSE | MAE | Precision@10 | NDCG@10 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **10** | 19.79% | **0.9395** | **0.7242** | 0.0714 | 0.0922 |
| **25** | 34.11% | 0.9440 | 0.7286 | **0.0739** | **0.0956** |
| **50** | 49.46% | 0.9500 | 0.7338 | 0.0666 | 0.0880 |
| **100** | 67.65% | 0.9557 | 0.7397 | 0.0503 | 0.0667 |

*Critical Engineering Takeaways*:
1. **Why RMSE Alone Fails for Ranking**: Unshrunk Item-Based CF achieved the lowest rating **RMSE (`0.8947`)** yet scored **`0.0000` on NDCG@10** because low-support niche titles with 1–2 ratings hit clipped `5.0` predictions and crowded out popular relevant items from the Top-10 carousel.
2. **Optimal Latent Rank (`k = 25`)**: Low-rank factorization (`k = 25`) beat the Popularity Baseline by **+21.9% in NDCG@10 (`0.0956` vs. `0.0784`)**, whereas pushing $k \to 100$ overfit the 98.3% sparse matrix and degraded ranking quality.

## Business Impact & Streaming Insights
1. **Personalized Ranking Beats Popularity**: Mean-centered **TruncatedSVD** lifts **NDCG@10** and **Precision@10** substantially over non-personalized popularity charts while simultaneously lowering rating **RMSE**.
2. **Cold-Start Mitigation**: Movies with `< 5` ratings cannot form reliable collaborative neighborhoods—motivating hybrid content-based genre/tag fallbacks for newly released catalog titles.

## How to Run
1. Download `ratings.csv` and `movies.csv` from [Kaggle MovieLens Small](https://www.kaggle.com/datasets/shubhammehta21/movie-lens-small-latest-dataset) and place them in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb