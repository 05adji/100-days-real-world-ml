# Day 25: Content-Based & Metadata-Driven Movie Recommender Engine

## Executive Summary
Collaborative filtering (Day 24) fails on newly released titles lacking historical user ratings (*item cold-start*). This project builds an EDA-first, metadata-driven content-based recommender across `4,803` TMDB films, resolving duplicate-title merge traps, nested JSON parsing, entity token collisions (`"Chris"`), and low-vote rating mirages (`1-vote 10.0` titles) using **TF-IDF vectorization**, **Cosine Similarity**, and **IMDB Weighted Rating**.

## Business Problem
When a new movie or show is added to a streaming catalog, it must immediately appear in "More Like This" carousels based purely on its creative metadata. The objectives of this project are to:
1. Audit raw TMDB movie and credit tables to prevent duplicate-title merge corruption and parse nested JSON arrays safely.
2. Normalize cast, director, genre, and keyword tokens to eliminate partial-name collisions.
3. Quantitatively benchmark **Plot-Only TF-IDF** against **Weighted Metadata Soup TF-IDF** via **Mean Genre Jaccard@10** and **Catalog Coverage**.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [TMDB 5000 Movie Dataset (`tmdb/tmdb-movie-metadata` on Kaggle)](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (`tmdb_5000_movies.csv` & `tmdb_5000_credits.csv`)
* **Raw Dimensions**: 4,803 movies across 20 metadata columns + 4 credit columns.
* **Critical EDA Discoveries**:
  1. **Duplicate Title Merge Trap**: Three titles (`Batman`, `The Host`, `Out of the Blue`) appear twice with distinct release dates and IDs; merging tables on `title` creates unintended cross-products, requiring an exact `id == movie_id` join.
  2. **Low-Vote Rating Mirage**: Obscure films with `1–5` votes achieve `10.0` ratings—necessitating the **IMDB Weighted Rating** formula ($m = \text{75th percentile votes}$) to balance popularity and quality.
  3. **Hidden Empty JSON Arrays**: Found movies with empty `'[]'` strings in `genres` and `keywords` alongside `3` missing plot `overview` fields.

## Methodology & Architecture
1. **Evidence-Based Cleaning & JSON Parsing**: Joined tables strictly on `id == movie_id`, filled missing overviews, and extracted `genres`, `keywords`, `top-3 cast`, and `director` using `ast.literal_eval()`.
2. **Entity Normalization & Metadata Soup**: Stripped spaces from multi-word entity names (`"Christopher Nolan" -> "christophernolan"`) and weighted `genres` and `director` (`2x`) alongside plot text in `metadata_soup`.
3. **Quantitative Content Evaluation**: Benchmarked **Plot-Only TF-IDF** against **Full Metadata Soup TF-IDF** across `300` seed movies using **Mean Genre Jaccard@10** and **Catalog Coverage (%)**.

## Key Results & Benchmark (300 Seed Movies, Top-10 Recommendations)

| Model | Mean Genre Jaccard@10 | Catalog Coverage (%) |
| :--- | :--- | :--- |
| **Plot-Only TF-IDF (Overview Only)** | 0.2590 | **42.62%** |
| **Full Metadata Soup TF-IDF (Genres+Director+Cast+Keywords+Plot)** | **0.6209** | 40.72% |

### Hybrid Quality-Weighted Re-Ranking Impact (`0.70 × Similarity + 0.30 × IMDB WR/10`)
* **Eliminating Low-Quality Matches (`Avatar`)**: Pure cosine similarity placed low-rated titles (`Dragonball Evolution`, `2.9★`; `Beastmaster 2`, `4.6★`) in the Top-5. Quality re-ranking over the Top-25 candidate pool replaced them with critically acclaimed sci-fi hits (`Terminator 2: Judgment Day`, `7.7★`; `Star Trek Into Darkness`, `7.4★`).
* **Quality Ordering (`The Dark Knight`)**: Promoted `Batman: The Dark Knight Returns, Part 2` (`7.9★`) ahead of `Batman Forever` (`5.2★`).

## Business Impact & Streaming Insights
1. **Solving Item Cold-Start Immediately**: Enriching plot text with normalized `genres`, `director`, and `cast` metadata more than doubles genre-consistency relevance (**Mean Genre Jaccard@10**) for brand-new catalog titles with zero user ratings.
2. **Hybrid Quality Guardrail**: Combining content cosine similarity with **IMDB Weighted Rating** prevents obscure 1-vote films from outranking critically acclaimed titles in "More Like This" carousels.

## How to Run
1. Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from [Kaggle TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and place them in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb