# Day 26: High-Dimensional Manifold Learning & Clustering (PCA vs. t-SNE vs. UMAP)

## Executive Summary
High-dimensional sensor and bioinformatics datasets suffer from the *Curse of Dimensionality* and severe feature redundancy, degrading clustering quality and interpretability. Using `10,299` smartphone accelerometer and gyroscope windows spanning `561` features across `6` human activities, this project conducts an EDA-first dimensionality reduction benchmark—comparing linear **PCA** against non-linear **t-SNE** and **UMAP**, and quantifying unsupervised **K-Means ($K=6$)** cluster alignment via **Silhouette Score**, **Adjusted Rand Index (ARI)**, and **Normalized Mutual Information (NMI)**.

## Business & Engineering Problem
Wearable telemetry generates hundreds of correlated time- and frequency-domain features per 2.56-second window. Engineers need compact, low-dimensional embeddings to visualize behavioral regimes, compress feature storage, and enable crisp unsupervised clustering without exposing ground-truth labels.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [Human Activity Recognition with Smartphones (`uciml/human-activity-recognition-with-smartphones` on Kaggle)](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) (`train.csv` + `test.csv`)
* **Raw Dimensions**: 10,299 windows across 561 sensor features (`0` nulls, `0` duplicates) from `30` participants performing `6` activities (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`).
* **Critical EDA Discoveries**:
  1. **Severe 561D Redundancy**: Thousands of sensor feature pairs exhibit `|r| > 0.95` collinearity across triaxial time and FFT statistics.
  2. **PCA Compression Efficiency**: Just `~63` Principal Components (only `~11%` of the original 561 dimensions) retain **90% of total sensor variance**.
  3. **Linear vs. Non-Linear Separability**: While `tBodyAccMag-mean()` cleanly separates dynamic from static activities and `angle(X,gravityMean)` isolates `LAYING`, linear 2D PCA collapses `SITTING` and `STANDING` together—requiring non-linear manifold methods (**t-SNE / UMAP**) to untangle all 6 physical clusters.

## Methodology & Architecture
1. **Standardization**: Strictly hid `Activity` and `subject` labels and applied `StandardScaler()` across all `561` features.
2. **Linear & Non-Linear Projections**: Evaluated **PCA** (scree variance curve + 2D), **t-SNE** (`perplexity=35` over PCA-50), and **UMAP** (`n_neighbors=20` over PCA-50).
3. **Unsupervised Clustering Benchmark**: Executed `KMeans(n_clusters=6)` across Raw 561D, PCA-90%, t-SNE 2D, and UMAP 2D representations, scoring cluster purity against hidden activity labels via **ARI**, **NMI**, and **Silhouette Score**.

## Key Results & Unsupervised Representation Benchmark (3,500 Windows, K-Means `K=6`)

| Representation | Dimensions | Silhouette Score | Adjusted Rand Index (ARI) | Normalized Mutual Info (NMI) |
| :--- | :--- | :--- | :--- | :--- |
| **Raw High-Dim (561 Features)** | 561 | 0.1143 | 0.4130 | 0.5572 |
| **PCA Compressed (90% Variance)** | 65 | 0.1455 | 0.4128 | 0.5571 |
| **t-SNE 2D Manifold (`Perplexity=35`)** | 2 | 0.4496 | **0.5492** | 0.6459 |
| **UMAP 2D Manifold** | 2 | **0.4985** | 0.5433 | **0.6475** |

### t-SNE Perplexity Sensitivity Audit (Cell 8)

| Perplexity | Silhouette Score | ARI | NMI | Structural Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **5** | 0.3763 | 0.4178 | 0.5396 | Over-fragmented local islands |
| **35** | 0.4496 | 0.5492 | 0.6459 | Balanced local cluster separation |
| **120** | **0.4674** | **0.5532** | **0.6504** | Cleanest global + local separation |

## Business & Engineering Takeaways
1. **Storage & Latency Compression**: PCA compresses `561` features down to `~63` components (`~89%` dimensionality reduction) with zero loss in downstream K-Means clustering fidelity.
2. **Non-Linear Manifolds Unlock Static Posture Discovery**: UMAP and t-SNE dramatically boost both geometric cluster compactness (**Silhouette**) and true activity recovery (**ARI / NMI**) compared to clustering directly in 561D space.

## How to Run
1. Download `train.csv` and `test.csv` from [Kaggle Human Activity Recognition](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) and place them in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb