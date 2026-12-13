# Day 31: Genomic Dimensionality Reduction & Cancer Subtype Discovery

## Clinical Problem & Objective
High-dimensional transcriptomic datasets suffer from the **"Small $n$, Large $p$"** curse of dimensionality (**72 patients × 7,129 genes**). Using the landmark Golub *et al.* acute leukemia microarray dataset, this project applies unsupervised variance filtering, **PCA**, and **t-SNE** to test whether unsupervised clustering recovers **Acute Lymphoblastic Leukemia (ALL)** vs. **Acute Myeloid Leukemia (AML)** subtypes, and benchmarks zero-leakage PCA compression for clinical diagnosis on the original 34-patient independent test cohort.

## Dataset & Key EDA Findings
- **Source:** [Gene Expression Dataset (Golub et al.) (`crawford/gene-expression`)](https://www.kaggle.com/datasets/crawford/gene-expression) (`data_set_ALL_AML_train.csv`, `data_set_ALL_AML_independent.csv`, `actual.csv`).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Identified a transposed microarray layout with **interleaved qualitative `call` columns** and **unsorted patient column IDs** (`39–72`) in the independent set.
  - Dropped `call` metadata, merged all 72 patients across 7,129 gene probes, transposed to `(72, 7129)`, and strictly aligned patient IDs with `actual.csv` (`47 ALL`, `25 AML`).
  - Applied an unsupervised Top-1,000 variance filter and standardization prior to PCA/t-SNE.

## Unsupervised Subtype Discovery Benchmark (`k = 2`)
| Model | Silhouette Score | ARI vs. True Subtype | NMI vs. True Subtype |
| :--- | :---: | :---: | :---: |
| **Agglomerative Ward (`k=2`)** | 0.1143 | **0.0501** | **0.0453** |
| K-Means (`k=2`) | 0.1629 | 0.0046 | 0.0031 |
| GMM Full (`k=2`) | **0.1825** | -0.0365 | 0.0362 |

**Key Scientific Finding:** Unsupervised clustering achieved near-zero ARI (`0.0501`) because **PC1**—the dominant axis of variance driven by housekeeping/nuclear probes (`M16342_at`, `Z29505_at`, `M60858_rna1_at`)—captures non-diagnostic variation, whereas **PC2** cleanly separates ALL (`PC2 < 2`) from AML (`PC2 > 2`).

## Zero-Leakage Clinical Diagnosis Benchmark (Golub Split: 38 Train / 34 Independent Test)
| Model | Features Used | Test Accuracy | Test ROC-AUC | Test F1 (AML) |
| :--- | :---: | :---: | :---: | :---: |
| PCA (`2 PCs`) + Logistic Regression | 2 | **0.9706** | 0.9607 | **0.9630** |
| PCA (`5 PCs`) + Logistic Regression | 5 | 0.9412 | 0.9679 | 0.9231 |
| PCA (`10 PCs`) + Logistic Regression | 10 | 0.9412 | 0.9929 | 0.9231 |
| **PCA (`20 PCs`) + Logistic Regression** | **20** | **0.9706** | **1.0000** | **0.9630** |
| Full 1,000 Genes + Logistic Regression | 1,000 | 0.9706 | 1.0000 | 0.9630 |

Compressing 1,000 high-variance genes into just **20 PCA components** (98% dimensionality reduction, fitted strictly on the 38 training patients) achieves a **perfect `1.0000` ROC-AUC** and **97.06% Accuracy** on the 34 unseen test patients—matching the full 1,000-gene model.

## Key Visuals
- `outputs/eda_genomic_distributions.png` — Raw gene expression intensity distributions and log-variance spread across 7,129 probes.
- `outputs/pca_scree_genomic.png` — PCA cumulative variance curve on the top 1,000 variable genes.
- `outputs/genomic_subtypes_biomarkers.png` — 2D PCA/t-SNE subtype separation (showing PC2 diagnostic axis) and Top-20 PC1 gene heatmap.
- `outputs/golub_pca_classification_audit.png` — Independent test accuracy across PCA dimensions and 5-PC confusion matrix (`20/20 ALL`, `12/14 AML`).

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d crawford/gene-expression -p data/raw --unzip
jupyter notebook src/notebook.ipynb