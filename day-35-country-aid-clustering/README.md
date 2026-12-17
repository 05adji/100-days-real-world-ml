# Day 35: Global Socio-Economic Country Clustering for Humanitarian Aid Allocation

## Business Problem & Objective
International NGOs need an objective, data-driven way to allocate limited emergency funds across **167 countries** based on child mortality, income, health spending, and macroeconomic stability. This project corrects distorted percentage-of-GDP features into **real USD per capita**, applies **PCA**, and benchmarks **K-Means**, **Hierarchical Ward Clustering**, and **Gaussian Mixture Models (GMM)** to isolate the highest-priority humanitarian aid tier.

## Dataset & Key EDA Findings
- **Source:** [Unsupervised Learning on Country Data (`rohan0301/unsupervised-learning-on-country-data`)](https://www.kaggle.com/datasets/rohan0301/unsupervised-learning-on-country-data) (`Country-data.csv`, 167 countries × 10 columns).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Identified a critical unit distortion: `exports`, `imports`, and `health` are recorded as **% of GDP per capita** rather than real USD, masking actual healthcare purchasing power in low-GDP countries.
  - Detected severe right-skewness and extreme trade/GDPP outliers (`Luxembourg`, `Singapore`, `Malta`), motivating `np.log1p()` compression prior to `StandardScaler`.

## Clustering Benchmark (`167` Countries)
| Model | Silhouette Score | Davies-Bouldin Index |
| :--- | :---: | :---: |
| **K-Means (`k=3`)** | **0.3991** | **0.8660** |
| Hierarchical Ward (`k=3`) | 0.3392 | 1.0175 |
| GMM (`k=3`) | 0.3326 | 0.9772 |
| K-Means (`k=4`) | 0.3228 | 1.1501 |

### Discovered Development Tiers (K-Means, `k = 3`, `PC1+PC2 = 88.1%` Variance)
- **Cluster 2 — *High-Need / Aid Priority* (49 countries):** Child mortality `89.17/1,000`, mean GDPP `$991.10`, health spend **`$57.26`/capita**, life expectancy `60.38 yrs`. Top 10 priority countries: *Haiti, Sierra Leone, Chad, Central African Republic, Mali, Nigeria, Niger, Angola, Congo (Dem. Rep.), Burkina Faso*.
- **Cluster 0 — *Developing* (71 countries):** Child mortality `24.55/1,000`, mean GDPP `$6,108.31`, health spend `$373.35`/capita, life expectancy `71.97 yrs` (*Indonesia, China, Brazil*, etc.).
- **Cluster 1 — *Developed* (47 countries):** Child mortality `5.93/1,000`, mean GDPP `$35,803.40`, health spend `$3,131.08`/capita, life expectancy `79.03 yrs` (*Norway, Luxembourg, Switzerland*, etc.).

## Feature Unit Ablation: Raw `% of GDPP` vs. Real `USD per Capita + Log1p`
| Pipeline | Silhouette Score | Davies-Bouldin Index |
| :--- | :---: | :---: |
| Raw `% of GDPP` (`StandardScaler` only) | 0.2833 | 1.2709 |
| **Real `USD per Capita + Log1p`** | **0.3991 (+40.9%)** | **0.8660 (-31.9%)** |

Converting to real USD + `log1p` caused **25 / 167 countries (15.0%)** to switch development tiers—reclassifying low-GDP nations (*India `$54.68` health/capita, Bangladesh, Nepal, Myanmar, Cambodia*) into **High-Need**, while promoting higher-GDP nations (*Equatorial Guinea `$17,100`, Gabon `$8,750`, South Africa `$7,280`*) into **Developing**.

## Key Visuals
- `outputs/eda_country_socioeconomic.png` — Correlation heatmap and Child Mortality vs. Log(GDPP) colored by Life Expectancy.
- `outputs/country_aid_clusters.png` — PCA 2D cluster map (`88.1%` variance) with priority annotations and Ward dendrogram.
- `outputs/unit_conversion_ablation.png` — Tier migration matrix (25 switched countries) and tier count comparison.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d rohan0301/unsupervised-learning-on-country-data -p data/raw --unzip
jupyter notebook src/notebook.ipynb