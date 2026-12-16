# Day 34: Unsupervised Social Media Bot & Spammer Account Detection

## Business Problem & Objective
Social media Trust & Safety teams face constantly evolving spammer and bot accounts that bypass static rule-based filters. This project builds an **unsupervised novelty detection pipeline** trained exclusively on verified **genuine** Instagram profiles (`0%` fake labels exposed during `fit()`), benchmarking **PCA Reconstruction Error**, **Isolation Forest**, and **One-Class SVM (RBF)**, and quantifying the exact performance gap against fully supervised baselines.

## Dataset & Key EDA Findings
- **Source:** [Instagram Fake Spammer Genuine Accounts (`free4ever1/instagram-fake-spammer-genuine-accounts`)](https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts) (`train.csv`, `test.csv`).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Deduplicated training records and isolated **genuine-only** accounts (`fake == 0`) for unsupervised `fit()`, calibrating alert thresholds strictly at the 90th percentile of genuine training scores.
  - Engineered behavioral ratios (`follower_following_ratio`, `posts_per_follower`) and applied `np.log1p()` + `RobustScaler` fitted strictly on genuine accounts so legitimate high-follower influencers do not distort normal boundaries.

## Unsupervised Novelty Detection Benchmark (`0%` Bot Labels in Training)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PCA Reconstruction Error** | 0.9164 | **0.9232** | **0.8936** | 0.7000 | 0.7850 |
| **Isolation Forest** | **0.9206** | 0.9178 | 0.8596 | **0.8167** | **0.8376** |
| One-Class SVM (RBF) | 0.8494 | 0.7402 | 0.8182 | 0.6000 | 0.6923 |

## Zero-Label Unsupervised vs. Full-Label Supervised Gap (`120` Test Accounts)
| Model | Training Labels Used | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Unsupervised: PCA Reconstruction | 0% Bot Labels (Genuine Only) | 0.9164 | 0.9232 | 0.8936 | 0.7000 | 0.7850 |
| Supervised Logistic Regression | 100% Labeled | 0.9797 | 0.9807 | 0.9032 | 0.9333 | 0.9180 |
| **Supervised Random Forest** | **100% Labeled** | **0.9917** | **0.9919** | **0.9062** | **0.9667** | **0.9355** |

**Trust & Safety Audit Insight:** With zero bot examples seen during training, unsupervised novelty detection already captures **~93% of Supervised Random Forest's ROC-AUC** at nearly identical Precision (`89.36%` vs. `90.62%`), catching `42/60` bots with only `5` false alarms (`55 TN`). Error analysis revealed that `100%` of the `18` missed bots uploaded a profile picture to mimic real users while retaining high digit-to-length username ratios (`~0.33`).

## Key Visuals
- `outputs/eda_social_bots.png` — Profile pic absence, username digit ratios, and follower-following separation.
- `outputs/social_bot_detection_audit.png` — Anomaly score separation and behavioral breakdown of TP/FN/TN/FP outcomes.
- `outputs/unsupervised_vs_supervised_bots.png` — Direct comparison between zero-label novelty detection and supervised classifiers.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d free4ever1/instagram-fake-spammer-genuine-accounts -p data/raw --unzip
jupyter notebook src/notebook.ipynb