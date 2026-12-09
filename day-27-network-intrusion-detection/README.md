# Day 27: Unsupervised Network Intrusion & Bot Traffic Detection

## Business Problem & Threat Context
Modern Security Operations Centers (SOC) face zero-day exploits, automated bot scans, and novel intrusion vectors that evade signature-based rules. This project builds an **unsupervised novelty detection pipeline** trained exclusively on verified normal network traffic—exposing zero attack labels during `fit()`—to flag anomalous connections in real time.

## Dataset & Leakage-Free Pipeline
- **Source:** [Network Intrusion Detection (`sampadab17/network-intrusion-detection`)](https://www.kaggle.com/datasets/sampadab17/network-intrusion-detection) (`Train_data.csv`, 25,192 connections × 42 features).
- **Pre-Cleaning EDA Findings:**
  - Removed zero-variance constants (`num_outbound_cmds`, `is_host_login`) that contribute zero signal.
  - Consolidated rare network `service` categories (`< 1%` frequency computed strictly inside normal training traffic) into `'Other'` to prevent high-dimensional OHE noise.
  - Evaluated `np.log1p()` compression on heavily right-skewed byte/count features (`src_bytes`, `dst_bytes`, `duration`, `count`).
- **Zero-Label Training Split:** Fitted `StandardScaler`, `OneHotEncoder`, and all anomaly detectors strictly on 60% of `normal` traffic, evaluating against a held-out test set containing unseen `normal` and `anomaly` connections. Alert thresholds were calibrated at the 95th percentile of normal training scores.

## Model Benchmark Results (Holdout Test Set)
| Model | Threshold (P95) | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest** | `-0.0000` | **0.9828** | **0.9923** | **0.9745** | **0.8984** | **0.9349** |
| PCA Reconstruction Error (24 PCs, 95% Var) | `0.1182` | 0.9657 | 0.9681 | 0.9722 | 0.7953 | 0.8749 |
| Local Outlier Factor (LOF, `novelty=True`) | `-0.0851` | 0.9397 | 0.9468 | 0.9273 | 0.3050 | 0.4591 |

## SOC Operational Audit & Log-Transform Ablation
- **Protocol-Level Audit (Isolation Forest):** Achieved **95.80% Attack Recall** (`4.90%` False Alarm Rate) on `tcp` traffic (14,114 samples), while `icmp` (`58.54%` recall, `1.09%` FAR) and `udp` (`59.92%` recall, `6.48%` FAR) highlight the need for protocol-specific alert thresholds in production.
- **Log1p vs. Raw Feature Ablation:**
  - **Isolation Forest** proved scale-invariant (`PR-AUC 0.9923` with `log1p` vs. `0.9916` raw).
  - **PCA Reconstruction Error** achieved higher separation on raw unlogged features (`PR-AUC 0.9777`, `F1 0.8932`) than `log1p` (`PR-AUC 0.9681`, `F1 0.8749`) because raw byte spikes amplify linear reconstruction residuals.

## Key Visuals
- `outputs/eda_network_intrusion.png` — Traffic class balance, protocol/flag attack rates, and log-byte distributions.
- `outputs/intrusion_detection_audit.png` — Anomaly score separation and per-protocol recall vs. false alarm rate audit.
- `outputs/log_vs_raw_ablation.png` — PR-AUC and False Alarm Rate comparison between `np.log1p()` and raw features.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d sampadab17/network-intrusion-detection -p data/raw --unzip
jupyter notebook src/notebook.ipynb