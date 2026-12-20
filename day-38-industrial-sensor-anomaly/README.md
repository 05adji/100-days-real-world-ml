# Day 38: Industrial Machine Sensor Anomaly Detection (Predictive Maintenance)

## Business Problem & Objective
Unexpected factory machine failures cause costly production downtime. Because labeled failure logs are often scarce in real plants, this project applies **100% unsupervised anomaly detection** on **10,000 sensor telemetry records** (`3.39%` failure rate), benchmarks four detectors (**Isolation Forest**, **One-Class SVM**, **PCA Reconstruction Error**, and **Local Outlier Factor**), and proves the exact lift from **physics-informed feature engineering**.

## Dataset & Key EDA Findings
- **Source:** [Predictive Maintenance Dataset — AI4I 2020 (`stephanmatzka/predictive-maintenance-dataset-ai4i-2020`)](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) (`ai4i2020.csv`).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Strictly excluded ID columns (`UDI`, `Product ID`) and all 5 failure mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from training features to prevent **target leakage**.
  - Engineered 3 industrial physics features (`Temp_Diff_K`, `Power_W`, `Wear_Torque`) scaled with `RobustScaler` to preserve extreme failure spikes.

## Unsupervised Model Benchmark (`10,000` Readings, Physics-Engineered Features)
| Model | PR-AUC | ROC-AUC | Recall@Top-5% | Recall@Top-10% |
| :--- | :---: | :---: | :---: | :---: |
| **Isolation Forest (`n=300`)** | **0.3192** | **0.8859** | **0.4307** | **0.6254** |
| One-Class SVM (`RBF, nu=0.05`) | 0.3056 | 0.8318 | 0.3717 | 0.5074 |
| PCA Reconstruction Error (`k=4`) | 0.2459 | 0.7621 | 0.3628 | 0.4484 |
| Local Outlier Factor (`k=35`) | 0.2109 | 0.8253 | 0.3333 | 0.4661 |

*Failure Mode Audit (`Isolation Forest @ Top-5% Alerts`):* Caught **`84.2%`** of Power Failures (`PWF`, 80/95) and **`65.3%`** of Overstrain Failures (`OSF`, 64/98), with **`7/8` (`87.5%`)** true failures among the top-8 highest anomaly scores; Random Failures (`RNF`) hit `5.3%` (matching the 5% alert budget, confirming pure noise).

## Ablation Study: Raw 5 Sensors vs. 8 Physics-Engineered Features
| Model | Raw PR-AUC | Physics PR-AUC | PR-AUC Gain | Recall@Top-5% Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Isolation Forest** | 0.1462 | **0.3192** | **+118.3%** | **+22.4 pp** (`20.7% → 43.1%`) |
| One-Class SVM | 0.2263 | 0.3056 | +35.0% | +4.7 pp (`32.5% → 37.2%`) |
| Local Outlier Factor | 0.1885 | 0.2109 | +11.9% | +3.8 pp (`29.5% → 33.3%`) |
| PCA Reconstruction Error | **0.3051** | 0.2459 | -19.4% | -3.5 pp (`39.8% → 36.3%`) |

Adding `Temp_Diff_K`, `Power_W`, and `Wear_Torque` **more than doubled Isolation Forest's PR-AUC (+118.3%)** and Recall@Top-5% (+22.4 pp), whereas linear PCA Reconstruction performed better on raw 5 sensors (`k=3`) because engineered collinear combinations loosen the linear residual subspace.

## Key Visuals
- `outputs/eda_ai4i_sensors.png` — Torque vs. Rotational Speed failure boundaries, tool wear distribution, and failure mode breakdown.
- `outputs/sensor_anomaly_benchmark.png` — Precision-Recall curves, ROC curves, and 2D PCA anomaly score map.
- `outputs/physics_features_ablation.png` — PR-AUC and Recall@Top-5% lift from physics feature engineering.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d stephanmatzka/predictive-maintenance-dataset-ai4i-2020 -p data/raw --unzip
jupyter notebook src/notebook.ipynb