# Day 18: Industrial Predictive Maintenance & Machine Failure Engine

## Executive Summary
Unplanned CNC milling machine downtime disrupts manufacturing throughput and increases emergency repair costs. This project builds an EDA-first, physics-informed predictive maintenance pipeline on `10,000` industrial sensor readings (AI4I 2020), eliminating post-failure mode target leakage (`TWF, HDF, PWF, OSF, RNF`), engineering mechanical power and thermal gradient features, benchmarking **Logistic Regression** against **LightGBM**, and explaining root-cause failure drivers via **SHAP**.

## Business Problem
With only `3.39%` failure prevalence (`339` failures out of `10,000` cycles), maintenance teams require high-precision early alerts that catch impending breakdowns (**Recall**) without overwhelming technicians with false maintenance stops (**Precision**). The objectives of this project are to:
1. Audit raw telemetry prior to cleaning to remove post-failure diagnostic flags (`TWF–RNF`) and sanitize bracketed unit headers.
2. Translate mechanical engineering domain principles into explicit interaction features (`mechanical_power_w`, `temp_diff_k`, `tool_overstrain_min_nm`).
3. Optimize **PR-AUC** and **F1-Score** under severe class imbalance.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [Predictive Maintenance Dataset (AI4I 2020) (`stephanmatzka/predictive-maintenance-dataset-ai4i-2020` on Kaggle)](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) (`ai4i2020.csv`)
* **Raw Dimensions**: 10,000 sensor cycles across 14 attributes (`0` missing values, `0` duplicate rows).
* **Target Distribution**: `3.39%` Machine Failure (`339` cycles) vs. `96.61%` Normal Operation (`9,661` cycles).
* **Critical EDA Discoveries**:
  1. **Post-Failure Target Leakage (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`)**: These five binary flags indicate *which* failure mode occurred after the machine stopped; dropping them strictly before modeling prevents unrealistic ~99.9% leakage scores.
  2. **Non-Linear Physical Failure Boundaries**: Scatter profiling confirmed sharp failure clusters when temperature differential drops below `8.6 K` at `< 1,380 rpm` (heat dissipation failure) and at extreme torque-speed combinations (power & overstrain failures).
  3. **Outliers Are the Failure Signal**: Extreme `Torque [Nm]` and `Rotational speed [rpm]` tails directly correspond to mechanical power failures and must be preserved rather than clipped.

## Methodology & Architecture
1. **Evidence-Based Cleaning**: Removed `UDI`, `Product ID`, and all five post-failure mode flags (`TWF–RNF`), and sanitized column names into clean `snake_case`.
2. **Physics-Informed Feature Engineering**:
   * `temp_diff_k`: `process_temp_k - air_temp_k` capturing thermal dissipation efficiency.
   * `mechanical_power_w`: Shaft power in Watts ($\tau \times \omega$, where $\omega = 2\pi \cdot \text{RPM} / 60$).
   * `tool_overstrain_min_nm`: Cumulative mechanical stress (`tool_wear_min × torque_nm`).
   * `torque_per_rpm`: Load-to-speed ratio isolating high-torque stall regimes.
3. **Imbalanced Sensor Benchmarking**: Benchmarked balanced `LogisticRegression` against cost-sensitive `LGBMClassifier` (`scale_pos_weight = sqrt(imbalance_ratio)`) with Precision-Recall threshold optimization.

## Key Results & Evaluation Metrics (Test Set: 2,000 Sensor Cycles)

| Model | PR-AUC (Primary) | ROC-AUC | Optimal Threshold | Precision (Failure) | Recall (Failure) | F1-Score (Failure) | False Alarms (FP) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression (Baseline)** | 0.4178 | 0.9385 | 0.7854 | 0.37 | 0.72 | 0.49 | 85 |
| **LightGBM (Physics-Informed Engine)** | **0.8993** | **0.9842** | 0.9156 | **1.00** | **0.82** | **0.90** | **0** |

### Ablation Study: Raw Sensors vs. Physics-Informed Features (LightGBM)

| Feature Set | PR-AUC | ROC-AUC | Optimal F1-Score |
| :--- | :--- | :--- | :--- |
| **Raw Sensors Only (6 Columns)** | 0.8050 | 0.9732 | 0.7907 |
| **Physics-Informed (+ Power, Temp Diff, Overstrain)** | **0.8993** | **0.9842** | **0.9032** |

## Business Impact & Maintenance Recommendations
1. **Automated Threshold Dispatch**: Combining physics-engineered features with LightGBM dramatically improves failure detection over linear baselines, enabling automated preventive maintenance alerts with minimal false technician dispatches.
2. **Proactive Sensor Guardrails**: SHAP highlights `mechanical_power_w`, `temp_diff_k`, `tool_overstrain_min_nm`, and `torque_nm` as top root-cause drivers—allowing PLC controllers to throttle spindle load before reaching overstrain (`11,000+ min·Nm`) or heat-dissipation (`< 8.6 K`) thresholds.

## How to Run
1. Download `ai4i2020.csv` from [Kaggle Predictive Maintenance Dataset (AI4I 2020)](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) and place it in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb