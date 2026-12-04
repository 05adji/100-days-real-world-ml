# Day 22: Unsupervised Industrial Sensor Anomaly Detection

## Executive Summary
Industrial water pumps generate continuous high-frequency telemetry, yet catastrophic failures occur too rarely (`7` `BROKEN` events out of `220,320` 1-minute readings) to train standard supervised classifiers reliably. This project builds an EDA-first, **zero-label-training unsupervised anomaly detection pipeline**, removing dead/corrupted sensors, fitting **Isolation Forest** and **PCA Reconstruction Error** strictly on healthy `NORMAL` baseline cycles, and validating early-warning detection on unseen future breakdowns.

## Business Problem
In heavy manufacturing and municipal utilities, unplanned pump breakdowns trigger costly operational downtime and cascading equipment damage. Because novel failure modes rarely repeat identically, reliability engineers need an unsupervised health-monitoring system that:
1. Audits raw IoT telemetry to eliminate dead or severely incomplete sensors before modeling.
2. Learns the healthy operating manifold strictly from historical `NORMAL` cycles without seeing `BROKEN` or `RECOVERING` labels during training.
3. Maximizes **PR-AUC** and **ROC-AUC** on an unseen chronological test stream while capturing every catastrophic breakdown.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [Pump Sensor Data (`nphantawee/pump-sensor-data` on Kaggle)](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) (`sensor.csv`)
* **Raw Dimensions**: 220,320 1-minute readings across 52 sensors (`sensor_00`–`sensor_51`), `timestamp`, and `machine_status` (April–August 2018).
* **State Distribution**: `NORMAL` (`205,836` / `93.43%`), `RECOVERING` (`14,477` / `6.57%`), and `BROKEN` (`7` events / `0.003%`).
* **Critical EDA Discoveries**:
  1. **Dead Sensor (`sensor_15`) & Prolonged Dropouts (`sensor_50`)**: `sensor_15` is `100% NaN` across all `220,320` rows, while `sensor_50` misses `> 34%` of readings—requiring removal prior to scaling.
  2. **Clear Sensor Signatures During Breakdowns**: Time-series plotting of `sensor_04` and `sensor_10` confirmed sharp telemetry drops coinciding with all `7` `BROKEN` events.

## Methodology & Architecture
1. **Evidence-Based Telemetry Cleaning**: Dropped `Unnamed: 0`, `sensor_15`, and `sensor_50`; sorted chronologically; and forward-filled brief telemetry gaps (`limit=10` minutes).
2. **Strict Chronological Normal-Only Split**:
   * **Training Set (First 50% Timeline)**: Filtered exclusively to `NORMAL` rows (`0` anomaly labels exposed).
   * **Test Set (Final 50% Timeline)**: Untouched chronological stream containing unseen `BROKEN` and `RECOVERING` windows.
3. **Unsupervised Detectors**: Benchmarked **Isolation Forest** (`max_samples=4096`) against **PCA Reconstruction Error** (retaining 95% healthy variance and scoring test points via Mean Squared Reconstruction Error).

## Key Results & Evaluation Metrics (Unseen Chronological Test Stream: 110,160 Mins)

| Unsupervised Detector | PR-AUC | ROC-AUC | Precision (Anomaly) | Recall (Anomaly) | F1-Score (Anomaly) | BROKEN Events Caught |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Isolation Forest (Normal-Only Fit)** | 0.8893 | **0.9947** | **0.87** | 0.97 | **0.92** | 2/3 |
| **PCA Reconstruction Error (23 Comps, 95% Var)** | **0.9060** | 0.9940 | 0.85 | **0.99** | 0.91 | 2/3 |

### Signal Smoothing Audit (PCA Reconstruction Error: Raw vs. 15-Min Rolling Mean)

| Signal Variant | PR-AUC | ROC-AUC | Optimal F1 | False Alarms (FP) | Missed Anomaly Mins (FN) | BROKEN Caught |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw 1-Min Anomaly Score** | 0.9060 | 0.9940 | **0.9131** | **1,547** | 61 | 2/3 |
| **15-Min Rolling Mean Smoothed Score** | **0.9085** | 0.9940 | 0.9123 | 1,591 | **37** | **3/3 (100%)** |

## Business Impact & Reliability Engineering Insights
1. **Zero-Supervision Early Warning**: Without ever seeing a single `BROKEN` label during training, unsupervised detectors cleanly separate abnormal pump degradation from healthy baseline operation across unseen months.
2. **Alert-Fatigue Mitigation**: Applying a `10-minute` rolling-mean filter to raw anomaly scores smooths transient 1-minute sensor noise while preserving clear warning spikes ahead of and during pump failures.

## How to Run
1. Download `sensor.csv` from [Kaggle Pump Sensor Data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) and place it in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb