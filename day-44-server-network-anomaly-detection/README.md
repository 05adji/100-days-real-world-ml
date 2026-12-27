# Day 44 — Server Network Traffic & Outage Anomaly Detection (AWS CloudWatch / NAB)

## Business Problem & Objective
SRE and AIOps teams need real-time anomaly detection on server telemetry to catch traffic spikes, misconfigurations, and outages early **without triggering on-call alert fatigue**. This project benchmarks three **strictly causal (streaming-safe)** detectors—Rolling Z-Score, MAD Modified Z-Score, and Multivariate Temporal Isolation Forest—combined into a **Consensus (`>= 2/3`)** alerting layer with surrogate **SHAP** explainability and a real-world AWS system failure stress test.

## Dataset
- **Source**: [Numenta Anomaly Benchmark (NAB) — Kaggle](https://www.kaggle.com/datasets/boltzmannbrain/nab)
- **Primary Telemetry**: `realAWSCloudwatch/ec2_network_in_*.csv` (`4,032` rows, 5-min cadence over 14 days)
- **Outage Stress Test**: `realKnownCause/ec2_request_latency_system_failure.csv` (`3,973` rows)

## Key EDA Findings & Data Quality Insights
- **Extreme Burst Skewness**: Raw EC2 network traffic has a tight median of `234.2 KB` (`0.23 MB`) but spikes to **`245.1 MB`** (>1,000× median; **skewness `44.45`**), with `493` IQR outliers (`12.23%`) and `2` minor 10-minute gaps.
- **Strictly Causal Streaming Pipeline**: All rolling means, medians, MADs, and deltas use strictly past observations (`shift(1)`), guaranteeing zero future leakage.

## Detector Comparison & Alert-Fatigue Audit (`ec2_network_in`)

| Detector | Flagged Ticks | Alert Rate (%) | Alerts / Day | Distinct Episodes |
| :--- | :---: | :---: | :---: | :---: |
| Rolling Z-Score (`\|z\| >= 3.5`, 1h) | 53 | 1.33% | 3.83 | 50 |
| MAD Modified Z-Score (`\|mz\| >= 3.5`, 24h) | 451 | 11.31% | 32.59 | 322 |
| Temporal Isolation Forest (top 1%) | 40 | 1.00% | 2.89 | 25 |
| **Consensus (`>= 2 of 3`)** | **53** | **1.33%** | **3.83** | **41** |

- **Alert Fatigue Reduction**: Consensus voting cuts MAD alert volume by **-88.2%** (`32.59 → 3.83 alerts/day`) while cleanly capturing the `245 MB` burst on `2014-04-15`.
- **Surrogate SHAP Drivers**: Top features explaining Isolation Forest scores are `mod_zscore_mad_1d`, `diff_1`, `log_val`, `diff_3`, and `ratio_to_1d_med`.

## Known AWS Outage Stress Test (`ec2_request_latency_system_failure.csv`)
- **Low Operational Noise**: Only **1.73 consensus alerts/day** (`24` alerts across `3,973` ticks).
- **Incident Capture**: Cleanly caught the documented AWS East Coast latency failure peak (`99.25` vs. `45.02` median at `2014-03-18 22:41:00`) via escalating alerts during onset, plus the secondary collapse on `2014-03-21`. *(The earliest pre-window flag at `-45.17h` on `2014-03-17 01:31:00` was an isolated minor spike around `52`, showing why production alerting pairs consensus spikes with persistence/consecutive-tick rules.)*

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d boltzmannbrain/nab -p data\raw --unzip
jupyter notebook src\notebook.ipynb