# Day 48 — Solar Power Generation Forecasting & Inverter Maintenance Audit

## Business Problem & Objective
Solar grid operators need accurate 15-minute generation forecasts for grid balancing and automated fault diagnostics to prioritize field maintenance across inverter fleets. This project builds a **strictly causal per-inverter LightGBM forecaster (`t+15m`)** on Plant 1 telemetry (`22` inverters, `34` days), resolves real-world telemetry quirks during EDA, benchmarks against **Persistence (`lag_15m`)** and **Same-Time Yesterday (`lag_96`)**, and ranks inverters by daytime shortfall (`Est. Lost kWh`) and outage frequency.

## Dataset
- **Source**: [Solar Power Generation Data — Kaggle](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
- **Files**: `Plant_1_Generation_Data.csv` (`68,778` rows, `22` inverters) & `Plant_1_Weather_Sensor_Data.csv` (`3,182` rows, `3,157` overlapping timestamps, `2020-05-15` to `2020-06-17`, `0` nulls, `0` duplicates)

## Key EDA Findings & Telemetry Hygiene
- **Cross-Table Timestamp Mismatch**: Generation data used `DD-MM-YYYY HH:MM` while Weather Sensor data used ISO `YYYY-MM-DD HH:MM:SS`; standardized prior to merging.
- **10× DC Power Logging Quirk**: Median raw `AC_POWER / DC_POWER` was **`0.0978`** (`DC_POWER` max `14,471.1` vs. `AC_POWER` max `1,411.0`), revealing a 10× DC unit scaling quirk (true conversion efficiency `~97.8%`).
- **Thermal Heating Effect**: Module temperature rises up to `65.5°C` vs. ambient max `35.3°C`, motivating `temp_delta_lag_1` as a causal feature.

## Out-of-Sample Next-15-Min Benchmark (Last 20% Timestamps)

| Model | MAE (kW) | RMSE (kW) | WMAPE (%) |
| :--- | :---: | :---: | :---: |
| Same-Time Yesterday (`lag_96`) | 88.84 | 175.15 | 32.39% |
| Persistence (`lag_15m`) | **53.74** | 104.10 | **19.59%** |
| **LightGBM Forecaster (`t+15m`)** | 58.44 | **102.80** | 21.31% |

- **RMSE vs. Nighttime MAE Insight**: LightGBM beats Persistence on **RMSE (`102.80` vs. `104.10 kW`)** and cuts RMSE by **-41.3%** vs. `lag_96`, while trailing slightly on MAE due to a small non-zero L2 prediction floor during nighttime (`00:00–06:00`)—easily eliminated in production via a solar-elevation / nighttime zero-mask.
- **Top SHAP Drivers**: `irr_lag_1` (dominant), `ac_lag_1`, `tod_cos`, `tod_sin`, `ac_roll_mean_4`, and `temp_delta_lag_1`.

## Inverter Maintenance Priority Audit (Daytime `irr_lag_1 > 0.2`)
Across all `22` inverters (`26` total daytime outages; `79,369.2 kWh` total estimated shortfall), **just 2 faulty inverters caused `92.3%` (`24/26`) of all daytime outages**:

| Priority | Inverter (`SOURCE_KEY`) | Mean Actual (kW) | Mean Pred (kW) | Mean Residual (kW) | Outages (Rate) | Est. Lost Energy (kWh) | Likely Action |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `bvBOhCH3iADSZry` | 607.71 | 665.39 | **-57.68** | **12 (5.45%)** | **5,493.55** | Urgent electrical/trip inspection |
| **2** | `1BY6WEcLGh8j5v7` | 614.69 | 668.08 | **-53.39** | **12 (5.45%)** | **5,454.51** | Urgent electrical/trip inspection |
| **3** | `zBIq5rxdHJRwDNY` | 707.04 | 718.59 | -11.55 | 2 (0.91%) | 3,754.94 | Minor trip check & cleaning |
| **4** | `ih0vzX44oOqAx2f` | 698.54 | 713.24 | -14.71 | 0 (0.00%) | 3,704.24 | Panel cleaning (chronic soiling) |
| **5** | `WRmjgnKYAwPKWDb` | 709.93 | 716.59 | -6.66 | 0 (0.00%) | 3,627.34 | Routine monitoring |

## How to Reproduce
```bat
pip install -r requirements.txt
kaggle datasets download -d anikannal/solar-power-generation-data -p data\raw --unzip
jupyter notebook src\notebook.ipynb