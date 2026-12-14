# Day 32: NYC Ride-Hailing Geospatial Hotspot Discovery (Haversine DBSCAN)

## Business Problem & Objective
Ride-hailing platforms need to position drivers in high-density pickup zones before peak hours rather than relying on arbitrary administrative boundaries. Using **1M+ NYC Uber pickup records (September 2014)**, this project applies **Haversine-distance DBSCAN** to discover organic demand hotspots (Manhattan, Brooklyn, JFK, LaGuardia, Newark, Hoboken) while isolating sparse outlier pickups, and benchmarks it against **K-Means**.

## Dataset & Key EDA Findings
- **Source:** [Uber Pickups in New York City (`fivethirtyeight/uber-pickups-in-new-york-city`)](https://www.kaggle.com/datasets/fivethirtyeight/uber-pickups-in-new-york-city) (`uber-raw-data-sep14.csv`).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Audited 1M+ raw records for exact duplicate timestamp-coordinate rows and out-of-NYC GPS anomalies outside `[40.45, 41.00]` lat / `[-74.30, -73.65]` lon.
  - Mapped weekday evening commute peaks vs. late-night weekend demand prior to spatial clustering.
  - Converted coordinates to radians and used a **15-NN Haversine k-Distance Elbow Plot** to ground the `eps` radius in true kilometers.

## Clustering Benchmark (`25,000` NYC Pickups)
| Model | Clusters Found | Noise (%) | Silhouette (Non-Noise) | Davies-Bouldin |
| :--- | :---: | :---: | :---: | :---: |
| DBSCAN (`eps=0.4 km`) | 15 | 8.56% | 0.0580 | 0.4653 |
| **DBSCAN (`eps=0.6 km`)** | **11** | **4.87%** | **0.1440** | **0.5410** |
| DBSCAN (`eps=0.8 km`) | 6 | 3.83% | 0.1484 | **0.4290** |
| DBSCAN (`eps=1.0 km`) | 6 | 2.95% | 0.1500 | 0.4522 |
| K-Means (`k=8`) | 8 | 0.00% | 0.4676 | 0.6833 |

**Spatial Insight:** While K-Means scores higher on Silhouette by forcing elongated Manhattan and outer-borough rides into spherical Voronoi partitions, **Haversine DBSCAN (`eps=0.6 km`)** achieves a significantly lower **Davies-Bouldin Index (`0.5410` vs. `0.6833`)** and cleanly recovers **11 true geographic hubs**—including Manhattan (`18,628`), Brooklyn (`3,492`), JFK (`580`), LaGuardia (`526`), Newark (`195`), Hoboken (`112`, `50%` weekend share), and Yankee Stadium/Bronx (`41`, median hour `20:00`).

## Spatio-Temporal Hotspot Shift (`eps = 0.5 km`, `15,000` Samples Each)
| Time Window | Hotspots Found | Noise (%) | Largest Hotspot Share | Core Center (Lat, Lon) |
| :--- | :---: | :---: | :---: | :---: |
| Weekday Morning Rush (`07:00–09:59`) | 12 | 7.25% | 76.29% | `(40.7442, -73.9764)` |
| Fri–Sat Nightlife (`21:00–23:59`) | 13 | 6.04% | 74.10% | `(40.7360, -73.9820)` |

Weekend nightlife demand concentrates more tightly (`6.04%` noise vs. `7.25%` morning commute) and activates distinct entertainment clusters in Hoboken, Jersey City, and Astoria/Queens.

## Key Visuals
- `outputs/eda_uber_temporal_spatial.png` — Day-of-week × hour demand heatmap and raw NYC spatial density map.
- `outputs/haversine_kdist_elbow.png` — 15-NN Haversine distance elbow plot for selecting `eps` in kilometers.
- `outputs/nyc_dbscan_vs_kmeans.png` — Side-by-side comparison of K-Means spherical partitions vs. Haversine DBSCAN natural hotspots.
- `outputs/spatiotemporal_shift_dbscan.png` — Weekday morning rush vs. weekend nightlife hotspot shift.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d fivethirtyeight/uber-pickups-in-new-york-city -p data/raw --unzip
jupyter notebook src/notebook.ipynb