# Day 28: Music Audio Clustering & Mood-Based Recommender

## Business Problem & Objective
Music streaming platforms curate thousands of mood-based playlists without relying solely on manual tagging or historical user-click matrices (cold-start items). This project segments a large catalog of Spotify tracks into distinct acoustic moods using **K-Means** and **Gaussian Mixture Models (GMM)**, and benchmarks a **Pure Audio Cosine Recommender** against a **GMM-Cluster Popularity Hybrid**.

## Dataset & Key EDA Findings
- **Source:** [Spotify Tracks Dataset (`maharshipandya/-spotify-tracks-dataset`)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (`dataset.csv`, 114,000 rows × 21 columns).
- **Data Quality Insights (Pre-Cleaning EDA):**
  - Removed the `Unnamed: 0` index artifact and rows with missing metadata or invalid zero-tempo / `<10s` non-musical entries.
  - Deduplicated repeated `track_id` entries appearing across multiple `track_genre` labels (retaining the highest-popularity version) so the recommender never returns duplicate tracks, yielding **89,583 unique tracks**.
  - Standardized 10 continuous audio features (`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `log_duration_ms`) to prevent decibel/BPM scales from dominating `[0, 1]` signals.

## Clustering Benchmark Results (`k = 4–8`)
| Model | Best `k` | Silhouette Score | Davies-Bouldin Index | Lowest BIC |
| :--- | :---: | :---: | :---: | :---: |
| **K-Means** | **7** | **0.1730** | **1.5185** | N/A |
| Gaussian Mixture Model (Full) | 4 *(Sil)* / 8 *(BIC)* | 0.0421 *(k=4)* | 2.7354 *(k=4)* | 1,175,131.0 *(k=8)* |

### Discovered Acoustic Mood Segments (K-Means, `k = 7`)
- **Cluster 0 (27,401 tracks):** *Upbeat Dance & Party* — high danceability (`0.705`), high valence (`0.702`); top genres: `salsa, kids, dancehall`.
- **Cluster 1 (6,236 tracks):** *Live Concerts & Crowd* — peak liveness (`0.743`, Z `+2.71`); top genres: `pagode, sertanejo, samba`.
- **Cluster 2 (20,496 tracks):** *High-Octane Metal & Workout* — highest energy (`0.812`), loudest (`-5.41 dB`), fastest tempo (`139.3 BPM`); top genres: `heavy-metal, metalcore, hardstyle`.
- **Cluster 3 (6,529 tracks):** *Ambient, Sleep & Classical* — lowest energy (`0.172`), highest acousticness (`0.867`), high instrumentalness (`0.785`); top genres: `new-age, sleep, ambient`.
- **Cluster 4 (9,851 tracks):** *Instrumental Techno & House* — high instrumentalness (`0.788`), high energy (`0.748`); top genres: `detroit-techno, minimal-techno, chicago-house`.
- **Cluster 5 (18,019 tracks):** *Mellow Acoustic Vocals* — high acousticness (`0.691`), low energy (`0.374`); top genres: `tango, honky-tonk, romance`.
- **Cluster 6 (1,051 tracks):** *Spoken Word & Stand-Up Comedy* — extreme speechiness (`0.843`, Z `+6.66`); top genres: `comedy, show-tunes, funk`.

## Recommender Ablation: Pure Audio vs. Popularity Hybrid (`Top-5`)
| Strategy | Mean Audio Similarity@5 | Genre Match Rate@5 | Mean Track Popularity@5 |
| :--- | :---: | :---: | :---: |
| Pure Audio Cosine (Global) | **0.9697** | **28.0%** | 30.44 |
| **GMM-Cluster + Popularity Hybrid (80/20)** | 0.9333 | 24.0% | **68.60** |

Adding a 20% popularity weight inside the same GMM cluster increases mean recommended track popularity by **+125%** (`30.44` → `68.60`) while sacrificing only `-0.0364` in acoustic cosine similarity.

## Key Visuals
- `outputs/eda_spotify_audio.png` & `outputs/eda_audio_correlation.png` — Pre-cleaning acoustic distributions and correlation heatmap.
- `outputs/spotify_clusters_audit.png` — 2D PCA cluster projection and standardized Z-score centroid heatmap.
- `outputs/hybrid_recommender_comparison.png` — Acoustic fidelity vs. mainstream popularity trade-off.

## How to Run
```bash
pip install -r requirements.txt
kaggle datasets download -d maharshipandya/-spotify-tracks-dataset -p data/raw --unzip
jupyter notebook src/notebook.ipynb