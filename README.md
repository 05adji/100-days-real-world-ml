# 100 Days of Real-World Machine Learning Projects (1 Day 1 Project)

Welcome to the **100 Days of Real-World Machine Learning Projects** portfolio repository! This repository documents an intensive 100-day engineering challenge—building and shipping **one end-to-end real-world Machine Learning project every single day** (November 13, 2026 – February 20, 2027), spanning business tabular modeling, recommender systems, time series forecasting, NLP, computer vision, and production MLOps.

## Program Objectives

1. **Solve Real Business Problems**: Build data-driven solutions evaluated against industry-aligned metrics (ROC-AUC, PR-AUC, RMSE, F1-Score, and expected financial impact).
2. **Master Full-Spectrum Machine Learning**: Gain hands-on depth across Supervised & Unsupervised Learning, Time Series Forecasting, Natural Language Processing (NLP), Computer Vision, and End-to-End MLOps.
3. **Production-Grade Code & Documentation**: Maintain clean, modular, reproducible code and comprehensive technical documentation for every project.

## Repository Structure

```text
100-days-real-world-ml/
├── README.md
├── .gitignore
├── requirements.txt
├── day-01-telco-customer-churn/
│   ├── README.md
│   ├── notebook.ipynb
│   ├── src/
│   │   └── train.py
│   └── requirements.txt
├── day-02-credit-risk-scoring/
│   └── ...
└── ...
```

## 100-Day Curriculum Roadmap

| Phase | Days | Core Domain | Key Real-World Applications |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Days 1–20 | Supervised Learning & Business Tabular Data | Customer Churn Prediction, Credit Risk Scoring, Fraud Detection, Dynamic Pricing, Lead Conversion, Insurance Claim Prediction |
| **Phase 2** | Days 21–40 | Unsupervised Learning & Recommender Systems | RFM Customer Segmentation, Predictive Maintenance Anomaly Detection, Market Basket Analysis, Collaborative & Content-Based Filtering |
| **Phase 3** | Days 41–60 | Time Series Forecasting & Sequential Data | Multi-Store Demand Forecasting, Power Grid Load Prediction, Server Traffic Anomaly Detection, Supply Chain Inventory Optimization |
| **Phase 4** | Days 61–75 | Natural Language Processing (NLP) | E-Commerce Sentiment Analysis, Automated Support Ticket Triage, Financial Contract NER, Document Summarization, Semantic Search & RAG |
| **Phase 5** | Days 76–90 | Computer Vision | Manufacturing Surface Defect Detection, Plant Disease Classification, Automated Receipt OCR, Vehicle Counting, Construction PPE Safety Detection |
| **Phase 6** | Days 91–100 | End-to-End MLOps & Capstone Deployment | FastAPI Model Serving, Docker Containerization, Interactive Streamlit/Gradio Dashboards, Data Drift Monitoring, Automated Retraining Pipelines |

## Daily Project Log (Progress Tracker)

### Phase 1: Supervised Learning & Business Tabular Data (Days 1–20)

| Day | Date | Project Title | Business Use Case & Domain | Core Algorithms / Models | Key Metrics | Project Directory | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | Nov 13, 2026 | Telco Customer Churn Prediction | Telecom Customer Retention | Logistic Regression, XGBoost, SHAP | ROC-AUC: 0.8419, PR-AUC: 0.6615 | [`./day-01-telco-customer-churn`](./day-01-telco-customer-churn) | ✅ Completed |
| 02 | Nov 14, 2026 | Credit Risk & Loan Default Scoring | Consumer Lending & Banking Risk | Logistic Regression, LightGBM, SHAP | ROC-AUC: 0.9533, PR-AUC: 0.9131, KS: 0.7747 | [`./day-02-credit-risk-scoring`](./day-02-credit-risk-scoring) | ✅ Completed |
| 03 | Nov 15, 2026 | Credit Card Fraud Detection | Financial Transaction Security | Logistic Regression, XGBoost, SHAP | PR-AUC: 0.8175, ROC-AUC: 0.9750, F1: 0.85 | [`./day-03-fraud-detection`](./day-03-fraud-detection) | ✅ Completed |
| 04 | Nov 16, 2026 | Real Estate Valuation Engine | Residential Property Appraisal | Log-Target Ridge, XGBoost, SHAP | RMSE: $122.8k, MAE: $60.0k, MAPE: 11.26%, R²: 0.8841 | [`./day-04-house-price-valuation`](./day-04-house-price-valuation) | ✅ Completed |
| 05 | Nov 17, 2026 | E-Commerce Delivery Time Estimation | Logistics & Last-Mile Optimization | Ridge, LightGBM, SHAP | MAE: 3.21m, RMSE: 4.03m, R²: 0.8145, SLA: 80.0% | [`./day-05-delivery-time-estimation`](./day-05-delivery-time-estimation) | ✅ Completed |
| 06 | Nov 18, 2026 | Hotel Booking Cancellation Prediction | Hospitality Revenue & Overbooking Management | Logistic Regression, LightGBM, SHAP | ROC-AUC: 0.8994, PR-AUC: 0.7777, F1: 0.71 | [`./day-06-hotel-cancellation-prediction`](./day-06-hotel-cancellation-prediction) | ✅ Completed |
| 07 | Nov 19, 2026 | Clinical Diabetes Risk Screening | Healthcare & Preventive Diagnostics | Logistic Regression, XGBoost, SHAP | PR-AUC: 0.8839, ROC-AUC: 0.9777, Recall: 0.86, Brier: 0.031 | [`./day-07-clinical-diabetes-risk`](./day-07-clinical-diabetes-risk) | ✅ Completed |
| 08 | Nov 20, 2026 | Dynamic Flight Ticket Pricing Engine | Airline Yield Management & TravelTech | Log-Target Ridge, LightGBM, SHAP | MAE: ₹1,632, MAPE: 12.52%, R²: 0.9831 | [`./day-08-dynamic-flight-pricing`](./day-08-dynamic-flight-pricing) | ✅ Completed |
| 09 | Nov 21, 2026 | Health Insurance Cross-Sell Propensity | InsurTech & Telemarketing ROI | Logistic Regression, LightGBM, SHAP | ROC-AUC: 0.8582, PR-AUC: 0.3704, Top-20% Capture: 58.02% | [`./day-09-insurance-cross-sell`](./day-09-insurance-cross-sell) | ✅ Completed |
| 10 | Nov 22, 2026 | Multi-Store Retail Demand Prediction | Retail Supply Chain & Inventory | Ridge, LightGBM, Lag Features, SHAP | WAPE: 3.91%, MAE: $40.6k, R²: 0.9881 | [`./day-10-retail-demand-prediction`](./day-10-retail-demand-prediction) | ✅ Completed |
| 11 | Nov 23, 2026 | Bank Term Deposit Marketing Propensity | Banking Telemarketing & Leakage Prevention | Logistic Regression, LightGBM, SHAP | PR-AUC: 0.4768, ROC-AUC: 0.8092, Top-20% Capture: 66.70% | [`./day-11-bank-marketing-propensity`](./day-11-bank-marketing-propensity) | ✅ Completed |
| 12 | Nov 24, 2026 | Medical Insurance Cost Prediction | InsurTech & Actuarial Pricing | Ridge + Interactions, XGBoost, SHAP | CV RMSE: $4,636, Test RMSE: $3,347, R²: 0.9223 | [`./day-12-medical-insurance-cost`](./day-12-medical-insurance-cost) | ✅ Completed |
| 13 | Nov 25, 2026 | Employee Attrition & Talent Retention | People Analytics & HR Tech | L2 Logistic Regression, XGBoost, SHAP | CV ROC-AUC, PR-AUC, F1-Score | [`./day-13-employee-attrition`](./day-13-employee-attrition) | ✅ Completed |
| 14 | Nov 26, 2026 | Online Shopper Purchase Intention | E-Commerce Clickstream Conversion | Logistic Regression, LightGBM, SHAP | PR-AUC: 0.7407, ROC-AUC: 0.9308, F1: 0.70 | [`./day-14-online-shopper-intention`](./day-14-online-shopper-intention) | ✅ Completed |
| 15 | Nov 27, 2026 | CRM Inbound Lead Scoring Engine | EdTech & Sales Funnel Prioritization | Logistic Regression, LightGBM, SHAP | ROC-AUC: 0.8997, PR-AUC: 0.8550, Top-30% Conv: 83.21% | [`./day-15-lead-scoring`](./day-15-lead-scoring) | ✅ Completed |
| 16 | Nov 28, 2026 | Used Car Dynamic Valuation Engine | Automotive ReCommerce & Pricing | Log-Target Ridge, LightGBM, SHAP | MAE: ₹75.4k, MAPE: 16.70%, R²: 0.9257 | [`./day-16-used-car-valuation`](./day-16-used-car-valuation) | ✅ Completed |
| 17 | Nov 29, 2026 | Urban Bike-Sharing Hourly Demand | Smart City Mobility & Rebalancing | Log-Target Ridge, LightGBM (Segmented), SHAP | RMSLE: 0.3980, MAE: 54.62/hr, R²: 0.8597 | [`./day-17-bike-sharing-demand`](./day-17-bike-sharing-demand) | ✅ Completed |
| 18 | Nov 30, 2026 | Industrial Predictive Maintenance | Smart Manufacturing & IoT Sensors | Logistic Regression, LightGBM (Physics-Informed), SHAP | PR-AUC: 0.8993, F1: 0.90, FP: 0 | [`./day-18-predictive-maintenance`](./day-18-predictive-maintenance) | ✅ Completed |
| 19 | Dec 01, 2026 | E-Commerce Shipping SLA Risk | Supply Chain & Fulfillment SLA | Logistic Regression, LightGBM, SHAP | ROC-AUC: 0.7470, PR-AUC: 0.8551, Reg-Order Audit | [`./day-19-ecommerce-shipping-sla`](./day-19-ecommerce-shipping-sla) | ✅ Completed |
| 20 | Dec 02, 2026 | Multi-Class Credit Score Classification | FinTech Bureau & Tier Underwriting | Multinomial LR, LightGBM, SHAP | Macro F1: 0.6695, LogLoss: 0.6781 (Zero-Leakage GroupSplit) | [`./day-20-multiclass-credit-scoring`](./day-20-multiclass-credit-scoring) | ✅ Completed |

### Phase 2: Unsupervised Learning & Recommender Systems (Days 21–40)

| Day | Date | Project Title | Business Use Case & Domain | Core Algorithms / Models | Key Metrics | Project Directory | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 21 | Dec 03, 2026 | E-Commerce Customer Segmentation | Personalized Lifecycle Marketing (RFM) | K-Means, Agglomerative, DBSCAN, PCA | Silhouette: 0.3367, Top 2.47% Whales = 35.2% Rev | [`./day-21-customer-segmentation`](./day-21-customer-segmentation) | ✅ Completed |
| 22 | Dec 04, 2026 | Industrial Sensor Anomaly Detection | Manufacturing Predictive Maintenance | Isolation Forest, PCA Reconstruction | PR-AUC: 0.9085, ROC-AUC: 0.9947, 3/3 BROKEN Caught | [`./day-22-sensor-anomaly-detection`](./day-22-sensor-anomaly-detection) | ✅ Completed |
| 23 | Dec 05, 2026 | Retail Market Basket Analysis | Cross-Selling & Product Bundling | Apriori, FP-Growth, Association Rules | Max Lift: 2.18, 2.97x FP-Growth Speedup | [`./day-23-market-basket-analysis`](./day-23-market-basket-analysis) | ✅ Completed |
| 24 | Dec 06, 2026 | Collaborative Filtering Movie Recommender | Streaming Personalization & Ranking | TruncatedSVD ($k=25$), Item-Based Cosine CF | NDCG@10: 0.0956 (+21.9% vs Pop), RMSE: 0.8947 | [`./day-24-movie-recommender-cf`](./day-24-movie-recommender-cf) | ✅ Completed |
| 25 | Dec 07, 2026 | Content-Based Movie Recommender | Cold-Start Catalog Personalization | TF-IDF, Cosine Similarity, IMDB WR | Genre Jaccard@10: 0.6209 (+2.4x), Coverage: 40.7% | [`./day-25-content-based-recommender`](./day-25-content-based-recommender) | ✅ Completed |
| 26 | Dec 08, 2026 | High-Dim Sensor Manifold Learning | Wearable Telemetry Compression (561D) | PCA (65 PCs), t-SNE, UMAP, K-Means | UMAP Sil: 0.4985, NMI: 0.6475, t-SNE ARI: 0.5532 | [`./day-26-dimensionality-reduction-har`](./day-26-dimensionality-reduction-har) | ✅ Completed |
| 27 | Dec 09, 2026 | Unsupervised Network Intrusion & Bot Detection | Cybersecurity & Zero-Day SOC Monitoring | Isolation Forest, PCA Reconstruction, LOF | PR-AUC: 0.9923, ROC-AUC: 0.9828, F1: 0.9349, TCP Recall: 95.8% | [`./day-27-network-intrusion-detection`](./day-27-network-intrusion-detection) | ✅ Completed |
| 28 | Dec 10, 2026 | Music Audio Clustering & Mood Recommender | Streaming Personalization & Playlist Curation | K-Means ($k=7$), GMM, Audio Cosine Hybrid | Sil: 0.1730, Hybrid Pop@5: 68.6 (+125%), Sim@5: 0.9333 | [`./day-28-spotify-audio-clustering`](./day-28-spotify-audio-clustering) | ✅ Completed |
| 29 | Dec 11, 2026 | S&P 500 Stock Co-Movement Clustering | Quantitative Finance & Portfolio Diversification | PCA (80% Var), K-Means ($k=6$), Ward Dendrogram | Sil: 0.0694, 477 Stocks, Div Sharpe: 1.55 vs Naive: 2.50 | [`./day-29-sp500-stock-clustering`](./day-29-sp500-stock-clustering) | ✅ Completed |
| 30 | Dec 12, 2026 | Credit Card Holder Behavioral Segmentation | FinTech & Banking CRM | PCA (85% Var), K-Means ($k=3$), GMM, LightGBM+SHAP | Sil: 0.2575, Surrogate F1: 0.9715, Top Driver: CashAdv Share | [`./day-30-credit-card-segmentation`](./day-30-credit-card-segmentation) | ✅ Completed |
| 31 | Dec 13, 2026 | Genomic Dimensionality Reduction & Cancer Subtypes | Bioinformatics & Precision Oncology | Variance Filter, PCA, t-SNE, Ward, LogReg | 20-PC ROC-AUC: 1.0000, Acc: 97.1% (98% Dim Red) | [`./day-31-genomic-leukemia-clustering`](./day-31-genomic-leukemia-clustering) | ✅ Completed |
| 32 | Dec 14, 2026 | NYC Ride-Hailing Geospatial Hotspot Discovery | Mobility & Dispatch Optimization | Haversine DBSCAN, k-Dist Elbow, K-Means | 11 Hubs (JFK/LGA/EWR/Manhattan), DBI: 0.5410, 4.87% Noise | [`./day-32-nyc-uber-hotspot-clustering`](./day-32-nyc-uber-hotspot-clustering) | ✅ Completed |
| 33 | Dec 15, 2026 | Hybrid Book Recommendation System | E-Commerce & Digital Publishing | Sparse Item-CF, TF-IDF Content, Hybrid Blend ($\alpha=0.5$) | NDCG@10: 0.0656 (4.82x vs Pop), HitRate@10: 11.40% | [`./day-33-book-recommender-hybrid`](./day-33-book-recommender-hybrid) | ✅ Completed |
| 34 | Dec 16, 2026 | Unsupervised Social Bot & Spammer Detection | Trust & Safety / Social Media | PCA Recon, Isolation Forest, One-Class SVM | PR-AUC: 0.9232, Iso F1: 0.8376 (0% Bot Labels vs RF 0.9355) | [`./day-34-social-bot-anomaly-detection`](./day-34-social-bot-anomaly-detection) | ✅ Completed |
| 35 | Dec 17, 2026 | Global Socio-Economic Country Clustering | Humanitarian Aid & Public Policy | PCA (88.1% Var), K-Means ($k=3$), Ward, GMM | Sil: 0.3991 (+40.9% vs Raw), DBI: 0.8660, 49 High-Need | [`./day-35-country-aid-clustering`](./day-35-country-aid-clustering) | ✅ Completed |
| 36 | Dec 18, 2026 | Retail Market Basket Analysis | Retail & Merchandising | FP-Growth, Apriori, Association Rules | Max Lift: 2.1829, FP-Growth 3.52x Faster, 142 Rules | [`./day-36-grocery-market-basket`](./day-36-grocery-market-basket) | ✅ Completed |
| 37 | Dec 19, 2026 | Movie Recommender System (Collaborative Filtering) | Media & Streaming | Bias Model, Item-kNN, TruncatedSVD ($k=20$) | kNN RMSE: 0.9031, SVD: 0.9064 (-15.5% vs Mean) | [`./day-37-movie-collaborative-filtering`](./day-37-movie-collaborative-filtering) | ✅ Completed |
| 38 | Dec 20, 2026 | Industrial Sensor Anomaly Detection | Manufacturing & PdM | Isolation Forest, One-Class SVM, PCA-AE, LOF | PR-AUC: 0.3192 (+118% Physics), ROC: 0.8859, PWF Rec: 84.2% | [`./day-38-industrial-sensor-anomaly`](./day-38-industrial-sensor-anomaly) | ✅ Completed |
| 39 | 2026-12-21 | Customer Personality Segmentation & Campaign ROI Simulation | Retail Marketing / Unsupervised Persona Profiling & ROI Analysis | K-Means (k=3), Ward, GMM, PCA, Surrogate RF + SHAP | Sil: 0.2036, DBI: 1.6460, Surrogate Acc: 95.52%, Top Seg Resp: 25.56% (54.5% Rev), Blast Loss: -$2,719 | [`./day-39-customer-personality-clustering`](./day-39-customer-personality-clustering) | ✅ Completed |
| 40 | 2026-12-22 | Anime Hybrid Recommender System (Phase 2 Capstone) | Entertainment / Streaming Personalization & Diversity Re-Ranking | TruncatedSVD CF, TF-IDF Content-Based, Hybrid (`α=0.85`), Pop Re-Ranking | HitRate@10: 41.6%, NDCG@10: 0.1449 (+99.3% vs Pop), Cov: 14.81% (18.99% at λ=0.05) | [`./day-40-anime-hybrid-recommender`](./day-40-anime-hybrid-recommender) | ✅ Completed |

| Day | Date | Project Title | Business Use Case & Domain | Core Algorithms / Models | Key Metrics | Project Directory | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 41 | 2026-12-23 | Daily Electricity Load Forecasting (PJM East) | Energy / Grid Load Forecasting & Peak-Load Residual Audit | Seasonal Naive, Persistence, Holt-Winters, LightGBM + SHAP | MAE: 1,518.5 MW, RMSE: 1,977.8 MW (-54.4% vs Naive), MAPE: 4.82%, Bias: -7.9 MW | [`./day-41-daily-electricity-load-forecasting`](./day-41-daily-electricity-load-forecasting) | ✅ Completed ||
| 42 | 2026-12-24 | Rossmann Multi-Store Sales Forecasting (1,115 Stores) | Retail / Multi-Store 6-Week Demand Forecasting & Promo Lift | Global LightGBM (`log1p`), Store Median Baseline, SHAP | RMSPE: 12.26% (Median Store: 10.48%), MAE: €591.5 (-22.2%), RMSE: €867.3 (-24.0%) | [`./day-42-rossmann-multi-store-sales-forecasting`](./day-42-rossmann-multi-store-sales-forecasting) | ✅ Completed |
| 43 | 2026-12-25 | Multivariate Air Quality (PM2.5) Forecasting & Smog Early Warning | Environmental / 6h-Ahead Multivariate Time Series & Alerting | Persistence, Univariate vs. Multivariate LightGBM, SHAP | 6h RMSE: 54.16 (-11.4% vs Pers), MAE: 34.06, Alert F1: 67.9% (Prec 82.8%) | [`./day-43-beijing-air-quality-forecasting`](./day-43-beijing-air-quality-forecasting) | ✅ Completed |
| 44 | 2026-12-26 | Server Network Traffic & Outage Anomaly Detection (AWS CloudWatch / NAB) | SRE / AIOps Causal Time Series Anomaly Detection | Rolling Z-Score, MAD Z-Score, Temporal Isolation Forest, SHAP | Consensus: 3.83 alerts/day (-88.2% vs MAD), Outage Stress: 1.73/day (Caught 99.25 Peak) | [`./day-44-server-network-anomaly-detection`](./day-44-server-network-anomaly-detection) | ✅ Completed |
| 45 | 2026-12-27 | Gold Commodity Return Forecasting & Transaction-Cost Backtest | Quantitative Finance / Stationary Return Forecasting & Friction Audit | Random Walk, Ridge (`α=500`), Shallow LightGBM, SHAP | RW RMSE: 61.37 bps (Beats ML — EMH), Ridge 10bps Drag: -10.40% (110 Trades) | [`./day-45-gold-commodity-return-forecasting`](./day-45-gold-commodity-return-forecasting) | ✅ Completed |
| 46 | 2026-12-28 | Supply Chain Inventory, Demand Forecasting & Newsvendor Audit | Supply Chain / Multi-SKU Demand & P90 Safety Stock Optimization | Seasonal Naive, LightGBM (L2 + Quantile P90), SHAP | L2 RMSE: 87.78 (-42.4% vs Naive), P90 Service: 89.41% (Fill 98.77%), Cost Savings: +$293.8K (+14.7%) | [`./day-46-supply-chain-inventory-forecasting`](./day-46-supply-chain-inventory-forecasting) | ✅ Completed |
| 47 | 2026-12-29 | Urban Highway Traffic Forecasting & Rush-Hour Alert (I-94) | Intelligent Transport / Causal Multi-Horizon Traffic Forecasting | Seasonal Naive (`lag_168h`), Direct LightGBM, SHAP | 1h WMAPE: 4.40% (-77.4% RMSE), Cong F1: 0.921 (6h: 0.865, 24h: 0.789) | [`./day-47-highway-traffic-forecasting`](./day-47-highway-traffic-forecasting) | ✅ Completed |
| 48 | 2026-12-30 | Solar Power Generation Forecasting & Inverter Maintenance Audit | Renewable Energy / 15-min Telemetry Forecasting & Fault Diagnostics | Persistence (`lag_15m`), LightGBM, SHAP | RMSE: 102.80 kW (-41.3% vs lag_96), Top 2 Faulty Inverters: 92.3% of Outages (10.9 MWh Lost) | [`./day-48-solar-power-forecasting`](./day-48-solar-power-forecasting) | ✅ Completed |
| 49 | 2026-12-31 | Daily Climate & Next-Day Temperature Forecasting | Meteorology & Urban Energy Demand | Residual Ridge (ΔT), LightGBM, Persistence Baseline, SHAP | Residual Ridge RMSE 1.578°C (+6.29% vs. Pers 1.684°C), MAE 1.244°C, MAPE 6.25%; 10 Barometric Glitches & 1 Overlap Fixed | [`./day-49-delhi-climate-forecasting`](./day-49-delhi-climate-forecasting) | ✅ Completed |
| 50 | 2027-01-01 | Hourly Air Quality (PM2.5) Forecasting & Smog Alert System | Environmental Monitoring & Public Health | LightGBM (Raw, Log1p, Residual Δ), Residual Ridge, SHAP | t+1h Log1p RMSE 20.38 (+7.95% vs. Pers 22.14, F1 0.907); t+6h Direct RMSE 54.10 (+12.29%, Alert F1 0.729 vs. Log1p 0.621) | [`./day-50-beijing-pm25-forecasting`](./day-50-beijing-pm25-forecasting) | ✅ Completed |
| 51–60 | Dec 25, 2026 – Jan 11, 2027 | *Upcoming — 1 new real-world project added daily* | Sequential Modeling & Forecasting | Prophet, N-BEATS, Temporal Fusion | MASE, sMAPE | - | ⏳ Planned |

### Phase 4: Natural Language Processing (NLP) (Days 61–75)

| Day | Date | Project Title | Business Use Case & Domain | Core Algorithms / Models | Key Metrics | Project Directory | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 61 | Jan 12, 2027 | Marketplace Product Review Sentiment | Voice-of-Customer Analytics | TF-IDF, Fine-tuned RoBERTa/IndoBERT | Macro F1-Score | `./day-61-review-sentiment-analysis` | ⏳ Planned |
| 62 | Jan 13, 2027 | Automated Customer Ticket Triage | Customer Support Routing Automation | Transformer Text Classification | Accuracy, F1 | `./day-62-support-ticket-triage` | ⏳ Planned |
| 63–75 | Jan 14–26, 2027 | *Upcoming — 1 new real-world project added daily* | Information Extraction & RAG Systems | BERT NER, Dense Embeddings, Vector DB | Recall@K, ROUGE | - | ⏳ Planned |

### Phase 5: Computer Vision (Days 76–90)

| Day | Date | Project Title | Business Use Case & Domain | Core Algorithms / Models | Key Metrics | Project Directory | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 76 | Jan 27, 2027 | Manufacturing Surface Defect Detection | Automated Visual Quality Control | ResNet50, EfficientNet Transfer Learning | mAP, F1-Score | `./day-76-surface-defect-detection` | ⏳ Planned |
| 77 | Jan 28, 2027 | Construction Site PPE Safety Detection | Workplace Safety Compliance | YOLOv8 Object Detection | mAP@0.5 | `./day-77-ppe-safety-detection` | ⏳ Planned |
| 78–90 | Jan 29 – Feb 10, 2027 | *Upcoming — 1 new real-world project added daily* | Classification, Object Detection & OCR | CNN, Vision Transformer, PaddleOCR | IoU, CER/WER | - | ⏳ Planned |

### Phase 6: End-to-End MLOps & Capstone Deployment (Days 91–100)

| Day | Date | Project Title | Business Use Case & Domain | Core Algorithms / Models | Key Metrics | Project Directory | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 91 | Feb 11, 2027 | Production Model Serving API | Real-Time Inference Microservice | FastAPI, Pydantic, Uvicorn | Latency (ms), RPS | `./day-91-fastapi-model-serving` | ⏳ Planned |
| 92–100 | Feb 12–20, 2027 | *Upcoming — 1 new real-world project added daily* | Docker, CI/CD, Drift Monitoring & Capstone | Docker, EvidentlyAI, MLflow, Streamlit | End-to-End SLA | - | ⏳ Planned |

## Getting Started Locally

1. **Clone this repository**:
   ```bash
   git clone https://github.com/05adji/100-days-real-world-ml.git
   cd 100-days-real-world-ml
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Linux/macOS
   # or: venv\Scripts\activate  # On Windows
   ```

3. **Install core dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Navigate to any daily project directory**:
   ```bash
   cd day-01-telco-customer-churn
   jupyter notebook
   ```

## Recommended `.gitignore` Configuration

Save the following rules into a `.gitignore` file in your repository root to prevent large raw datasets, virtual environments, and model binaries from bloating your Git history:

```gitignore
# Virtual Environment & Python Cache
venv/
.venv/
__pycache__/
*.py[cod]
.ipynb_checkpoints/

# Large Datasets & Model Artifacts
*.csv
*.parquet
*.zip
*.pkl
*.joblib
*.h5
*.pt
*.onnx
data/raw/
data/processed/

# Environment Variables & OS Files
.env
.DS_Store
Thumbs.db
```

## Author & Contact

* **Name**: `Putra Adji Syachguna`
* **LinkedIn**: `www.linkedin.com/in/putra-adji-syachguna`
* **GitHub**: `https://github.com/05adji`
