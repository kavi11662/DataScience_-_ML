# Predictive Maintenance & RUL Forecasting Platform

> **LogicVeda Capstone · lv2-2026-03-01**  
> Real-Time Industrial Anomaly Detection, Failure Prediction & Cost-Optimised Maintenance Scheduling

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-orange)](https://pytorch.org)
[![MLflow](https://img.shields.io/badge/MLflow-2.11-blue)](https://mlflow.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Business Impact

| Metric | Target |
|---|---|
| Unplanned downtime reduction | **25–45%** |
| Maintenance cost savings | **15–35%** |
| MTBF improvement | **20–40%** |
| Critical failure prediction precision | **>90%** |

---

## Architecture Overview

```
Sensors → Kafka → Airflow (ETL) → TimescaleDB
                                       │
                          ┌────────────┼────────────┐
                          ▼            ▼             ▼
                   Anomaly Det.   RUL Forecast   Scheduler
                (LSTM Autoenc.)  (LSTM+Prophet)   (PuLP)
                          │            │             │
                          └────────────┼────────────┘
                                       ▼
                               Streamlit Dashboard
                                       │
                          Prometheus + Grafana + Evidently
```

---

## Project Structure

```
predictive_maintenance/
├── notebooks/
│   ├── 01_eda_cmapss.ipynb           ← Day 1: EDA
│   ├── 02_feature_engineering.ipynb  ← Day 4: 120+ features
│   ├── 03_anomaly_detection.ipynb    ← Day 5–6: Isolation Forest + LSTM AE
│   ├── 04_rul_forecasting.ipynb      ← Day 8–10: LSTM + Prophet
│   └── 05_maintenance_scheduler.ipynb← Day 11–12: PuLP optimiser
├── src/
│   ├── ingestion/                    ← Kafka producer, data download
│   ├── features/                     ← Feature engineering pipeline
│   ├── models/                       ← Anomaly + RUL models
│   ├── scheduler/                    ← Maintenance optimiser
│   └── monitoring/                   ← Drift detection, retraining
├── dashboard/                        ← Streamlit app
├── dags/                             ← Airflow DAGs
├── config/                           ← YAML configs
├── tests/                            ← pytest unit + integration tests
├── docker/                           ← Dockerfiles
├── k8s/                              ← Kubernetes manifests
└── .github/workflows/                ← CI/CD
```

---

## Quickstart

### 1. Clone & install
```bash
git clone https://github.com/<your-username>/predictive-maintenance
cd predictive_maintenance
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download dataset
```bash
# Set Kaggle credentials first (see https://kaggle.com/docs/api)
python src/ingestion/download_cmapss.py
```

### 3. Run EDA notebook
```bash
jupyter lab notebooks/01_eda_cmapss.ipynb
```

### 4. Docker Compose (full stack)
```bash
docker compose up -d
# Dashboard → http://localhost:8501
# MLflow UI → http://localhost:5000
# Airflow   → http://localhost:8080
```

---

## Model Performance (FD001)

| Model | MAPE | MAE | R² |
|---|---|---|---|
| LSTM (baseline) | — | — | — |
| LSTM + Attention | — | — | — |
| LSTM + Prophet ensemble | — | — | — |

*Results populated after training — see `notebooks/04_rul_forecasting.ipynb`*

---

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation**  
- Source: [Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) / [NASA PCoe](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#turbofan)  
- 4 sub-datasets (FD001–FD004), 26 features, ~20k–100k engine cycles  
- License: Public domain (NASA open data)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Streaming | Apache Kafka + Kafka Connect |
| Orchestration | Apache Airflow 2.9 |
| Modelling | PyTorch Lightning + Prophet |
| MLOps | MLflow 2.11 + KServe |
| Dashboard | Streamlit + Plotly |
| Database | TimescaleDB (PostgreSQL 16) |
| Monitoring | Evidently AI + Prometheus + Grafana |
| Infrastructure | Docker + Kubernetes + Terraform |

---

## Author

**Kavibharathi** · LogicVeda Data Science & ML Internship · March 2026
