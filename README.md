![Bank Churn MLOps Service](assets/banner.png)

# Bank Churn MLOps Service

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](docker-compose.yml)

An end-to-end **MLOps Customer Churn Prediction Service** pairing a reproducible **scikit-learn** training pipeline with a **FastAPI** inference microservice, a **Streamlit** interactive risk client, **Docker Compose** orchestration, and automated **GitHub Actions CI** smoke testing.

---

## System Architecture

```mermaid
flowchart LR
    CSV["Dataset (data/bank_churn_modelling.csv)"] --> Train["Training Pipeline (train_model.py)"]
    Train -->|"ColumnTransformer + RandomForest"| Artifact["Serialized Pipeline (backend/model.pkl)"]
    Artifact --> API["FastAPI Inference Service (backend/app/main.py)"]
    UI["Streamlit Risk Client (frontend/app.py)"] -->|"POST /predict (JSON)"| API
    API -->|"Pydantic Validation + Scoring"| UI
    CI["GitHub Actions CI"] -.->|"Lint + Train + TestClient Smoke Test"| API
```

---

## Model & Pipeline Highlights

- **Self-Contained Sklearn Pipeline**: `ColumnTransformer` (`OneHotEncoder` on `Geography` and `Gender` with `handle_unknown="ignore"`) bundled directly with a class-balanced `RandomForestClassifier` (`n_estimators=200`, `max_depth=10`, `class_weight="balanced"`).
- **Zero Train/Serve Skew**: All feature encoding lives inside `backend/model.pkl`, eliminating external scaler drift.
- **Performance Benchmark**: **~84% Accuracy** | **~86% ROC-AUC** on stratified 80/20 holdout evaluation (10,000 customer records, ~20% churn class imbalance).
- **Strict API Contracts**: Pydantic v2 request/response validation (`CreditScore` 300–850, `Geography`, `Gender`, `Age`, `Tenure`, `NumOfProducts`, etc.) with Swagger docs at `/docs`.

---

## Project Structure

```text
bank-churn-mlops-service/
├── .github/workflows/ci.yml        # Ruff lint + training + FastAPI TestClient CI
├── data/
│   └── bank_churn_modelling.csv    # Customer churn dataset (10,000 rows)
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                 # FastAPI service (/health, /predict, /docs)
│   │   └── model.py                # Model loader & predict_churn()
│   ├── model.pkl                   # Trained sklearn pipeline artifact
│   └── requirements.txt            # Backend service dependencies
├── frontend/
│   ├── app.py                      # Streamlit interactive client
│   └── requirements.txt            # Frontend client dependencies
├── train_model.py                  # Reproducible training & evaluation script
├── Dockerfile                      # FastAPI backend container (trains on build)
├── Dockerfile.frontend             # Streamlit UI container
├── docker-compose.yml              # Full-stack multi-container orchestration
├── requirements.txt                # Unified local dev dependencies
├── .gitignore
└── LICENSE                         # MIT License
```

---

## Quick Start

### Option 1: Docker Compose (Recommended)

```bash
git clone https://github.com/mirzahammad1/bank-churn-mlops-service.git
cd bank-churn-mlops-service
docker compose up --build
```

- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Health Endpoint:** `http://localhost:8000/health`
- **Streamlit Frontend:** `http://localhost:8501`

### Option 2: Local Development

```bash
git clone https://github.com/mirzahammad1/bank-churn-mlops-service.git
cd bank-churn-mlops-service

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Train & serialize the pipeline
python train_model.py

# 2. Launch FastAPI backend (Terminal 1)
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 3. Launch Streamlit client (Terminal 2)
cd frontend && streamlit run app.py
```

---

## API Reference

### `POST /predict`

**Request:**
```json
{
  "CreditScore": 619,
  "Geography": "France",
  "Gender": "Female",
  "Age": 42,
  "Tenure": 2,
  "Balance": 0.0,
  "NumOfProducts": 1,
  "HasCrCard": 1,
  "IsActiveMember": 1,
  "EstimatedSalary": 101348.88
}
```

**Response:**
```json
{
  "prediction": 0,
  "probability": 0.1234,
  "churn_label": "No Churn"
}
```

---

## Dataset Churn Profile

![Bank Churn Rate by Geography](assets/churn_by_geography.png)

---

## License

This project is licensed under the [MIT License](LICENSE).
