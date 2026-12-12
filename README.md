# Phishing MLOps Pipeline

[![CI](https://github.com/RoushanRaj-cmd/phishing-mlops-pipeline/actions/workflows/main.yml/badge.svg)](https://github.com/RoushanRaj-cmd/phishing-mlops-pipeline/actions/workflows/main.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Modular MLOps training and inference pipeline for phishing URL detection over 30 lexical, SSL, DNS, and domain-reputation features (`11,055` labeled samples). Covers data ingestion (MongoDB or local CSV fallback), schema and Kolmogorov-Smirnov drift validation, KNN missing-value imputation, F1-scored classifier grid search with MLflow tracking, and a FastAPI prediction service.

## Architecture

```mermaid
flowchart LR
    SRC["MongoDB Atlas\nor Local CSV"] --> ING["DataIngestion\nFeature Store + Train/Test Split"]
    ING --> VAL["DataValidation\nSchema Check + KS Drift Report"]
    VAL --> TRF["DataTransformation\nKNNImputer Pipeline"]
    TRF --> TRN["ModelTrainer\nGridSearchCV (F1) across 5 Classifiers"]
    TRN --> MLF["MLflow Tracking\nMetrics + Model Signature"]
    TRN --> ART["final_model/model.pkl\n(Preprocessor + Estimator)"]
    ART --> API["FastAPI Service\n/predict · /health"]
```

## Pipeline Stages

1. **Ingestion (`data_ingestion.py`):** Pulls records from MongoDB when `MONGO_DB_URL` is configured, or falls back directly to `Network_Data/phisingData.csv` for zero-dependency local runs.
2. **Validation (`data_validation.py`):** Verifies column alignment against `data_schema/schema.yaml` and runs two-sample KS tests across every feature to emit a YAML drift report.
3. **Transformation (`data_transformation.py`):** Maps target labels (`-1 -> 0`) and fits a `KNNImputer` (`n_neighbors=3`) preprocessing pipeline serialized alongside the classifier.
4. **Training & Tracking (`model_trainer.py`):** Tunes `RandomForest`, `GradientBoosting`, `DecisionTree`, `AdaBoost`, and `LogisticRegression` via 3-fold `GridSearchCV` optimizing F1 score, logs metrics and model signatures to MLflow, and saves the bundled `NetworkModel` (`preprocessor + estimator`) to `final_model/model.pkl`.
5. **Inference (`app.py`):** Serves `POST /predict` and `GET /health` via FastAPI with strict 30-feature payload validation.

## Quickstart

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train end-to-end (use --fast for a quick smoke run, --no-mlflow to skip tracking)
python main.py --fast --no-mlflow

# Start FastAPI server
uvicorn app:app --reload --port 8000
```

### Docker Compose (FastAPI + MLflow UI)

```bash
docker compose up --build
```

- Inference API & Swagger UI: `http://localhost:8000/docs`
- MLflow Tracking Server: `http://localhost:5000`

## Testing & Linting

```bash
ruff check app.py main.py tests
pytest -v
```
