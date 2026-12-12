# Phishing MLOps Pipeline

[![CI](https://github.com/RoushanRaj-cmd/phishing-mlops-pipeline/actions/workflows/main.yml/badge.svg)](https://github.com/RoushanRaj-cmd/phishing-mlops-pipeline/actions/workflows/main.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Modular MLOps training and inference pipeline for binary phishing URL detection across 30 lexical, SSL, DNS, and domain-reputation features (`11,055` labeled observations). Designed around strict artifact handoffs between stages — ingestion (MongoDB or zero-dependency CSV fallback), schema and Kolmogorov-Smirnov drift validation, KNN missing-value imputation, F1-scored classifier selection with MLflow tracking, and a Dockerized FastAPI prediction server.

---

## System Architecture

```mermaid
flowchart TB
    SRC["1. Data Source<br/>MongoDB Atlas or Local CSV"] --> ING["2. DataIngestion<br/>Feature Store + 80/20 Split"]
    ING --> VAL["3. DataValidation<br/>Schema Check + KS Drift YAML"]
    VAL --> TRF["4. DataTransformation<br/>KNNImputer (k=3) Pipeline"]
    TRF --> TRN["5. ModelTrainer<br/>5 Classifiers + GridSearchCV (F1)"]
    TRN --> MLF["6a. MLflow Registry<br/>Metrics + Model Signature"]
    TRN --> ART["6b. Bundled Artifact<br/>final_model/model.pkl"]
    ART --> API["7. FastAPI Server<br/>POST /predict · GET /health"]
```

---

## Stage-by-Stage Engineering Breakdown

1. **Data Ingestion (`networksecurity/components/data_ingestion.py`):**
   - Connects to MongoDB Atlas when `MONGO_DB_URL` is provided (stripping MongoDB's `_id` field cleanly), or falls back automatically to `Network_Data/phisingData.csv` so local training, Docker builds, and CI run without external database dependencies.
   - Persists raw feature-store snapshots and deterministic 80/20 train-test splits (`random_state=42`).
2. **Schema & Drift Validation (`networksecurity/components/data_validation.py`):**
   - Verifies exact column count alignment against `data_schema/schema.yaml` (`30` input features + `Result` target).
   - Executes two-sample Kolmogorov-Smirnov tests (`scipy.stats.ks_2samp`, $\alpha = 0.05$) across every feature between train and test splits and writes a per-column YAML drift report.
3. **Transformation (`networksecurity/components/data_transformation.py`):**
   - Normalizes phishing labels (`-1 -> 0`, `1 -> 1`) and fits a scikit-learn `Pipeline` with `KNNImputer(n_neighbors=3, weights="uniform")` strictly on training data to prevent test leakage.
4. **Model Selection & MLflow Tracking (`networksecurity/components/model_trainer.py`):**
   - Tunes `RandomForest`, `GradientBoosting`, `DecisionTree`, `AdaBoost`, and `LogisticRegression` via 3-fold `GridSearchCV` optimizing **F1 score** (rather than regression R²).
   - Logs train/test precision, recall, F1, and inferred MLflow model signatures, then wraps `(preprocessor, best_model)` inside `NetworkModel` and exports `final_model/model.pkl` so inference applies identical preprocessing automatically.
5. **FastAPI Serving (`app.py`):**
   - Validates all 30 schema features on `POST /predict` (returning HTTP `422` on missing features and `503` if the model hasn't been trained yet) and exposes readiness status on `GET /health`.

---

## Project Structure

```text
.
├── app.py                                      # FastAPI inference API (/predict, /health)
├── main.py                                     # CLI training orchestrator (--fast, --no-mlflow)
├── push_data.py                                # Optional MongoDB Atlas CSV loader
├── data_schema/schema.yaml                     # Canonical 31-column dataset schema
├── Network_Data/phisingData.csv                # 11,055-row UCI phishing feature dataset
├── networksecurity/
│   ├── components/                             # Ingestion, Validation, Transformation, Trainer
│   ├── constant/training_pipeline/             # Pipeline constants & defaults
│   ├── entity/                                 # Typed config & artifact dataclasses
│   ├── exception/ & logging/                   # Structured error tracebacks & logging
│   └── utils/                                  # YAML/pickle I/O, GridSearchCV F1, NetworkModel
├── tests/test_pipeline.py                      # End-to-end train + FastAPI TestClient suite
├── Dockerfile
└── docker-compose.yml                          # FastAPI API + MLflow tracking UI
```

## Quickstart

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Fast smoke training run without external MLflow server
python main.py --fast --no-mlflow

# Full grid search with local MLflow logging
python main.py

# Start FastAPI prediction server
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
