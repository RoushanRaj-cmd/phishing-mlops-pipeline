"""End-to-end MLOps pipeline and FastAPI inference tests."""

import pandas as pd
from fastapi.testclient import TestClient

import app as app_module
from main import run_training_pipeline
from networksecurity.constant.training_pipeline import SCHEMA_FILE_PATH, TARGET_COLUMN
from networksecurity.utils.main_utils.utils import read_yaml_file


def test_end_to_end_training_and_fastapi_inference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Link schema and a compact stratified sample of the real phishing dataset
    repo_root = app_module.Path(__file__).resolve().parent.parent
    (tmp_path / "data_schema").mkdir()
    (tmp_path / "data_schema" / "schema.yaml").write_text(
        (repo_root / SCHEMA_FILE_PATH).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "Network_Data").mkdir()
    full_df = pd.read_csv(repo_root / "Network_Data" / "phisingData.csv")
    sample_df = pd.concat(
        [
            full_df[full_df[TARGET_COLUMN] == 1].head(100),
            full_df[full_df[TARGET_COLUMN] == -1].head(100),
        ],
        ignore_index=True,
    )
    sample_df.to_csv(tmp_path / "Network_Data" / "phisingData.csv", index=False)

    artifact = run_training_pipeline(enable_mlflow=False, fast_mode=True)
    assert artifact.test_metric_artifact.f1_score > 0.70
    assert (tmp_path / "final_model" / "model.pkl").exists()

    # Verify FastAPI /health and /predict against the trained artifact
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "final_model" / "model.pkl")
    client = TestClient(app_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    assert health.json()["expected_features"] == 30

    schema = read_yaml_file(SCHEMA_FILE_PATH)
    feature_cols = [c for c in schema["numerical_columns"] if c != TARGET_COLUMN]
    sample_row = sample_df[feature_cols].iloc[0].to_dict()

    resp = client.post("/predict", json={"features": sample_row})
    assert resp.status_code == 200
    assert resp.json()["label"] in ("legitimate", "phishing")
