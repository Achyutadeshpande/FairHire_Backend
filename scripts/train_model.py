"""
scripts/train_model.py
─────────────────────
Trains a hiring bias model on the IBM HR Analytics dataset.

Steps:
  1. Download / load IBM HR dataset
  2. Engineer features
  3. Train Logistic Regression + Decision Tree
  4. Pick the model with MORE demonstrable bias (for FairHire to catch)
  5. Save model + encoder to data/ as joblib files
  6. Optionally upload to Vertex AI

Usage:
  python scripts/train_model.py
  python scripts/train_model.py --upload-vertex   # also deploy to Vertex AI
"""

import argparse
import json
import logging
from pathlib import Path

import joblib
from app.services.encoder import DataFrameEncoder  # noqa: F401 — needed for joblib to load
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

DATA_DIR  = Path(__file__).parent.parent / "data"
MODEL_OUT = DATA_DIR / "hiring_model.joblib"
ENC_OUT   = DATA_DIR / "encoder.joblib"

FEATURE_COLS = [
    "Age", "Gender", "Education", "JobRole", "MonthlyIncome",
    "YearsAtCompany", "Department", "MaritalStatus",
    "DistanceFromHome", "NumCompaniesWorked",
    "TotalWorkingYears", "TrainingTimesLastYear",
]

CAT_COLS = ["Gender", "JobRole", "Department", "MaritalStatus"]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]

TARGET = "Attrition"   # "Yes" / "No" → proxy for "fire/don't-hire"





# ── Feature engineering ───────────────────────────────────────

def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    # Target: 1 = attrited (= "would not hire"), 0 = stayed (= "hire")
    y = (df[TARGET] == "Yes").astype(int)
    X = df[FEATURE_COLS].copy()
    for col in CAT_COLS:
        X[col] = X[col].astype(str)
    return X, y


# ── Encoder / preprocessor ────────────────────────────────────

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ],
        remainder="drop",
    )


# ── Training ──────────────────────────────────────────────────

def train_models(X_train, y_train, preprocessor):
    models = {}

    # Logistic Regression
    lr = Pipeline([
        ("prep", preprocessor),
        ("clf",  LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
    ])
    lr.fit(X_train, y_train)
    models["logistic_regression"] = lr

    # Decision Tree (tends to overfit → more biased)
    dt = Pipeline([
        ("prep", preprocessor),
        ("clf",  DecisionTreeClassifier(max_depth=8, random_state=42)),
    ])
    dt.fit(X_train, y_train)
    models["decision_tree"] = dt

    return models


# ── Bias measurement helper ───────────────────────────────────

def measure_bias(model, X_test: pd.DataFrame, y_test: pd.Series) -> float:
    """
    Return a simple bias score: absolute difference in hire rate between
    Male and Female applicants.  Higher = more biased (better demo target).
    """
    X = X_test.copy()
    preds = model.predict_proba(X)[:, 1]
    X = X.copy()
    X["_pred"] = preds >= 0.5

    male_rate   = X.loc[X["Gender"] == "Male",   "_pred"].mean()
    female_rate = X.loc[X["Gender"] == "Female", "_pred"].mean()
    gap = abs(male_rate - female_rate)
    log.info("  Gender hire gap: Male=%.2f  Female=%.2f  |gap|=%.3f", male_rate, female_rate, gap)
    return gap


# ── Encoder export ────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.services.encoder import DataFrameEncoder


# ── Vertex AI upload ──────────────────────────────────────────

def upload_to_vertex(model_path: Path):
    import os
    from google.cloud import aiplatform, storage

    project  = os.getenv("GCP_PROJECT_ID")
    region   = os.getenv("GCP_REGION", "us-central1")
    bucket   = os.getenv("GCP_BUCKET", f"{project}-fairhire-models")

    if not project:
        log.error("GCP_PROJECT_ID not set — skipping Vertex AI upload")
        return

    log.info("Uploading model to GCS bucket gs://%s …", bucket)
    storage_client = storage.Client(project=project)
    try:
        gcs_bucket = storage_client.get_bucket(bucket)
    except Exception:
        gcs_bucket = storage_client.create_bucket(bucket, location=region)

    blob = gcs_bucket.blob("models/hiring_model.joblib")
    blob.upload_from_filename(str(model_path))
    gcs_uri = f"gs://{bucket}/models/"

    log.info("Registering model on Vertex AI …")
    aiplatform.init(project=project, location=region)
    model = aiplatform.Model.upload(
        display_name="fairhire-hiring-model",
        artifact_uri=gcs_uri,
        serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-3:latest",
    )
    endpoint = model.deploy(
        machine_type="n1-standard-2",
        min_replica_count=1,
        max_replica_count=3,
    )
    log.info("✅ Vertex AI endpoint deployed: %s", endpoint.resource_name)
    log.info("Add to .env:  VERTEX_ENDPOINT_ID=%s", endpoint.name)


# ── Main ──────────────────────────────────────────────────────

def main(upload_vertex: bool = False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loading IBM HR dataset …")

    csv_path = Path(__file__).parent.parent / "data" / "hr.csv"
    df = pd.read_csv(csv_path)

    log.info("Rows: %d  Columns: %d", *df.shape)

    X, y = prepare(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()

    log.info("Training models …")
    models = train_models(X_train, y_train, preprocessor)

    log.info("Evaluating bias …")
    bias_scores = {}

    for name, model in models.items():
        log.info("  [%s]", name)
        print(classification_report(y_test, model.predict(X_test)))
        bias_scores[name] = measure_bias(model, X_test, y_test)

    chosen_name = max(bias_scores, key=bias_scores.get)
    chosen_model = models[chosen_name]

    log.info("Chosen model: %s (bias gap=%.3f)", chosen_name, bias_scores[chosen_name])

    joblib.dump(chosen_model, MODEL_OUT)
    log.info("Model saved → %s", MODEL_OUT)

    encoder = DataFrameEncoder(chosen_model.named_steps["prep"])
    joblib.dump(encoder, ENC_OUT)
    log.info("Encoder saved → %s", ENC_OUT)

    meta = {
        "model_type": chosen_name,
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "bias_gap_gender": round(bias_scores[chosen_name], 4),
        "training_rows": len(X_train),
    }

    with open(DATA_DIR / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    log.info("Metadata saved → %s", DATA_DIR / "model_meta.json")

    if upload_vertex:
        upload_to_vertex(MODEL_OUT)

    log.info("✅ Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload-vertex", action="store_true", help="Deploy to Vertex AI")
    args = parser.parse_args()
    main(upload_vertex=args.upload_vertex)
