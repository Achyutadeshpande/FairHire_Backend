"""
ModelService — loads the trained sklearn model from disk (local/Cloud Run)
and exposes a predict() method.  Falls back to Vertex AI endpoint when
VERTEX_ENDPOINT_ID is set.
"""

import os
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent.parent.parent / "data" / "hiring_model.joblib"
ENCODER_PATH = Path(__file__).parent.parent.parent / "data" / "encoder.joblib"

FEATURE_COLS = [
    "Age", "Gender", "Education", "JobRole", "MonthlyIncome",
    "YearsAtCompany", "Department", "MaritalStatus",
    "DistanceFromHome", "NumCompaniesWorked",
    "TotalWorkingYears", "TrainingTimesLastYear",
]

CATEGORICAL_COLS = ["Gender", "JobRole", "Department", "MaritalStatus"]


class ModelService:
    def __init__(self):
        self.model = None
        self.encoder = None
        self.vertex_client = None
        self.is_loaded = False

    # ── Lifecycle ─────────────────────────────────────────────

    def load(self):
        """Load model from disk; prepare Vertex AI client if configured."""
        try:
            if MODEL_PATH.exists():
                self.model = joblib.load(MODEL_PATH)
                self.encoder = joblib.load(ENCODER_PATH)
                logger.info("Local sklearn model loaded from %s", MODEL_PATH)
            else:
                logger.warning("No local model found at %s — using Vertex AI only", MODEL_PATH)

            # Optionally set up Vertex AI client
            endpoint_id = os.getenv("VERTEX_ENDPOINT_ID")
            if endpoint_id:
                from google.cloud import aiplatform
                aiplatform.init(
                    project=os.getenv("GCP_PROJECT_ID"),
                    location=os.getenv("GCP_REGION", "us-central1"),
                )
                self.vertex_client = aiplatform.Endpoint(endpoint_id)
                logger.info("Vertex AI endpoint connected: %s", endpoint_id)

            self.is_loaded = True
        except Exception as exc:
            logger.error("Model load failed: %s", exc)

    def unload(self):
        self.model = None
        self.encoder = None
        self.is_loaded = False

    # ── Prediction ────────────────────────────────────────────

    def predict(self, applicant: dict) -> dict:
        """Return hire probability for a single applicant dict."""
        if self.vertex_client:
            return self._predict_vertex(applicant)
        if self.model:
            return self._predict_local(applicant)
        raise RuntimeError("No model available — train the model first (see scripts/train_model.py)")

    def predict_batch(self, applicants: list[dict]) -> list[dict]:
        return [self.predict(a) for a in applicants]

    # ── Internal helpers ──────────────────────────────────────

    def _prepare_features(self, applicant: dict) -> np.ndarray:
        df = pd.DataFrame([applicant])[FEATURE_COLS]
        for col in CATEGORICAL_COLS:
            df[col] = df[col].astype(str)
        X = self.encoder.transform(df)
        return X

    def _predict_local(self, applicant: dict) -> dict:
        X = self._prepare_features(applicant)
        prob = float(self.model.predict_proba(X)[0][1])
        return {
            "hire_probability": round(prob, 4),
            "decision": "hire" if prob >= 0.5 else "reject",
            "confidence": round(max(prob, 1 - prob), 4),
        }

    def _predict_vertex(self, applicant: dict) -> dict:
        """Call the deployed Vertex AI endpoint."""
        instance = {k: str(v) if isinstance(v, str) else v for k, v in applicant.items()}
        response = self.vertex_client.predict(instances=[instance])
        prob = float(response.predictions[0]["hire_probability"])
        return {
            "hire_probability": round(prob, 4),
            "decision": "hire" if prob >= 0.5 else "reject",
            "confidence": round(max(prob, 1 - prob), 4),
        }


# Singleton
_service = ModelService()


def get_model_service() -> ModelService:
    return _service
