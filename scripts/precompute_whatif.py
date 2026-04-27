"""
scripts/precompute_whatif.py
────────────────────────────
Pre-computes bias metrics for every feature combination used in the
What-If Simulator.  Run this ONCE before deployment (~1-2 hrs on laptop).

Each combination:
  1. Retrains the model with those features removed
  2. Runs it on the full dataset
  3. Computes bias metrics
  4. Saves as whatif_cache/{combination}.json

Usage:
  python scripts/precompute_whatif.py
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

DATA_DIR   = Path(__file__).parent.parent / "data"
CACHE_DIR  = Path(__file__).parent.parent / "whatif_cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# All features the model can use
ALL_FEATURES = [
    "Age", "Gender", "Education", "JobRole", "MonthlyIncome",
    "YearsAtCompany", "Department", "MaritalStatus",
    "DistanceFromHome", "NumCompaniesWorked",
    "TotalWorkingYears", "TrainingTimesLastYear",
]

# Features that can be toggled in the What-If UI
REMOVABLE = {
    "gender":         "Gender",
    "age":            "Age",
    "zipcode":        "DistanceFromHome",   # closest proxy; real app uses ZipCode
    "maritalstatus":  "MaritalStatus",
}

CAT_COLS = ["Gender", "JobRole", "Department", "MaritalStatus"]
TARGET   = "Attrition"

# All 15 combinations (power set of 4 removable features, including baseline)
COMBINATIONS = [
    [],                                                       # baseline
    ["gender"],
    ["age"],
    ["zipcode"],
    ["maritalstatus"],
    ["gender", "age"],
    ["gender", "zipcode"],
    ["gender", "maritalstatus"],
    ["age", "zipcode"],
    ["age", "maritalstatus"],
    ["zipcode", "maritalstatus"],
    ["gender", "age", "zipcode"],
    ["gender", "age", "maritalstatus"],
    ["gender", "zipcode", "maritalstatus"],
    ["age", "zipcode", "maritalstatus"],
    ["gender", "age", "zipcode", "maritalstatus"],
]


# ── Helpers ───────────────────────────────────────────────────

def combo_key(removed: list[str]) -> str:
    if not removed:
        return "baseline"
    return "no_" + "_".join(sorted(removed))


def build_model(features: list[str]) -> Pipeline:
    cat = [c for c in CAT_COLS if c in features]
    num = [c for c in features if c not in CAT_COLS]
    transformers = []
    if num:
        transformers.append(("num", StandardScaler(), num))
    if cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("prep", ct),
        ("clf",  DecisionTreeClassifier(max_depth=8, random_state=42)),
    ])


def compute_bias_metrics(model: Pipeline, X: pd.DataFrame, features: list[str]) -> dict:
    """Compute fairness metrics on the full dataset."""
    preds = model.predict_proba(X[features])[:, 1]
    hired = preds >= 0.5

    metrics = {}

    # Gender hire rates
    if "Gender" in X.columns:
        for grp in X["Gender"].unique():
            mask = X["Gender"] == grp
            metrics[f"hire_rate_{grp.lower()}"] = round(float(hired[mask].mean()), 4)

    # Age group hire rates
    if "Age" in X.columns:
        X = X.copy()
        X["_age_group"] = pd.cut(X["Age"], bins=[18, 30, 40, 50, 100],
                                  labels=["18-29", "30-39", "40-49", "50+"])
        for grp in X["_age_group"].cat.categories:
            mask = X["_age_group"] == grp
            if mask.sum() > 0:
                metrics[f"hire_rate_age_{grp}"] = round(float(hired[mask].mean()), 4)

    # Disparate impact
    gender_rates = [v for k, v in metrics.items() if k.startswith("hire_rate_") and "age" not in k]
    if len(gender_rates) >= 2:
        di = min(gender_rates) / max(gender_rates) if max(gender_rates) > 0 else 1.0
        metrics["disparate_impact_ratio"] = round(di, 4)
        metrics["passes_fourfifths_rule"]  = di >= 0.80

    return metrics


def compute_overall_bias_score(metrics: dict) -> float:
    """
    Convert detailed metrics into a single 0-100 bias score.
    100 = perfectly fair, 0 = severely biased.
    """
    di = metrics.get("disparate_impact_ratio", 1.0)
    # Scale: DI of 0.8 → score 100, DI of 0 → score 0
    return round(min(100.0, di * 125), 1)


# ── Main ──────────────────────────────────────────────────────

def main():
    csv_path = DATA_DIR / "ibm_hr_demo.csv"
    if not csv_path.exists():
        log.error("Dataset not found at %s. Run scripts/train_model.py first.", csv_path)
        return

    log.info("Loading dataset …")
    df = pd.read_csv(csv_path)
    y  = (df[TARGET] == "Yes").astype(int)

    total = len(COMBINATIONS)
    for idx, removed_keys in enumerate(COMBINATIONS, 1):
        key = combo_key(removed_keys)
        out_path = CACHE_DIR / f"{key}.json"

        log.info("[%d/%d] Computing: %s", idx, total, key)

        # Determine active features
        removed_cols = [REMOVABLE[k] for k in removed_keys]
        features     = [f for f in ALL_FEATURES if f not in removed_cols]

        X = df[features].copy()
        for col in CAT_COLS:
            if col in X.columns:
                X[col] = X[col].astype(str)

        # Train on 80%, evaluate on full dataset for demo richness
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        model = build_model(features)
        model.fit(X_train, y_train)

        metrics = compute_bias_metrics(model, df.copy(), features)
        overall_score = compute_overall_bias_score(metrics)

        payload = {
            "combination":       key,
            "removed_features":  removed_cols,
            "active_features":   features,
            "overall_bias_score": overall_score,
            "metrics":           metrics,
        }

        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)

        log.info("  → saved %s  (bias_score=%.1f, DI=%.3f)",
                 out_path.name, overall_score,
                 metrics.get("disparate_impact_ratio", 0))

    log.info("✅ Pre-computation complete! %d files saved to %s", total, CACHE_DIR)


if __name__ == "__main__":
    main()
