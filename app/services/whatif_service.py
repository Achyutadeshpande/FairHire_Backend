"""
WhatIfService — serves pre-computed What-If results instantly.

At deploy time, scripts/precompute_whatif.py trains 15-20 model variants
and saves each as a JSON file to whatif_cache/.  This service loads them
all into memory on first access for sub-millisecond responses.
"""

import json
import logging
from pathlib import Path
from functools import lru_cache

from app.services.gemini_service import get_gemini

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent.parent / "whatif_cache"

# Canonical feature combination keys — must match filenames produced by precompute script
VALID_COMBINATIONS = [
    "baseline",
    "no_gender",
    "no_age",
    "no_zipcode",
    "no_maritalstatus",
    "no_gender_age",
    "no_gender_zipcode",
    "no_gender_maritalstatus",
    "no_age_zipcode",
    "no_age_maritalstatus",
    "no_gender_age_zipcode",
    "no_gender_age_maritalstatus",
    "no_gender_zipcode_maritalstatus",
    "no_age_zipcode_maritalstatus",
    "no_gender_age_zipcode_maritalstatus",
]


class WhatIfService:
    def __init__(self):
        self._cache: dict[str, dict] = {}
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        for combo in VALID_COMBINATIONS:
            path = CACHE_DIR / f"{combo}.json"
            if path.exists():
                with open(path) as f:
                    self._cache[combo] = json.load(f)
            else:
                logger.warning("Pre-computed file missing: %s — run scripts/precompute_whatif.py", path)
        self._loaded = True

    def get(self, combination: str, explain: bool = True) -> dict:
        self._ensure_loaded()

        if combination not in VALID_COMBINATIONS:
            raise ValueError(
                f"Unknown combination '{combination}'. Valid: {VALID_COMBINATIONS}"
            )

        if combination not in self._cache:
            raise FileNotFoundError(
                f"Pre-computed data for '{combination}' not found. "
                "Run scripts/precompute_whatif.py first."
            )

        data = self._cache[combination]
        baseline = self._cache.get("baseline", {})

        bias_before = baseline.get("overall_bias_score", 50.0)
        bias_after  = data.get("overall_bias_score", 50.0)
        impact_pct  = round((bias_after - bias_before) / bias_before * 100, 1) if bias_before else 0.0

        removed = _combo_to_features(combination)

        gemini_explanation = ""
        if explain and removed:
            gemini = get_gemini()
            gemini_explanation = gemini.explain_whatif(
                removed=removed,
                before=bias_before,
                after=bias_after,
                metrics=data.get("metrics", {}),
            )

        return {
            "combination": combination,
            "removed_features": removed,
            "bias_before": bias_before,
            "bias_after": bias_after,
            "impact_pct": impact_pct,
            "metrics": data.get("metrics", {}),
            "gemini_explanation": gemini_explanation,
        }

    def list_combinations(self) -> list[str]:
        return VALID_COMBINATIONS


def _combo_to_features(combination: str) -> list[str]:
    """Turn 'no_gender_age' → ['Gender', 'Age']."""
    if combination == "baseline":
        return []
    raw = combination.replace("no_", "")
    mapping = {
        "gender": "Gender",
        "age": "Age",
        "zipcode": "ZipCode",
        "maritalstatus": "MaritalStatus",
    }
    parts = raw.split("_")
    return [mapping.get(p, p.title()) for p in parts]


_whatif = WhatIfService()


def get_whatif() -> WhatIfService:
    return _whatif
