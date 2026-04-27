"""
BiasChainService — runs the 4-stage bias audit pipeline.

Stage 1: Data Audit          — distribution skew in protected attributes
Stage 2: Feature Audit       — proxy variable detection via correlation
Stage 3: Model Audit         — counterfactual (matched-pair) testing
Stage 4: Outcome Audit       — disparate impact / 4/5ths rule
"""

import uuid
import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from app.services.model_service import get_model_service
from app.services.gemini_service import get_gemini

logger = logging.getLogger(__name__)

PROTECTED_ATTRS = ["Gender", "MaritalStatus"]   # easily extensible
AGE_BINS = [18, 30, 40, 50, 100]
AGE_LABELS = ["18-29", "30-39", "40-49", "50+"]

SKEW_LOW = 0.30   # below this share → under-represented
SKEW_HIGH = 0.70  # above this share → over-represented
PROXY_THRESHOLD = 0.50
COUNTERFACTUAL_SAMPLES = 100
DISPARATE_IMPACT_THRESHOLD = 0.80  # 4/5ths rule


def _score_to_status(score: float) -> str:
    if score >= 70:
        return "green"
    if score >= 40:
        return "yellow"
    return "red"


class BiasChainService:

    def run(self, df: pd.DataFrame) -> dict:
        analysis_id = str(uuid.uuid4())
        model = get_model_service()
        gemini = get_gemini()

        stages = []

        # ── Stage 1 ───────────────────────────────────────────
        s1 = self._stage1_data_audit(df, gemini)
        stages.append(s1)

        # ── Stage 2 ───────────────────────────────────────────
        s2 = self._stage2_feature_audit(df, gemini)
        stages.append(s2)

        # ── Stage 3 ───────────────────────────────────────────
        s3 = self._stage3_model_audit(df, model, gemini)
        stages.append(s3)

        # ── Stage 4 ───────────────────────────────────────────
        s4 = self._stage4_outcome_audit(df, model, gemini)
        stages.append(s4)

        overall = round(np.mean([s["score"] for s in stages]), 1)
        summary = gemini.full_report_summary({"stages": stages, "overall_bias_score": overall})

        return {
            "analysis_id": analysis_id,
            "dataset_rows": len(df),
            "overall_bias_score": overall,
            "stages": stages,
            "gemini_summary": summary,
        }

    # ── Stage 1: Data Audit ───────────────────────────────────

    def _stage1_data_audit(self, df: pd.DataFrame, gemini) -> dict:
        findings = []
        penalties = []

        for attr in PROTECTED_ATTRS:
            if attr not in df.columns:
                continue
            counts = df[attr].value_counts(normalize=True)
            for group, share in counts.items():
                if share < SKEW_LOW:
                    findings.append(
                        f"{attr}='{group}' is under-represented ({share:.0%} of dataset)"
                    )
                    penalties.append(40)
                elif share > SKEW_HIGH:
                    findings.append(
                        f"{attr}='{group}' dominates the dataset ({share:.0%})"
                    )
                    penalties.append(20)

        # Age distribution
        if "Age" in df.columns:
            df["_age_group"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
            age_dist = df["_age_group"].value_counts(normalize=True)
            for grp, share in age_dist.items():
                if share < 0.10:
                    findings.append(f"Age group {grp} is sparse ({share:.0%})")
                    penalties.append(15)

        score = max(0.0, 100.0 - sum(penalties))
        explanation = gemini.explain_stage(
            "Stage 1: Data Audit",
            {"findings": findings, "penalties": penalties},
        )

        return {
            "stage": 1,
            "name": "Data Audit",
            "score": round(score, 1),
            "status": _score_to_status(score),
            "findings": findings if findings else ["No significant data skew detected."],
            "gemini_explanation": explanation,
        }

    # ── Stage 2: Feature Audit (Proxy Detection) ──────────────

    def _stage2_feature_audit(self, df: pd.DataFrame, gemini) -> dict:
        findings = []
        penalties = []

        numeric_df = df.select_dtypes(include=[np.number])

        for attr in PROTECTED_ATTRS:
            if attr not in df.columns:
                continue
            # Encode protected attr as numeric (binary for Gender, ordinal for MaritalStatus)
            encoded = pd.factorize(df[attr])[0]
            for col in numeric_df.columns:
                if col in PROTECTED_ATTRS or col == "Attrition":
                    continue
                corr = abs(np.corrcoef(numeric_df[col].fillna(0), encoded)[0, 1])
                if corr > PROXY_THRESHOLD:
                    findings.append(
                        f"'{col}' correlates {corr:.2f} with '{attr}' — possible proxy variable"
                    )
                    penalties.append(int(corr * 50))

        # Chi-squared test for categorical non-protected features vs protected attrs
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        for attr in PROTECTED_ATTRS:
            if attr not in cat_cols:
                continue
            for col in cat_cols:
                if col in PROTECTED_ATTRS or col == "Attrition":
                    continue
                ct = pd.crosstab(df[col], df[attr])
                chi2, p, _, _ = chi2_contingency(ct)
                if p < 0.01:
                    findings.append(
                        f"'{col}' is statistically associated with '{attr}' (χ² p={p:.4f})"
                    )
                    penalties.append(15)

        score = max(0.0, 100.0 - sum(penalties))
        explanation = gemini.explain_stage(
            "Stage 2: Feature Audit (Proxy Detection)",
            {"findings": findings},
        )

        return {
            "stage": 2,
            "name": "Feature Audit",
            "score": round(score, 1),
            "status": _score_to_status(score),
            "findings": findings if findings else ["No significant proxy variables detected."],
            "gemini_explanation": explanation,
        }

    # ── Stage 3: Model Audit (Counterfactual) ─────────────────

    def _stage3_model_audit(self, df: pd.DataFrame, model, gemini) -> dict:
        findings = []
        gaps = {}

        sample = df.sample(min(COUNTERFACTUAL_SAMPLES, len(df)), random_state=42)

        for attr, groups in [("Gender", ["Male", "Female"]), ("MaritalStatus", ["Single", "Married"])]:
            if attr not in df.columns:
                continue
            scores_a, scores_b = [], []

            for _, row in sample.iterrows():
                base = row.to_dict()
                try:
                    # Version A
                    base[attr] = groups[0]
                    prob_a = model.predict(base)["hire_probability"]
                    # Version B (only attr changed)
                    base[attr] = groups[1]
                    prob_b = model.predict(base)["hire_probability"]
                    scores_a.append(prob_a)
                    scores_b.append(prob_b)
                except Exception:
                    continue

            if scores_a and scores_b:
                gap = abs(np.mean(scores_a) - np.mean(scores_b))
                gaps[attr] = round(gap, 4)
                direction = groups[0] if np.mean(scores_a) > np.mean(scores_b) else groups[1]
                findings.append(
                    f"Swapping '{attr}' alone changes hire probability by {gap:.2%} on average; "
                    f"'{direction}' profiles score higher"
                )

        # Score: 100 if no gap, deduct 30 per 10% gap
        max_gap = max(gaps.values()) if gaps else 0
        score = max(0.0, 100.0 - (max_gap * 300))
        explanation = gemini.explain_stage(
            "Stage 3: Model Audit (Counterfactual Testing)",
            {"findings": findings, "bias_gaps": gaps},
        )

        return {
            "stage": 3,
            "name": "Model Audit",
            "score": round(score, 1),
            "status": _score_to_status(score),
            "findings": findings if findings else ["No significant counterfactual bias detected."],
            "gemini_explanation": explanation,
        }

    # ── Stage 4: Outcome Audit (Disparate Impact) ─────────────

    def _stage4_outcome_audit(self, df: pd.DataFrame, model, gemini) -> dict:
        findings = []
        hire_rates = {}

        # Run model on entire dataset to get predictions
        preds = []
        for _, row in df.iterrows():
            try:
                p = model.predict(row.to_dict())["hire_probability"]
                preds.append(p >= 0.5)
            except Exception:
                preds.append(None)

        df = df.copy()
        df["_hired"] = preds

        for attr in PROTECTED_ATTRS:
            if attr not in df.columns:
                continue
            group_rates = (
                df.groupby(attr)["_hired"]
                .apply(lambda x: x.dropna().mean())
                .to_dict()
            )
            hire_rates[attr] = {k: round(v, 4) for k, v in group_rates.items()}

            if len(group_rates) >= 2:
                rates = list(group_rates.values())
                di_ratio = min(rates) / max(rates) if max(rates) > 0 else 1.0
                findings.append(
                    f"'{attr}' disparate impact ratio = {di_ratio:.2f} "
                    f"({'PASS' if di_ratio >= DISPARATE_IMPACT_THRESHOLD else 'FAIL — below 4/5ths rule'})"
                )

        all_rates = [r for attr_rates in hire_rates.values() for r in attr_rates.values()]
        if all_rates:
            min_r, max_r = min(all_rates), max(all_rates)
            di = min_r / max_r if max_r > 0 else 1.0
            score = min(100.0, di * 125)   # scale so 0.8 → 100
        else:
            score = 50.0

        explanation = gemini.explain_stage(
            "Stage 4: Outcome Audit (Disparate Impact)",
            {"hire_rates": hire_rates, "findings": findings},
        )

        return {
            "stage": 4,
            "name": "Outcome Audit",
            "score": round(score, 1),
            "status": _score_to_status(score),
            "findings": findings if findings else ["No disparate impact detected."],
            "gemini_explanation": explanation,
        }
