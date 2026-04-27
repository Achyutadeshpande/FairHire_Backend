"""
Shared Pydantic schemas used across the API.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── Applicant profile sent to Vertex AI ───────────────────────
class ApplicantProfile(BaseModel):
    Age: int
    Gender: str                  # "Male" | "Female"
    Education: int               # 1-5
    JobRole: str
    MonthlyIncome: float
    YearsAtCompany: int
    Department: str
    MaritalStatus: str           # "Single" | "Married" | "Divorced"
    DistanceFromHome: int
    NumCompaniesWorked: int
    TotalWorkingYears: int
    TrainingTimesLastYear: int


# ── BiasChain stage result ─────────────────────────────────────
class StageResult(BaseModel):
    stage: int
    name: str
    score: float = Field(ge=0, le=100)       # 0 = very biased, 100 = fair
    status: str                               # "green" | "yellow" | "red"
    findings: list[str]
    gemini_explanation: str


# ── Full BiasChain analysis response ──────────────────────────
class AnalysisResponse(BaseModel):
    analysis_id: str
    dataset_rows: int
    overall_bias_score: float
    stages: list[StageResult]
    gemini_summary: str


# ── Vertex AI prediction response ─────────────────────────────
class PredictionResponse(BaseModel):
    hire_probability: float
    decision: str                # "hire" | "reject"
    confidence: float


# ── What-If response ──────────────────────────────────────────
class WhatIfResponse(BaseModel):
    combination: str
    removed_features: list[str]
    bias_before: float
    bias_after: float
    impact_pct: float
    metrics: dict
    gemini_explanation: str


# ── BiasLens simulation step ──────────────────────────────────
class SimulationStep(BaseModel):
    step_number: int
    applicant_id: str
    decision: str
    hire_probability: float
    demographic: dict
    running_fairness_score: float
    running_hire_rates: dict
    alert: Optional[str] = None
    gemini_commentary: Optional[str] = None   # only sent every N steps


# ── Gemini explain request ────────────────────────────────────
class ExplainRequest(BaseModel):
    context: str          # JSON-serialised findings to explain
    audience: str = "hr"  # "hr" | "technical"


# ── BigQuery bias metrics response ────────────────────────────
class BiasMetrics(BaseModel):
    gender_hire_rates: dict
    age_group_hire_rates: dict
    department_gender_rates: dict
    disparate_impact_ratio: float
    overall_fairness_score: float
