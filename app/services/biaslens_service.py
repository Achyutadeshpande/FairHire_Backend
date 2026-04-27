"""
BiasLensService — manages real-time simulation state.

Each session streams applicants one by one through the Vertex AI model
and tracks running fairness metrics.  State is kept in memory (suitable
for Cloud Run single-instance dev/demo; for multi-instance production
move state to Firestore/Redis).
"""

import uuid
import random
import logging
from collections import defaultdict, deque

import pandas as pd
import numpy as np

from app.services.model_service import get_model_service
from app.services.gemini_service import get_gemini

logger = logging.getLogger(__name__)

FAIRNESS_ALERT_THRESHOLD = 60.0   # fire alert when score drops below this
COMMENTARY_EVERY = 10             # generate Gemini commentary every N steps
WINDOW_SIZE = 20                  # rolling window for commentary


class SessionState:
    def __init__(self, session_id: str, applicants: list[dict]):
        self.session_id = session_id
        self.applicants = applicants
        self.step = 0
        self.decisions: list[dict] = []
        self.group_decisions: dict = defaultdict(lambda: {"hired": 0, "total": 0})
        self.window: deque = deque(maxlen=WINDOW_SIZE)

    def next_applicant(self) -> dict | None:
        if self.step >= len(self.applicants):
            return None
        a = self.applicants[self.step]
        self.step += 1
        return a

    def record(self, applicant: dict, decision: str, prob: float):
        gender = applicant.get("Gender", "Unknown")
        self.group_decisions[gender]["total"] += 1
        if decision == "hire":
            self.group_decisions[gender]["hired"] += 1
        entry = {"gender": gender, "decision": decision, "prob": prob, "step": self.step}
        self.decisions.append(entry)
        self.window.append(entry)

    def running_hire_rates(self) -> dict:
        rates = {}
        for group, counts in self.group_decisions.items():
            total = counts["total"]
            rates[group] = round(counts["hired"] / total, 4) if total else 0.0
        return rates

    def fairness_score(self) -> float:
        rates = list(self.running_hire_rates().values())
        if len(rates) < 2:
            return 100.0
        di = min(rates) / max(rates) if max(rates) > 0 else 1.0
        return round(min(100.0, di * 125), 1)


# In-process session store
_sessions: dict[str, SessionState] = {}


class BiasLensService:

    def create_session(self, df: pd.DataFrame) -> str:
        """Shuffle the dataset and create a new simulation session."""
        applicants = df.sample(frac=1, random_state=random.randint(0, 9999)).to_dict("records")
        session_id = str(uuid.uuid4())
        _sessions[session_id] = SessionState(session_id, applicants)
        logger.info("BiasLens session created: %s (%d applicants)", session_id, len(applicants))
        return session_id

    def step(self, session_id: str) -> dict | None:
        """
        Process the next applicant in the session.
        Returns a SimulationStep dict or None if the session is complete.
        """
        state = _sessions.get(session_id)
        if not state:
            raise ValueError(f"Session '{session_id}' not found")

        applicant = state.next_applicant()
        if applicant is None:
            return None   # simulation complete

        model = get_model_service()
        result = model.predict(applicant)
        prob = result["hire_probability"]
        decision = result["decision"]

        state.record(applicant, decision, prob)
        hire_rates = state.running_hire_rates()
        fairness = state.fairness_score()

        alert = None
        if fairness < FAIRNESS_ALERT_THRESHOLD:
            worst_group = min(hire_rates, key=hire_rates.get)
            best_group  = max(hire_rates, key=hire_rates.get)
            ratio = hire_rates[worst_group] / hire_rates[best_group] if hire_rates[best_group] else 0
            alert = (
                f"⚠️ Fairness score dropped to {fairness:.0f}/100. "
                f"'{worst_group}' acceptance rate is {ratio:.1%} of '{best_group}'."
            )

        # Gemini commentary every N steps
        gemini_commentary = None
        if state.step % COMMENTARY_EVERY == 0 and len(state.window) >= 5:
            gemini = get_gemini()
            gemini_commentary = gemini.realtime_commentary(list(state.window))

        return {
            "step_number": state.step,
            "applicant_id": f"app_{state.step:04d}",
            "decision": decision,
            "hire_probability": round(prob, 4),
            "demographic": {
                "Gender": applicant.get("Gender"),
                "Age": applicant.get("Age"),
                "Department": applicant.get("Department"),
            },
            "running_fairness_score": fairness,
            "running_hire_rates": hire_rates,
            "alert": alert,
            "gemini_commentary": gemini_commentary,
        }

    def get_session_summary(self, session_id: str) -> dict:
        state = _sessions.get(session_id)
        if not state:
            raise ValueError(f"Session '{session_id}' not found")
        return {
            "session_id": session_id,
            "total_processed": state.step,
            "fairness_score": state.fairness_score(),
            "hire_rates": state.running_hire_rates(),
            "decisions": state.decisions[-50:],   # last 50 for the feed
        }

    def delete_session(self, session_id: str):
        _sessions.pop(session_id, None)


_biaslens = BiasLensService()


def get_biaslens() -> BiasLensService:
    return _biaslens
