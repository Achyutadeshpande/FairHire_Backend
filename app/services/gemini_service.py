"""
GeminiService — wraps the Gemini API (via google-generativeai) to produce
plain-English bias explanations and fix suggestions.
"""

import os
import json
import logging

from google import genai

logger = logging.getLogger(__name__)

_SYSTEM_HR = """You are FairHire's bias analyst. You translate technical hiring bias
findings into clear, actionable language for HR managers who are NOT data scientists.
- Be direct and specific (mention exact numbers from the findings).
- Avoid jargon; if you must use a technical term, define it in one sentence.
- Always end with 1-3 concrete, practical recommendations.
- Keep responses under 150 words."""

_SYSTEM_TECH = """You are FairHire's bias analyst. You explain hiring bias findings
to data scientists and ML engineers.
- Be precise; include statistical context.
- Reference specific metrics (disparate impact ratio, demographic parity, etc.).
- Suggest algorithmic and data-level fixes.
- Keep responses under 200 words."""


class GeminiService:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY not set — Gemini explanations will be mocked")
            self._mock = True
            return
        self.client = genai.Client(api_key=api_key)
        self._mock = False

    # ── Public methods ────────────────────────────────────────

    def explain_stage(self, stage_name: str, findings: dict, audience: str = "hr") -> str:
        prompt = (
            f"Stage: {stage_name}\n"
            f"Findings (JSON):\n{json.dumps(findings, indent=2)}\n\n"
            "Explain what these findings mean and how to fix them."
        )
        return self._call(prompt, audience)

    def explain_whatif(self, removed: list[str], before: float, after: float, metrics: dict) -> str:
        prompt = (
            f"The user removed these features from the hiring model: {', '.join(removed)}.\n"
            f"Overall bias score changed from {before:.1f} to {after:.1f} (0=very biased, 100=fair).\n"
            f"Detailed metrics: {json.dumps(metrics, indent=2)}\n\n"
            "Explain WHY removing these features changed bias and whether this is a good trade-off."
        )
        return self._call(prompt, "hr")

    def realtime_commentary(self, window: list[dict]) -> str:
        """Summarise the last N decisions for BiasLens commentary."""
        prompt = (
            f"Here are the last {len(window)} hiring decisions:\n"
            f"{json.dumps(window, indent=2)}\n\n"
            "Write a 2-sentence real-time bias alert for the HR dashboard. "
            "Highlight the most concerning pattern."
        )
        return self._call(prompt, "hr")

    def full_report_summary(self, analysis: dict) -> str:
        prompt = (
            f"Full bias audit results:\n{json.dumps(analysis, indent=2)}\n\n"
            "Write an executive summary (max 250 words) suitable for a board-level report. "
            "State the overall risk level (Low/Medium/High/Critical), the top 3 findings, "
            "and the top 3 recommended actions."
        )
        return self._call(prompt, "hr")

    # ── Internal ──────────────────────────────────────────────

    def _call(self, user_prompt: str, audience: str) -> str:
        if self._mock:
            return (
                "[Gemini mock] API key not configured. "
                "Set GEMINI_API_KEY in .env to enable real explanations."
            )
        system = _SYSTEM_HR if audience == "hr" else _SYSTEM_TECH
        try:
            response = self.client.models.generate_content(
            model="gemini-2.0-flash",
             contents=f"{system}\n\n{user_prompt}",
)
            return response.text.strip()
        except Exception as exc:
            logger.error("Gemini API error: %s", exc)
            return f"[Gemini error: {exc}]"


# Singleton
_gemini = GeminiService()


def get_gemini() -> GeminiService:
    return _gemini
