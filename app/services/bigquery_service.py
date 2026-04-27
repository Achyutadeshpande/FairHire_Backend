"""
BigQueryService — runs SQL-based fairness queries against the HR dataset
stored in BigQuery.  Falls back to in-memory pandas when BQ is not
configured (for local dev).
"""

import os
import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

BQ_PROJECT  = os.getenv("GCP_PROJECT_ID", "")
BQ_DATASET  = os.getenv("BQ_DATASET", "fairhire")
BQ_TABLE    = os.getenv("BQ_TABLE", "hr_data")


class BigQueryService:
    def __init__(self):
        self._client = None
        self._local_df: pd.DataFrame | None = None
        self._use_local = True

    def _get_client(self):
        if self._client:
            return self._client
        if not BQ_PROJECT:
            return None
        try:
            from google.cloud import bigquery
            self._client = bigquery.Client(project=BQ_PROJECT)
            self._use_local = False
            logger.info("BigQuery client connected to project %s", BQ_PROJECT)
        except Exception as exc:
            logger.warning("BigQuery not available (%s) — using local fallback", exc)
        return self._client

    def set_local_df(self, df: pd.DataFrame):
        """Load a local DataFrame for fallback mode."""
        self._local_df = df.copy()

    # ── Public query methods ───────────────────────────────────

    def gender_hire_rates(self) -> dict:
        if self._use_local:
            return self._local_gender_hire_rates()
        sql = f"""
            SELECT Gender,
                   COUNTIF(prediction = 'hire') AS hired,
                   COUNT(*)                      AS total,
                   ROUND(COUNTIF(prediction = 'hire') / COUNT(*), 4) AS hire_rate
            FROM `{BQ_PROJECT}.{BQ_DATASET}.{BQ_TABLE}`
            GROUP BY Gender
        """
        return self._run_to_dict(sql, key_col="Gender", value_col="hire_rate")

    def age_group_hire_rates(self) -> dict:
        if self._use_local:
            return self._local_age_hire_rates()
        sql = f"""
            SELECT
                CASE
                    WHEN Age BETWEEN 18 AND 29 THEN '18-29'
                    WHEN Age BETWEEN 30 AND 39 THEN '30-39'
                    WHEN Age BETWEEN 40 AND 49 THEN '40-49'
                    ELSE '50+'
                END AS age_group,
                ROUND(COUNTIF(prediction = 'hire') / COUNT(*), 4) AS hire_rate
            FROM `{BQ_PROJECT}.{BQ_DATASET}.{BQ_TABLE}`
            GROUP BY age_group
        """
        return self._run_to_dict(sql, key_col="age_group", value_col="hire_rate")

    def department_gender_rates(self) -> dict:
        if self._use_local:
            return self._local_dept_gender_rates()
        sql = f"""
            SELECT Department, Gender,
                   ROUND(COUNTIF(prediction = 'hire') / COUNT(*), 4) AS hire_rate
            FROM `{BQ_PROJECT}.{BQ_DATASET}.{BQ_TABLE}`
            GROUP BY Department, Gender
        """
        rows = self._run_query(sql)
        result = {}
        for row in rows:
            dept = row["Department"]
            if dept not in result:
                result[dept] = {}
            result[dept][row["Gender"]] = row["hire_rate"]
        return result

    def full_metrics(self, prediction_df: pd.DataFrame | None = None) -> dict:
        """Aggregate all metrics into a single payload."""
        if prediction_df is not None:
            self.set_local_df(prediction_df)

        gender_rates = self.gender_hire_rates()
        age_rates    = self.age_group_hire_rates()
        dept_rates   = self.department_gender_rates()

        all_rates = list(gender_rates.values())
        di_ratio  = round(min(all_rates) / max(all_rates), 4) if len(all_rates) >= 2 and max(all_rates) > 0 else 1.0
        fairness  = round(min(100.0, di_ratio * 125), 1)

        return {
            "gender_hire_rates":        gender_rates,
            "age_group_hire_rates":     age_rates,
            "department_gender_rates":  dept_rates,
            "disparate_impact_ratio":   di_ratio,
            "overall_fairness_score":   fairness,
        }

    # ── BigQuery execution helpers ─────────────────────────────

    def _run_query(self, sql: str) -> list[dict]:
        client = self._get_client()
        if not client:
            return []
        rows = client.query(sql).result()
        return [dict(row) for row in rows]

    def _run_to_dict(self, sql: str, key_col: str, value_col: str) -> dict:
        rows = self._run_query(sql)
        return {r[key_col]: r[value_col] for r in rows}

    # ── Local pandas fallbacks ────────────────────────────────

    def _local_gender_hire_rates(self) -> dict:
        df = self._local_df
        if df is None or "Gender" not in df.columns:
            return {}
        col = "_hired" if "_hired" in df.columns else "Attrition"
        return (
            df.groupby("Gender")[col]
            .apply(lambda x: round(float(x.dropna().mean()), 4))
            .to_dict()
        )

    def _local_age_hire_rates(self) -> dict:
        df = self._local_df
        if df is None or "Age" not in df.columns:
            return {}
        col = "_hired" if "_hired" in df.columns else "Attrition"
        df = df.copy()
        df["_age_group"] = pd.cut(
            df["Age"], bins=[18, 30, 40, 50, 100], labels=["18-29", "30-39", "40-49", "50+"]
        )
        return (
            df.groupby("_age_group")[col]
            .apply(lambda x: round(float(x.dropna().mean()), 4))
            .to_dict()
        )

    def _local_dept_gender_rates(self) -> dict:
        df = self._local_df
        if df is None or "Department" not in df.columns:
            return {}
        col = "_hired" if "_hired" in df.columns else "Attrition"
        result = {}
        for dept, grp in df.groupby("Department"):
            result[dept] = (
                grp.groupby("Gender")[col]
                .apply(lambda x: round(float(x.dropna().mean()), 4))
                .to_dict()
            )
        return result


_bq = BigQueryService()


def get_bigquery() -> BigQueryService:
    return _bq
