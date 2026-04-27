"""GET /bias-metrics — aggregate bias statistics from BigQuery (or local fallback)."""

from fastapi import APIRouter, HTTPException
from app.services.bigquery_service import get_bigquery

router = APIRouter()


@router.get("")
async def bias_metrics():
    """
    Returns aggregate hiring fairness metrics:
    - hire rates by gender, age group, department+gender
    - disparate impact ratio
    - overall fairness score
    """
    try:
        return get_bigquery().full_metrics()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
