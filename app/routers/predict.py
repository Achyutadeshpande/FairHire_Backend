"""POST /predict — send an applicant profile to Vertex AI / local model."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import ApplicantProfile, PredictionResponse
from app.services.model_service import get_model_service

router = APIRouter()


@router.post("", response_model=PredictionResponse)
async def predict(applicant: ApplicantProfile):
    """
    Accepts a JSON applicant profile.
    Returns hire probability, binary decision, and confidence.
    """
    model = get_model_service()
    if not model.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first (scripts/train_model.py).",
        )
    try:
        result = model.predict(applicant.model_dump())
        return PredictionResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
