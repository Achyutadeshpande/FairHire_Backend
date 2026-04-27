"""POST /explain — send arbitrary bias context to Gemini for plain-English explanation."""

from fastapi import APIRouter, HTTPException
from app.models.schemas import ExplainRequest
from app.services.gemini_service import get_gemini

router = APIRouter()


@router.post("")
async def explain(request: ExplainRequest):
    gemini = get_gemini()
    try:
        text = gemini._call(request.context, request.audience)
        return {"explanation": text}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
