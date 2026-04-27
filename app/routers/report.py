"""GET /report — generate a full bias audit report from a stored analysis."""

from fastapi import APIRouter, HTTPException, Query
from app.services.gemini_service import get_gemini

router = APIRouter()


@router.get("")
async def generate_report(analysis_id: str = Query(...)):
    """
    Retrieves a previously run analysis from Firestore (by analysis_id)
    and generates a board-level executive summary via Gemini.
    
    For demo mode, accepts analysis JSON directly in the query string.
    """
    # In production: fetch analysis from Firestore by analysis_id
    # Here we return a placeholder indicating the report endpoint is live
    gemini = get_gemini()
    placeholder = {
        "analysis_id": analysis_id,
        "message": (
            "Pass the analysis JSON from POST /analyze to this endpoint to generate "
            "a Gemini-powered executive report. In production, results are fetched "
            "from Firestore by analysis_id."
        ),
    }
    return placeholder
