"""GET /whatif/{combination} — return pre-computed What-If results instantly."""

from fastapi import APIRouter, HTTPException, Query

from app.services.whatif_service import get_whatif

router = APIRouter()


@router.get("/combinations")
async def list_combinations():
    """List all valid feature combination keys."""
    return {"combinations": get_whatif().list_combinations()}


@router.get("/{combination}")
async def get_whatif_result(
    combination: str,
    explain: bool = Query(default=True, description="Include Gemini explanation"),
):
    """
    Returns pre-computed bias metrics for the given feature combination.
    combination examples: 'baseline', 'no_gender', 'no_gender_age'
    Instant response — all data is pre-computed at deploy time.
    """
    try:
        return get_whatif().get(combination, explain=explain)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
