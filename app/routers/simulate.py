"""
/simulate — BiasLens real-time hiring simulation.

POST /simulate/start   → create a session, return session_id
POST /simulate/step    → advance one step, return SimulationStep
GET  /simulate/summary → get full session summary
DELETE /simulate/{id}  → clean up session
"""

import io
import os
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Body

from app.services.biaslens_service import get_biaslens

router = APIRouter()

DEMO_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "ibm_hr_demo.csv"


@router.post("/start")
async def start_simulation(dataset_b64: str = Body(default=None, embed=True)):
    """
    Start a new BiasLens simulation session.
    Optionally accepts a base64-encoded CSV; falls back to demo dataset.
    Returns: { session_id, total_applicants }
    """
    if dataset_b64:
        import base64, io
        raw = base64.b64decode(dataset_b64)
        df = pd.read_csv(io.BytesIO(raw))
    elif DEMO_DATA_PATH.exists():
        df = pd.read_csv(DEMO_DATA_PATH)
    else:
        raise HTTPException(
            status_code=404,
            detail="No dataset provided and demo data not found.",
        )

    biaslens = get_biaslens()
    session_id = biaslens.create_session(df)
    return {"session_id": session_id, "total_applicants": len(df)}


@router.post("/step")
async def simulation_step(session_id: str = Body(..., embed=True)):
    """
    Process the next applicant in the session.
    Returns a SimulationStep dict, or { "complete": true } when done.
    """
    biaslens = get_biaslens()
    try:
        step = biaslens.step(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    if step is None:
        return {"complete": True, "session_id": session_id}
    return step


@router.get("/summary/{session_id}")
async def session_summary(session_id: str):
    """Return aggregated fairness metrics for the session so far."""
    biaslens = get_biaslens()
    try:
        return biaslens.get_session_summary(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/{session_id}")
async def delete_session(session_id: str):
    get_biaslens().delete_session(session_id)
    return {"deleted": session_id}
