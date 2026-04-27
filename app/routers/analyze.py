"""POST /analyze — run the full BiasChain 4-stage audit on an uploaded dataset."""

import io
import os
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, UploadFile, HTTPException

from app.services.biaschain_service import BiasChainService
from app.services.bigquery_service import get_bigquery

router = APIRouter()
_chain = BiasChainService()

DEMO_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "ibm_hr_demo.csv"


@router.post("")
async def analyze(file: UploadFile = File(default=None)):
    """
    Accepts a CSV file upload.
    If no file is provided, falls back to the bundled IBM HR demo dataset.
    Returns a full BiasChain analysis with 4 stage results + Gemini summary.
    """
    demo_mode = os.getenv("DEMO_MODE", "true").lower() == "true"

    if file is None:
        # ── Demo mode ─────────────────────────────────────────
        if not DEMO_DATA_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Demo dataset not found. Run scripts/download_demo_data.py first.",
            )
        df = pd.read_csv(DEMO_DATA_PATH)
    else:
        # ── User upload ───────────────────────────────────────
        contents = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(contents))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Dataset is empty.")

    # Pass to BigQuery service for aggregate caching (local fallback if BQ not set up)
    bq = get_bigquery()
    bq.set_local_df(df)

    result = _chain.run(df)
    return result
