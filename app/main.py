"""
FairHire — AI Hiring Bias Auditor
Main FastAPI application entry point.
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from app.routers import analyze, predict, whatif, simulate, explain, metrics, report
from app.services.model_service import ModelService

# ── Shared state ─────────────────────────────────────────────
model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model on startup, release on shutdown."""
    model_service.load()
    yield
    model_service.unload()


# ── App ───────────────────────────────────────────────────────
app = FastAPI(
    title="FairHire API",
    description="AI Hiring Bias Auditor + Real-Time Monitor",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────
origins = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────
app.include_router(analyze.router,  prefix="/analyze",      tags=["BiasChain"])
app.include_router(predict.router,  prefix="/predict",      tags=["Vertex AI"])
app.include_router(whatif.router,   prefix="/whatif",       tags=["What-If"])
app.include_router(simulate.router, prefix="/simulate",     tags=["BiasLens"])
app.include_router(explain.router,  prefix="/explain",      tags=["Gemini"])
app.include_router(metrics.router,  prefix="/bias-metrics", tags=["BigQuery"])
app.include_router(report.router,   prefix="/report",       tags=["Report"])


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model_service.is_loaded}


# ── Dev server ────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8080, reload=True)
