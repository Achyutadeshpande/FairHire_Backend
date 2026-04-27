# FairHire — Backend API

AI Hiring Bias Auditor + Real-Time Monitor  
**FastAPI · Cloud Run · Vertex AI · BigQuery · Gemini**

---

## Project Structure

```
fairhire-backend/
├── app/
│   ├── main.py                    # FastAPI app, CORS, router wiring
│   ├── models/
│   │   └── schemas.py             # Pydantic request/response models
│   ├── routers/
│   │   ├── analyze.py             # POST /analyze      — BiasChain 4-stage audit
│   │   ├── predict.py             # POST /predict      — single applicant prediction
│   │   ├── whatif.py              # GET  /whatif/{id}  — instant What-If results
│   │   ├── simulate.py            # POST /simulate/*   — BiasLens real-time sim
│   │   ├── explain.py             # POST /explain      — Gemini plain-English
│   │   ├── metrics.py             # GET  /bias-metrics — BigQuery aggregates
│   │   └── report.py              # GET  /report       — executive summary
│   └── services/
│       ├── model_service.py       # Loads sklearn model / calls Vertex AI
│       ├── biaschain_service.py   # 4-stage bias pipeline logic
│       ├── biaslens_service.py    # Real-time simulation state manager
│       ├── whatif_service.py      # Serves pre-computed JSON cache
│       ├── gemini_service.py      # Gemini API wrapper
│       └── bigquery_service.py    # BigQuery + local pandas fallback
├── scripts/
│   ├── train_model.py             # Train + export model (+ optional Vertex AI upload)
│   └── precompute_whatif.py       # Pre-compute all 15 What-If combinations
├── data/                          # Auto-created: CSV, model.joblib, encoder.joblib
├── whatif_cache/                  # Auto-created: 15 JSON files
├── Dockerfile                     # Cloud Run container
├── deploy.sh                      # One-command deploy script
├── requirements.txt
└── .env.example
```

---

## Quick Start (Local Dev)

### 1. Clone & install

```bash
git clone <your-repo>
cd fairhire-backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — at minimum set GEMINI_API_KEY
```

### 3. Train the model (downloads IBM HR dataset automatically)

```bash
python scripts/train_model.py
```

This creates:
- `data/ibm_hr_demo.csv`
- `data/hiring_model.joblib`
- `data/encoder.joblib`
- `data/model_meta.json`

### 4. Pre-compute What-If cache (~5 min locally)

```bash
python scripts/precompute_whatif.py
```

Creates `whatif_cache/baseline.json` through `whatif_cache/no_gender_age_zipcode_maritalstatus.json`

### 5. Run the API

```bash
uvicorn app.main:app --reload --port 8080
```

Open **http://localhost:8080/docs** — interactive Swagger UI for all endpoints.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/analyze` | Upload CSV → full BiasChain 4-stage audit |
| `POST` | `/predict` | Single applicant JSON → hire probability |
| `GET`  | `/whatif/{combination}` | Instant What-If result (pre-computed) |
| `GET`  | `/whatif/combinations` | List all valid combination keys |
| `POST` | `/simulate/start` | Start BiasLens session → session_id |
| `POST` | `/simulate/step` | Process next applicant → fairness metrics |
| `GET`  | `/simulate/summary/{id}` | Full session summary |
| `POST` | `/explain` | Send context → Gemini plain-English explanation |
| `GET`  | `/bias-metrics` | BigQuery aggregate bias statistics |
| `GET`  | `/report?analysis_id=` | Gemini executive report |
| `GET`  | `/health` | Health check |

### Example: BiasChain audit (demo mode)

```bash
curl -X POST http://localhost:8080/analyze
# No file = uses bundled IBM HR demo dataset
```

### Example: What-If

```bash
# See baseline
curl http://localhost:8080/whatif/baseline

# Remove gender
curl http://localhost:8080/whatif/no_gender

# Remove gender + age together
curl http://localhost:8080/whatif/no_gender_age
```

### Example: BiasLens simulation

```bash
# Start session
SESSION=$(curl -s -X POST http://localhost:8080/simulate/start \
  -H "Content-Type: application/json" | jq -r .session_id)

# Step through applicants
curl -s -X POST http://localhost:8080/simulate/step \
  -H "Content-Type: application/json" \
  -d "{\"session_id\": \"$SESSION\"}"
```

---

## Deploy to Cloud Run

### Prerequisites

- GCP project with billing enabled
- `gcloud` CLI authenticated: `gcloud auth login`
- APIs enabled: Cloud Run, Cloud Build, Vertex AI, BigQuery, Firestore

```bash
# Enable required APIs
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  aiplatform.googleapis.com \
  bigquery.googleapis.com \
  firestore.googleapis.com
```

### One-command deploy

```bash
chmod +x deploy.sh
./deploy.sh
```

The script:
1. Trains model if not already done
2. Pre-computes What-If cache if not already done
3. Builds Docker image via Cloud Build
4. Deploys to Cloud Run
5. Prints the live backend URL

### Deploy with Vertex AI (production)

```bash
python scripts/train_model.py --upload-vertex
# Prints VERTEX_ENDPOINT_ID — add to .env
./deploy.sh
```

---

## Google Cloud Setup (Step by Step)

### 1. Create GCP Project

```bash
gcloud projects create fairhire-2026 --name="FairHire"
gcloud config set project fairhire-2026
```

### 2. Create service account

```bash
gcloud iam service-accounts create fairhire-sa \
  --display-name="FairHire Service Account"

# Grant necessary roles
for ROLE in \
  roles/aiplatform.user \
  roles/bigquery.dataEditor \
  roles/datastore.user \
  roles/storage.objectAdmin; do
  gcloud projects add-iam-policy-binding fairhire-2026 \
    --member="serviceAccount:fairhire-sa@fairhire-2026.iam.gserviceaccount.com" \
    --role="$ROLE"
done

# Download credentials
gcloud iam service-accounts keys create credentials.json \
  --iam-account=fairhire-sa@fairhire-2026.iam.gserviceaccount.com
```

### 3. Upload IBM HR data to BigQuery

```bash
bq mk fairhire
bq load --autodetect --source_format=CSV \
  fairhire.hr_data data/ibm_hr_demo.csv
```

### 4. Get Gemini API key

1. Go to https://aistudio.google.com/
2. Click **Get API Key**
3. Add to `.env`: `GEMINI_API_KEY=your-key`

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | Yes | From Google AI Studio |
| `GCP_PROJECT_ID` | For cloud features | Your GCP project ID |
| `GCP_REGION` | No (default: us-central1) | Cloud Run / Vertex region |
| `VERTEX_ENDPOINT_ID` | No | Vertex AI endpoint (uses local model if absent) |
| `BQ_DATASET` | No (default: fairhire) | BigQuery dataset name |
| `BQ_TABLE` | No (default: hr_data) | BigQuery table name |
| `CORS_ORIGINS` | Yes | Frontend URL(s), comma-separated |
| `DEMO_MODE` | No (default: true) | Allow /analyze without upload |

---

## Architecture

```
Frontend (React + Firebase Hosting)
         │
         │  REST API calls
         ▼
Backend (FastAPI on Cloud Run)
    ├── /analyze    → BiasChainService → [local model / Vertex AI] + Gemini
    ├── /whatif/*   → WhatIfService   → pre-computed JSON cache (instant)
    ├── /simulate/* → BiasLensService → [local model / Vertex AI] + Gemini
    ├── /predict    → ModelService    → [local model / Vertex AI]
    ├── /bias-metrics → BigQueryService → BigQuery SQL / pandas fallback
    └── /explain    → GeminiService   → Gemini 1.5 Flash
```

---

## Evaluation Criteria Coverage

| Criteria | How this backend covers it |
|----------|---------------------------|
| **Technical Merit (40%)** | Real sklearn on Vertex AI, Cloud Run, BigQuery SQL, Gemini integration, counterfactual matched-pair testing |
| **Alignment with Cause (25%)** | 4-stage pipeline catches bias at data, feature, model, and outcome level |
| **Innovation (25%)** | Pre-computed What-If (instant UX), counterfactual testing, proxy detection via correlation + chi-squared |
| **User Experience (10%)** | Demo mode, /docs Swagger, plain English Gemini explanations |
