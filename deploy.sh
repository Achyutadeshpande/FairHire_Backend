#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# deploy.sh  —  Build & deploy FairHire backend to Cloud Run
#
# Prerequisites:
#   gcloud CLI installed and authenticated
#   Docker installed
#   .env file populated with your values
#
# Usage:
#   chmod +x deploy.sh
#   ./deploy.sh
# ─────────────────────────────────────────────────────────────
set -euo pipefail

# ── Load env vars ─────────────────────────────────────────────
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

PROJECT=${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in .env}
REGION=${GCP_REGION:-us-central1}
SERVICE_NAME="fairhire-api"
IMAGE="gcr.io/${PROJECT}/${SERVICE_NAME}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  FairHire Backend — Cloud Run Deployment"
echo "  Project : ${PROJECT}"
echo "  Region  : ${REGION}"
echo "  Image   : ${IMAGE}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── Step 1: Ensure data & cache are ready ─────────────────────
if [ ! -f data/hiring_model.joblib ]; then
  echo "⚙️  Training model (first run) …"
  python scripts/train_model.py
fi

if [ ! -f whatif_cache/baseline.json ]; then
  echo "⚙️  Pre-computing What-If cache …"
  python scripts/precompute_whatif.py
fi

# ── Step 2: Build & push Docker image ─────────────────────────
echo ""
echo "🐳 Building Docker image …"
gcloud builds submit --tag "${IMAGE}" .

# ── Step 3: Deploy to Cloud Run ───────────────────────────────
echo ""
echo "🚀 Deploying to Cloud Run …"
gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE}" \
  --platform managed \
  --region "${REGION}" \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --min-instances 0 \
  --max-instances 10 \
  --set-env-vars "GCP_PROJECT_ID=${PROJECT},\
GCP_REGION=${REGION},\
GEMINI_API_KEY=${GEMINI_API_KEY:-},\
VERTEX_ENDPOINT_ID=${VERTEX_ENDPOINT_ID:-},\
BQ_DATASET=${BQ_DATASET:-fairhire},\
BQ_TABLE=${BQ_TABLE:-hr_data},\
CORS_ORIGINS=${CORS_ORIGINS:-*},\
DEMO_MODE=true"

# ── Done ──────────────────────────────────────────────────────
echo ""
echo "✅ Deployment complete!"
SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" \
  --platform managed --region "${REGION}" --format 'value(status.url)')
echo ""
echo "  🌐 Backend URL: ${SERVICE_URL}"
echo "  📄 Docs:        ${SERVICE_URL}/docs"
echo ""
echo "  Add to your frontend .env:"
echo "  VITE_API_BASE_URL=${SERVICE_URL}"
