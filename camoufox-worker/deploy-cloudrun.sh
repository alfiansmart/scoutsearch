#!/usr/bin/env bash
# One-command deploy of ScoutSearch Camoufox Full-Browser Worker to a standard (billed/BYOP)
# Google Cloud Run project, then automatically wires CAMOUFOX_WORKER_URL into ScoutSearch.
# Note: Requires a billed GCP project (custom Dockerfile builds + 2 GiB RAM are unavailable on Starter Tier).
set -euo pipefail

PROJECT_ID="${1:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${2:-asia-southeast1}"
MAIN_SERVICE="${3:-scoutsearch}"
WORKER_SERVICE="${4:-scoutsearch-camoufox}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Usage: $0 <GCP_PROJECT_ID> [REGION] [MAIN_SERVICE] [WORKER_SERVICE]"
  exit 1
fi

echo "==> Deploying ${WORKER_SERVICE} (2 GiB RAM, 2 vCPU, scale-to-zero) to ${PROJECT_ID} (${REGION})..."
gcloud run deploy "${WORKER_SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --source="$(dirname "$0")" \
  --memory=2Gi \
  --cpu=2 \
  --concurrency=2 \
  --min-instances=0 \
  --max-instances=2 \
  --timeout=60 \
  --allow-unauthenticated \
  --quiet

WORKER_URL=$(gcloud run services describe "${WORKER_SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format="value(status.url)" \
  --quiet)

echo "==> Worker live at: ${WORKER_URL}"
echo "==> Wiring CAMOUFOX_WORKER_URL into ${MAIN_SERVICE}..."
gcloud run services update "${MAIN_SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --update-env-vars="CAMOUFOX_WORKER_URL=${WORKER_URL}" \
  --quiet

echo "==> Done! Verify at ${WORKER_URL}/health and ${MAIN_SERVICE} /api/camoufox/status"
