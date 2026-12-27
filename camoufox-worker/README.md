# ScoutSearch Camoufox Full-Browser Worker

Optional companion microservice that gives ScoutSearch full headless Firefox (Camoufox) JavaScript rendering for heavy client-side SPAs, while keeping the main ScoutSearch Cloud Run Starter Tier service ultra-light (`~29 MB`, `512 MiB` RAM, `\$0.00`).

## Local Docker Quickstart

```bash
cd camoufox-worker
CAMOUFOX_WORKER_KEY="change-me-strong-secret" docker compose up --build
```

Verify health:

```bash
curl http://localhost:8081/health
```

## Deploy to Google Cloud Run (2 GiB RAM / 2 vCPU)

> Requires a billing-enabled GCP project (custom Docker builds are not supported on `--no-build` Starter Tier).

```bash
gcloud run deploy scoutsearch-camoufox \
  --source ./camoufox-worker \
  --region asia-southeast1 \
  --memory 2Gi \
  --cpu 2 \
  --concurrency 2 \
  --timeout 60 \
  --set-env-vars "CAMOUFOX_WORKER_KEY=your-shared-secret,MAX_CONCURRENT_TABS=2" \
  --allow-unauthenticated
```

Then connect your main ScoutSearch service:

```bash
gcloud run services update scoutsearch \
  --region asia-southeast1 \
  --update-env-vars "CAMOUFOX_WORKER_URL=https://<worker-url>,CAMOUFOX_WORKER_KEY=your-shared-secret"
```

Once connected, `mode="camoufox"` on `/api/extract`, `/api/crawl`, and `/api/search` automatically switches from `spa-hydration-fallback` to `camoufox-remote-worker`.
