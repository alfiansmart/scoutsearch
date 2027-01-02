# ScoutSearch v7.1 — Free Self-Hosted AI Web Search, TikTok & Instagram Scraper, Deep Research & CSV Websets

**ScoutSearch** is a `$0.00` self-hosted, drop-in **Tavily, Exa & Firecrawl** alternative built on **CPython + a compiled C99 core (`_scoutcore.abi3.so`)** and **Google C++ PDFium (`pypdfium2`)**, running live on Google Cloud Run Starter Tier.

Live instance: https://scoutsearch.cloud.run (default `.run.app`: https://scoutsearch-738759235527.asia-southeast1.run.app)

## What's Inside v7.1

- **Free Public TikTok & Instagram Scraper + Discovery (`/social`, `/api/social`, `/extract`, `topic="social"`)** — zero paid APIs and zero login/CAPTCHA bypass:
  - **TikTok** (`@user/video/...`, `vm.tiktok.com/...`, `@username`): parses public SSR `__UNIVERSAL_DATA_FOR_REHYDRATION__` JSON + official public oEmbed (`https://www.tiktok.com/oembed`) for captions, exact views/likes/comments/shares/saves, followers, bio, hashtags, audio, cover thumbnail, and inline player embed.
  - **Instagram** (`/p/...`, `/reel/...`, `/<username>/`): fuses Instagram's public `/embed/captioned/` widget + public permalink metadata for verified badge, author followers/posts, exact like counts, clean captions (login banner stripped), HD `og:image`, and respectful public-index fallback for login-gated profiles.
  - Works seamlessly inside **Extract & PDF**, **Batch & CSV Websets** (export TikTok/IG metrics straight to CSV!), **Web Search** (`Social (TT/IG)` topic & inline Videos player), and the 10th MCP tool `scout_social_scrape`.
- **Perplexity-Grade UX & Conversational Threads** — XSS-safe rich rendered Markdown (`MarkdownView.jsx` with formatted tables, code copy buttons, and clickable `[1]` citation pills), multi-turn **Follow-Up Threads** (`history` context + 3 auto-suggested follow-ups on Search & Deep Research), **Dark/Light theme toggle**, and keyboard shortcuts (`/` to search, `Esc` to close overlays).
- **Google-Grade Operators & Live Autocomplete (`/api/suggest`, `/search`)** — sub-millisecond cached live autocomplete (`Google Suggest` + `Wikipedia OpenSearch`) and native C99 search operators (`site:`, `-site:`, `filetype:pdf`, `"exact phrase"`, `-exclude`).
- **Faster Cold Quorum, Adaptive Circuit Breakers & C99 Semantic Reranking** — adaptive per-engine circuit breakers (`pyapp/circuit.py`) automatically back off rate-limited/failing engines, soft-deadline basic search quorum (`1.15s`), **C99 512-dim Zero-Cost Subword & Bilingual Semantic Hash Reranker** (`_scoutcore.semantic_hash_rerank`), and **C99 Float32 Vector Cosine Reranker** (`_scoutcore.rerank_embeddings`).
- **Exa Websets-Style Batch Research & CSV Tables (`/batch`, `/api/batch`)** — discover distinct websites for any topic (or pass URLs, including TikTok & Instagram links) and extract JSON Schema columns into a downloadable RFC-4180 CSV & JSON comparison table.
- **Live Engine Telemetry & Rate-Limit Protection (`/api/telemetry`)** — token-bucket rate limiting (`120 req/min` IP / `300 req/min` API key, `X-RateLimit-*` headers) and a live engine health + p50/p95 latency + circuit-breaker dashboard.
- **31-Engine Parallel Search, C99 SimHash Clustering & Live Instant Cards** — Okapi BM25F + bigram proximity + fuzzy 3-gram + phonetic typo + EN↔ID cross-lingual boost + 64-bit SimHash clustering; dedicated `All` / `Images` / `Videos` / `News` tabs; Live 5-Day Weather, Dictionary & Translate, Yahoo Finance quotes, FX converter, Wikipedia Knowledge Panel, and 0 ms Calculator.
- **100% C/C++ + CPython PDF-to-Markdown & Structured Table Engine v2 (`pypdfium2+scoutcore-c99-v2`)** — Google Chrome's C++ PDFium (`pypdfium2`) + compiled C99 v2 table & layout structurer (zero-duplication word geometry, drawn vector rule reading, up to 24 columns, spanner headers, side-by-side & stacked table splits, 2-column XY-cut, Markdown + structured JSON `tables` + one-click CSV/JSON export; zero Rust, zero AGPL), plus built-in Deep SPA Hydration v2 and optional remote Camoufox worker (`camoufox-worker/`).
- **Zero-Dependency Python & TypeScript SDKs + 10-Tool MCP Server (`/api/mcp`)** — `sdk/scoutsearch_client.py` (`pyproject.toml`), `sdk/scoutsearch.ts`, and drop-in `tavily-python` / LangChain compatibility.

## Drop-In Compatibility

### 1. Official `tavily-python` SDK

```python
from tavily import TavilyClient

client = TavilyClient(
    api_key="sk_scout_free",  # optional (or create a tracked key for 300 req/min)
    api_base_url="https://scoutsearch.cloud.run",
)

res = client.search(
    'site:arxiv.org filetype:pdf "attention"',
    search_depth="basic",
    include_answer=True,
)
print(res["results"][0]["title"], res["results"][0]["url"])
```

### 2. Zero-Dependency Python SDK (`sdk/scoutsearch_client.py`)

```python
from sdk.scoutsearch_client import ScoutSearchClient

scout = ScoutSearchClient("https://scoutsearch.cloud.run")

# Free TikTok & Instagram public scraping (captions, views, likes, followers, hashtags)
social = scout.social(
    urls=[
        "https://www.tiktok.com/@tiktok/video/7106594312292453675",
        "https://www.instagram.com/p/DLNsnpUTdVS/",
    ]
)
for item in social["results"]:
    print(item["social_platform"], item["social_data"])

# Exa Websets-style multi-site table extraction + CSV export
webset = scout.batch(
    query="open source vector databases",
    schema={"name": "string", "summary": "string", "publisher": "string"},
    limit=5,
)
print(webset["csv"])

# Perplexity-style SSE streaming Deep Research with follow-up history
for event, data in scout.research_stream(
    "compare their latency",
    history=["FastAPI vs Flask performance 2026"],
):
    if event == "chunk":
        print(data["delta"], end="", flush=True)
```

### 3. Zero-Dependency TypeScript / ESM SDK (`sdk/scoutsearch.ts`)

```ts
import { ScoutSearchClient } from "./sdk/scoutsearch";

const scout = new ScoutSearchClient("https://scoutsearch.cloud.run");
const res = await scout.social({ urls: ["https://www.tiktok.com/@tiktok/video/7106594312292453675"] });
console.log(res);
```

## Tutorial: Free TikTok & Instagram Scraping & Discovery (`$0.00`, No Account Required)

You do **not** need a TikTok or Instagram login to extract public posts, reels, or profiles. ScoutSearch strictly respects login walls, private accounts, and anti-bot checks.

### A. In the Web App (Phone or Desktop)
Open **https://scoutsearch.cloud.run**:

1. **Search TikTok & Instagram by keyword:**
   - Open **Web Search** → select the **Social (TT/IG)** topic pill.
   - Search any topic (e.g., `Djarum 76 aksara tiktok` or `Djarum 76 aksara instagram`).
   - Top results render rich social cards directly in search with captions, metrics, hashtags, and an **Open Embed Player** button.
   - Tap **Extract** on any card to inspect its full details and structured JSON.
2. **Extract a specific TikTok or Instagram URL:**
   - Open the **Extract & PDF** tab.
   - Tap a quick preset (**TikTok Profile**, **TikTok Video**, **Instagram Post**, **Instagram Reel**) or paste any public URL:
     - Active public TikTok profiles (e.g. `https://www.tiktok.com/@tiktok`, `https://www.tiktok.com/@djarum76its`) return **Followers, Following, Total Likes, Videos, Bio, Verified badge, Avatar, and Public Posts & Videos** (with cover thumbnails, captions, inline **Play** embed player, and one-click **Extract**).
     - Public Instagram posts & Reels (e.g. `https://www.instagram.com/p/DLNsnpUTdVS/`, `https://www.instagram.com/reel/DhB4zieoxVI/`) return **Likes, Comments, Author Followers/Posts, Verified badge, Clean Caption, Music, Hashtags, HD `og:image`, and Embed Player**.
   - Optional: enable **JSON Schema Extract (`$0`)** → pick **Social Metrics (TT/IG)** to map the metrics deterministically into JSON.
3. **Export multiple TikTok & Instagram links to CSV:**
   - Open the **Batch & CSV** tab → tap **TikTok & IG Batch** (or switch to **Extract Specific URLs** and paste up to 8 links, one per line) → click **Extract URL Table** → download RFC-4180 CSV.

### B. Via REST API (`curl`) & MCP
```bash
# 1. Extract public TikTok & Instagram URLs directly
curl -s -X POST "https://scoutsearch.cloud.run/social" \
  -H "Content-Type: application/json" \
  -d '{"urls":["https://www.tiktok.com/@tiktok","https://www.instagram.com/reel/DhB4zieoxVI/"]}'

# 2. Discover & auto-enrich public TikTok/Instagram posts by keyword
curl -s -X POST "https://scoutsearch.cloud.run/social" \
  -H "Content-Type: application/json" \
  -d '{"query":"Djarum 76 aksara","platform":"all","limit":5,"enrich":true}'
```
For AI agents (Cursor, Claude Desktop, Windsurf, etc.), connect the HTTP MCP server at `https://scoutsearch.cloud.run/api/mcp` and call the **`scout_social_scrape`** tool.

### C. Notes on Cloud IP Limits & Account Statuses
- **Deleted / Private TikTok accounts:** ScoutSearch surfaces TikTok's official status codes (`10221` suspended/deleted account, `10222` private account, `10204` deleted video) cleanly and demotes unavailable accounts in search results.
- **Instagram profiles (`/<username>/`):** Anonymous direct profile browsing is redirected by Instagram to `/accounts/login/`, which ScoutSearch respects without bypassing login (falling back to publicly indexed metadata when available). Paste a public `/p/...` or `/reel/...` URL for full post/reel metrics.
- **Individual TikTok `/video/...` counters:** Active TikTok profiles and Instagram posts/Reels return full counters directly from Cloud Run. On individual TikTok `/video/...` URLs, TikTok's datacenter edge sometimes serves an oEmbed-only shell (playable embed + `@handle` + indexed title/likes, without raw `playCount`/`shareCount`). To get full `views`/`likes`/`comments`/`shares`/`saves` on every individual TikTok video URL from your own IP, use the optional Camoufox worker below.

### D. Optional: Run `camoufox-worker` on Your Own PC or VPS (`$0`)
Running the bundled headless Firefox Camoufox worker on your own machine/VPS gives you full JS SPA rendering and non-datacenter extraction for individual TikTok videos:

```bash
# 1. Clone the repo and install worker dependencies
git clone https://github.com/alfiansmart/scoutsearch.git
cd scoutsearch/camoufox-worker
pip install -r requirements.txt
python -m camoufox fetch

# 2. (Optional) Protect your worker with a shared secret key
export CAMOUFOX_WORKER_KEY="my-secret-worker-key"

# 3. Start the Camoufox worker on port 8081
uvicorn server:app --host 0.0.0.0 --port 8081
```
*(Or run with Docker: `docker build -t scoutsearch-camoufox . && docker run -p 8081:8081 -e CAMOUFOX_WORKER_KEY=my-secret-worker-key scoutsearch-camoufox`)*

```bash
# 4. Expose port 8081 securely with a free Cloudflare Quick Tunnel
cloudflared tunnel --url http://localhost:8081
```

5. Copy the `https://*.trycloudflare.com` URL printed by `cloudflared`, open **https://scoutsearch.cloud.run** → **Extract & PDF** → select **Camoufox Mode** → click **Camoufox Worker URL**, paste the URL (and optional `X-Worker-Key`), click **Test Worker Health**, and extract! *(Your worker URL & key are sent per request and never stored on the server.)*

## Build & Run Locally

```bash
# 1. Compile the native C99 extension (_scoutcore.abi3.so)
PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))")
gcc -O3 -std=c99 -shared -fPIC -Wall -Wextra -Werror -I"$PY_INC" csrc/scoutcore.c -o _scoutcore.abi3.so -lm -ldl -lpthread

# 2. Build the React frontend (code-split vendor chunks)
npm ci && npm run build

# 3. Run unit tests (50 tests)
python3 -m unittest discover -s tests -v

# 4. Start the FastAPI server
uvicorn main:app --host 0.0.0.0 --port 8080
```

## Architecture

| Component | Technology | License |
| --- | --- | --- |
| Core IR, Semantic Hash, Operators, SimHash, PDF Layout & Synthesis | Compiled C99 (`csrc/scoutcore.c` → `_scoutcore.abi3.so`, GIL-released) | MIT |
| PDF Engine | Google C++ PDFium (`pypdfium2`) | BSD-3 / Apache-2.0 |
| API, Circuit Breaker, Batch Websets & Async Fan-out | Python 3.13, FastAPI, `httpx[http2]` | MIT / BSD |
| Frontend UI | React 19, Vite (manualChunks), XSS-safe `MarkdownView` | MIT |
| Cache & Auth | L1 LRU + L2 Firestore (`searchCache`), Firebase Auth | — |
| Optional Browser Worker | `camoufox-worker/` (Docker + Headless Firefox Camoufox) | MPL-2.0 / MIT |
