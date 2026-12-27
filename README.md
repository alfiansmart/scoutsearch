# ScoutSearch v7.0 — Free Self-Hosted AI Web Search, Streaming Deep Research & CSV Websets

**ScoutSearch** is a `$0.00` self-hosted, drop-in **Tavily, Exa & Firecrawl** alternative built on **CPython + a compiled C99 core (`_scoutcore.abi3.so`)** and **Google C++ PDFium (`pypdfium2`)**, running live on Google Cloud Run Starter Tier.

Live instance: https://scoutsearch-738759235527.asia-southeast1.run.app

## What's Inside v7.0

- **Perplexity-Grade UX & Conversational Threads** — XSS-safe rich rendered Markdown (`MarkdownView.jsx` with formatted tables, code copy buttons, and clickable `[1]` citation pills that scroll & highlight verified sources), multi-turn **Follow-Up Threads** (`history` context + 3 auto-suggested follow-ups on Search & Deep Research), **Dark/Light theme toggle**, and keyboard shortcuts (`/` to search, `Esc` to close overlays).
- **Google-Grade Operators & Live Autocomplete (`/api/suggest`, `/search`)** — sub-millisecond cached live autocomplete (`Google Suggest` + `Wikipedia OpenSearch`) and native C99 search operators (`site:`, `-site:`, `filetype:pdf`, `"exact phrase"`, `-exclude`).
- **Faster Cold Quorum, Adaptive Circuit Breakers & C99 Semantic Reranking** — adaptive per-engine circuit breakers (`pyapp/circuit.py`) automatically back off rate-limited/failing engines, soft-deadline basic search quorum (`1.15s`), **C99 512-dim Zero-Cost Subword & Bilingual Semantic Hash Reranker** (`_scoutcore.semantic_hash_rerank`), and **C99 Float32 Vector Cosine Reranker** (`_scoutcore.rerank_embeddings`).
- **Exa Websets-Style Batch Research & CSV Tables (`/batch`, `/api/batch`)** — discover distinct websites for any topic (or pass URLs) and extract JSON Schema columns into a downloadable RFC-4180 CSV & JSON comparison table, or run up to 8 search queries in parallel, plus 9th MCP tool `scout_batch_extract`.
- **Live Engine Telemetry & Rate-Limit Protection (`/api/telemetry`)** — token-bucket rate limiting (`120 req/min` IP / `300 req/min` API key, `X-RateLimit-*` headers) and a live engine health + p50/p95 latency + circuit-breaker dashboard.
- **29-Engine Parallel Search, C99 SimHash Clustering & Live Instant Cards** — Okapi BM25F + bigram proximity + fuzzy 3-gram + phonetic typo + EN↔ID cross-lingual boost + 64-bit SimHash clustering (*"Also covered by..."*); dedicated `All` / `Images` / `Videos` / `News` tabs; Live 5-Day Weather, Dictionary & Translate, Yahoo Finance quotes, FX converter, Wikipedia Knowledge Panel, and 0 ms Calculator.
- **100% C/C++ + CPython PDF-to-Markdown & Deep SPA Hydration v2** — Google Chrome's C++ PDFium (`pypdfium2`) + compiled C99 2-column & table layout reconstruction (zero Rust, zero AGPL), plus built-in Deep SPA Hydration v2 and optional remote Camoufox worker (`camoufox-worker/`).
- **Zero-Dependency Python & TypeScript SDKs + 9-Tool MCP Server (`/api/mcp`)** — `sdk/scoutsearch_client.py` (`pyproject.toml`), `sdk/scoutsearch.ts`, and drop-in `tavily-python` / LangChain compatibility.

## Drop-In Compatibility

### 1. Official `tavily-python` SDK

```python
from tavily import TavilyClient

client = TavilyClient(
    api_key="sk_scout_free",  # optional (or create a tracked key for 300 req/min)
    api_base_url="https://scoutsearch-738759235527.asia-southeast1.run.app",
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

scout = ScoutSearchClient("https://scoutsearch-738759235527.asia-southeast1.run.app")

# Live autocomplete
print(scout.suggest("djarum", country="id")["suggestions"])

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

const scout = new ScoutSearchClient("https://scoutsearch-738759235527.asia-southeast1.run.app");
const res = await scout.search("NVDA stock price", { include_answer: true });
console.log(res.instant_card, res.suggested_followups);
```

## Build & Run Locally

```bash
# 1. Compile the native C99 extension (_scoutcore.abi3.so)
PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))")
gcc -O3 -std=c99 -shared -fPIC -Wall -Wextra -Werror -I"$PY_INC" csrc/scoutcore.c -o _scoutcore.abi3.so -lm

# 2. Build the React frontend (code-split vendor chunks)
npm ci && npm run build

# 3. Run unit tests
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
