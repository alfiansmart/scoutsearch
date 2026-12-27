# ScoutSearch v6.0 — Free Self-Hosted AI Web Search, Streaming Deep Research & Structured Extraction

**ScoutSearch** is a `$0.00` self-hosted, drop-in **Tavily, Exa & Firecrawl** alternative built on **CPython + a compiled C99 core (`_scoutcore.abi3.so`)** and **Google C++ PDFium (`pypdfium2`)**, running live on Google Cloud Run Starter Tier.

Live instance: https://scoutsearch-738759235527.asia-southeast1.run.app

## What's Inside v6.0

- **29-Engine Parallel Search + C99 SimHash & Cross-Lingual Reranker (`/search`, `/api/search`)** — native C99 Okapi BM25F + bigram proximity + fuzzy 3-gram + consonant-skeleton phonetic typo matching + EN↔ID cross-lingual boost + **64-bit SimHash near-duplicate clustering** (*"Also covered by..."*) + MMR diversity + Mini-Navboost domain learning.
- **Schema.org / JSON-LD Rich Snippets & Firecrawl-Style JSON Schema Extraction (`/extract`, `/api/extract`)** — zero-cost structured metadata (`Product` price/stock/rating, `Article`, `Recipe`, `Event`, `FAQPage`) plus deterministic `$0` JSON Schema extraction (`schema` parameter) with optional BYOK LLM refinement.
- **Perplexity-Style Streaming Deep Research (`/research/stream`, `/api/research/stream`)** — real-time Server-Sent Events streaming every step (`planning → searching → reading HTML/PDF sources → live cited Markdown report`), free via native C99 synthesis or optional BYOK LLM.
- **Google-Style Vertical Tabs & Live Instant Cards** — dedicated `All`, `Images` (with full Lightbox modal & decoy-blocked grounded gallery), `Videos` (with inline YouTube/Vimeo player), and `News` tabs; plus **Live 5-Day Weather** (Open-Meteo), **Dictionary & Translate** (EN/ID), Yahoo Finance stock/IDX/crypto quotes, real-time FX currency converter, Wikipedia Knowledge Panel, and local 0 ms Calculator / Unit Converter.
- **100% C/C++ + CPython PDF-to-Markdown Extractor** — Google Chrome's C++ PDFium (`pypdfium2`) + compiled C99 `_scoutcore.structure_pdf_page` (2-column XY-cut reading order, Markdown tables, headings, dehyphenation, scanned-PDF & encryption detection). Zero Rust, zero AGPL.
- **Camoufox Mode & Deep SPA Hydration v2 (`camoufox-worker/`)** — built-in zero-cost Deep SPA Hydration v2 (Next.js App Router RSC, `__NEXT_DATA__`, Nuxt 3, Remix, Apollo/Redux, JSON-LD) plus remote Camoufox full-browser worker connector (`/api/camoufox/test`, `camoufox-worker/deploy-cloudrun.sh`, `fly.toml`).
- **Site Map & Multi-Page Crawl (`/map`, `/crawl`) + 8-Tool MCP Server (`/api/mcp`)**.

## Drop-In Compatibility

### 1. Official `tavily-python` SDK

```python
from tavily import TavilyClient

client = TavilyClient(
    api_key="sk_scout_free",  # optional (or create a tracked key in the UI)
    api_base_url="https://scoutsearch-738759235527.asia-southeast1.run.app",
)

res = client.search(
    "NVIDIA stock price",
    search_depth="basic",
    include_answer=True,
    include_raw_content=True,
)
print(res["instant_card"])
print(res["results"][0]["title"], res["results"][0]["url"])
```

### 2. LangChain / CrewAI

```python
from langchain_tavily import TavilySearch

tool = TavilySearch(
    max_results=5,
    tavily_api_key="sk_scout_free",
    api_base_url="https://scoutsearch-738759235527.asia-southeast1.run.app",
)
docs = tool.invoke({"query": "FastAPI vs Flask 2026"})
```

### 3. Zero-Dependency ScoutSearch SDK (Streaming Deep Research, JSON Schema & PDF)

```python
from sdk.scoutsearch_client import ScoutSearchClient

scout = ScoutSearchClient("https://scoutsearch-738759235527.asia-southeast1.run.app")

# Streaming Deep Research (SSE, 100% free C99 or BYOK LLM)
for event, data in scout.research_stream("AI impact on Indonesian banking 2026", depth="standard"):
    if event == "stage":
        print(f"[{data['progress']}%] {data['message']}")
    elif event == "done":
        print(data["report"])

# Firecrawl-style Structured JSON Extraction ($0 Schema.org + KV)
ext = scout.extract(
    "https://example.com/product",
    schema={"name": "string", "price": "number", "currency": "string", "in_stock": "boolean"},
)
print(ext["results"][0]["extracted_json"]["data"])

# PDF-to-Markdown Extraction (C++ PDFium + C99 layout structurer)
pdf = scout.extract("https://arxiv.org/pdf/1706.03762")
print(pdf["results"][0]["page_count"], "pages ->", pdf["results"][0]["markdown"][:500])
```

## Build & Run Locally

```bash
# 1. Compile the native C99 extension (_scoutcore.abi3.so)
PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))")
gcc -O3 -std=c99 -shared -fPIC -Wall -Wextra -Werror -I"$PY_INC" csrc/scoutcore.c -o _scoutcore.abi3.so -lm

# 2. Build the React frontend
bun install && bun run build

# 3. Run unit tests
python3 -m unittest discover -s tests -v

# 4. Start the FastAPI server
uvicorn main:app --host 0.0.0.0 --port 8080
```

## Architecture

| Component | Technology | License |
| --- | --- | --- |
| Core IR, HTML/PDF Layout & Research Synthesis | Compiled C99 (`csrc/scoutcore.c` → `_scoutcore.abi3.so`, GIL-released) | MIT |
| PDF Engine | Google C++ PDFium (`pypdfium2`) | BSD-3 / Apache-2.0 |
| API & Async Fan-out | Python 3.13, FastAPI, `httpx[http2]` | MIT / BSD |
| Cache & Auth | L1 LRU + L2 Firestore (`searchCache`), Firebase Auth | — |
| Optional Browser Worker | `camoufox-worker/` (Docker + Headless Firefox Camoufox) | MPL-2.0 / MIT |
