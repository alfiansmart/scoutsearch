# ScoutSearch v5.0 — Free Self-Hosted AI Web Search, Deep Research & PDF/Web Extraction

**ScoutSearch** is a `$0.00` self-hosted, drop-in **Tavily & Exa** alternative built on **CPython + a compiled C99 core (`_scoutcore.abi3.so`)** and **Google C++ PDFium (`pypdfium2`)**, running live on Google Cloud Run Starter Tier.

Live instance: https://scoutsearch-738759235527.asia-southeast1.run.app

## What's Inside v5.0

- **29-Engine Parallel Web, News, Finance & Research Search (`/search`, `/api/search`)** — native C99 Okapi BM25F + bigram proximity + fuzzy trigram + sliding-window passage reranking + MMR diversity, bilingual English + Indonesian routing, time-range filters, image gallery, and Mini-Navboost domain learning.
- **Google-Style Knowledge Panel & Live Instant Cards** — concurrent Wikipedia Knowledge Panel (EN/ID with thumbnail & summary), live Yahoo Finance stock/IDX/crypto quotes (`NVDA`, `BBCA.JK`, `BTC-USD`, `IHSG`), real-time FX currency converter (`100 USD to IDR`), and zero-latency safe AST calculator & unit converter.
- **Deep Research Mode (`/research`, `/api/research`)** — decomposes complex questions into 3–5 sub-queries, runs parallel multi-engine search + concurrent HTML/PDF extraction, and synthesizes a multi-section cited Markdown report with inline `[1]`/`[2]` citations (100% free native C99 synthesis, plus optional BYOK LLM synthesis with OpenAI, Gemini, Anthropic, or any OpenAI-compatible endpoint).
- **100% C/C++ + CPython PDF-to-Markdown Extractor (`/extract`, `/api/extract`)** — powered by Google Chrome's C++ PDFium (`pypdfium2`) + ScoutSearch's compiled C99 `_scoutcore.structure_pdf_page` (2-column XY-cut reading order, Markdown tables, font-size/weight headings, PDFium soft-hyphen dehyphenation, ligature normalization, scanned-PDF & password-encryption detection). Zero Rust, zero AGPL.
- **Site Map & Multi-Page Crawl (`/map`, `/crawl`)** — SSRF-safe sitemap + C link discovery, C instruction ranking, Fast or Camoufox extraction, optional `include_pdfs=True`, and cross-page cited synthesis.
- **8-Tool MCP Server (`/api/mcp`)** — plug straight into Claude Desktop, Cursor, Windsurf, or any MCP agent.
- **Dedicated Full-Browser Camoufox Worker (`camoufox-worker/`)** — optional Docker / Cloud Run 2 GiB companion microservice for heavy client-side SPAs.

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

### 3. Zero-Dependency ScoutSearch SDK (Includes Deep Research & PDF)

```python
from sdk.scoutsearch_client import ScoutSearchClient

scout = ScoutSearchClient("https://scoutsearch-738759235527.asia-southeast1.run.app")

# Deep Research (100% free C99 synthesis — or pass llm_api_key + llm_provider="gemini"|"openai"|"anthropic")
report = scout.research("AI impact on Indonesian banking 2026", depth="standard")
print(report["report"])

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
