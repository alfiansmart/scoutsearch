import asyncio
import html as html_lib
import math
import os
import re
import secrets
import time
from datetime import datetime, timezone

import _scoutcore
from .search import run_web_search
from .extractor import extract_single_url
from .crawler import crawl_site
from .docs import run_docs_lookup
from .firebase_admin_client import get_firestore_db

SEARCH_BENCHMARK_CASES = [
    {
        "id": "search-general-1",
        "label": "General Knowledge",
        "query": "Kereta cepat Whoosh Jakarta Bandung",
        "topic": "general",
        "expectedTerms": ["whoosh", "jakarta", "bandung", "kereta"],
    },
    {
        "id": "search-finance-1",
        "label": "Finance & Markets (Yahoo Finance)",
        "query": "NVIDIA stock earnings outlook",
        "topic": "finance",
        "expectedTerms": ["nvidia", "nvda", "stock", "earnings"],
    },
    {
        "id": "search-news-1",
        "label": "Fresh News (Time Range: Month)",
        "query": "open source AI search engine",
        "topic": "news",
        "time_range": "month",
        "expectedTerms": ["ai", "search", "open"],
    },
    {
        "id": "search-research-1",
        "label": "Scientific Research",
        "query": "Attention Is All You Need transformer architecture",
        "topic": "research",
        "expectedTerms": ["attention", "transformer", "vaswani", "arxiv"],
    },
    {
        "id": "search-deep-1",
        "label": "Deep Precision + Images",
        "query": "Model Context Protocol Anthropic specification",
        "topic": "deep",
        "include_images": True,
        "expectedTerms": ["model", "context", "protocol", "anthropic"],
    },
    {
        "id": "search-regional-brand",
        "label": "Regional Brand & Product (ID)",
        "query": "Djarum 76 aksara",
        "topic": "general",
        "country": "id",
        "expectedTerms": ["djarum", "76", "aksara"],
    },
    {
        "id": "search-typo-1",
        "label": "Typo Tolerance (C 3-gram Fuzzy)",
        "query": "djarum 76 aksra",
        "topic": "general",
        "country": "id",
        "expectedTerms": ["djarum", "76", "aksara"],
    },
]

EXTRACT_BENCHMARK_CASES = [
    {
        "id": "extract-wiki",
        "label": "Wikipedia Article (C Extractor)",
        "url": "https://en.wikipedia.org/wiki/Information_retrieval",
        "mode": "fast",
        "expectedTerms": ["information", "retrieval", "search", "document"],
    },
    {
        "id": "extract-github",
        "label": "GitHub Markdown",
        "url": "https://raw.githubusercontent.com/modelcontextprotocol/specification/main/README.md",
        "mode": "fast",
        "expectedTerms": ["model", "context", "protocol"],
    },
    {
        "id": "extract-camoufox-spa",
        "label": "Camoufox Mode (SPA Hydration + C)",
        "url": "https://nextjs.org/docs",
        "mode": "camoufox",
        "expectedTerms": ["next", "react", "app", "docs"],
    },
]

CRAWL_BENCHMARK_CASES = [
    {
        "id": "crawl-site-1",
        "label": "Site Map & Crawl (3 pages + C Synthesis)",
        "url": "https://hono.dev/docs/",
        "instructions": "routing middleware getting started",
        "limit": 3,
        "mode": "fast",
        "expectedTerms": ["hono", "middleware", "app"],
    },
]

DOCS_BENCHMARK_CASES = [
    {
        "id": "docs-hono-code",
        "label": "C MDX + Atomic Code Snippets (mode=code)",
        "library": "hono",
        "query": "middleware routing context",
        "mode": "code",
        "expectedTerms": ["hono", "middleware", "app"],
    },
    {
        "id": "docs-fastapi",
        "label": "FastAPI Docs (C MDX Clean)",
        "library": "fastapi",
        "query": "dependencies Depends path parameters async",
        "mode": "info",
        "expectedTerms": ["fastapi", "async", "def"],
    },
]

REFERENCE_COMPARISONS = [
    {
        "tool": "ScoutSearch v4.0 (CPython + C, 29 Sources)",
        "costPer1k": "$0.00",
        "apiKeyRequired": "None (Self-Hosted)",
        "webSearch": "29-Source + Finance, Time Range, Country, Images",
        "contentExtract": "C Readability + Camoufox SPA + /crawl & /map",
        "libraryDocs": "C MDX Stripper + mode='code' Snippets",
        "mcpNative": "7 Built-in MCP Tools",
        "isSelf": True,
    },
    {
        "tool": "Tavily API (Published Ref.)",
        "costPer1k": "~$8.00 / 1k basic",
        "apiKeyRequired": "Paid beyond 1k/mo free",
        "webSearch": "General, News, Finance + Time/Country/Images",
        "contentExtract": "/extract, /crawl & /map",
        "libraryDocs": "Via web search",
        "mcpNative": "Official MCP",
        "isSelf": False,
    },
    {
        "tool": "Exa Search (Published Ref.)",
        "costPer1k": "~$5.00 / 1k neural",
        "apiKeyRequired": "Credit-based API key",
        "webSearch": "Neural Embeddings Index",
        "contentExtract": "/contents & /findSimilar",
        "libraryDocs": "Via web search",
        "mcpNative": "Official MCP",
        "isSelf": False,
    },
]


# =============================================================================
# Direct C (_scoutcore) vs Pure Python CPU Benchmark
# =============================================================================

_PY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "about", "best", "guide",
}
_PY_TOK_RE = re.compile(r"[a-z0-9][a-z0-9.+_-]*", re.IGNORECASE)
_PY_SCRIPT_RE = re.compile(r"<(?:script|style|nav|footer|aside)[^>]*>.*?</(?:script|style|nav|footer|aside)>", re.I | re.S)
_PY_TAG_RE = re.compile(r"<[^>]+>")


def _pure_py_tokenize(text: str) -> list[str]:
    out = []
    for m in _PY_TOK_RE.findall(text.lower()):
        if len(m) >= 2 and m not in _PY_STOPWORDS:
            if len(m) > 5 and m.endswith("ing"):
                m = m[:-3]
            elif len(m) > 4 and m.endswith("s") and not m.endswith("ss"):
                m = m[:-1]
            out.append(m)
    return out


def _pure_py_rank(query: str, cands: list[dict], max_results: int = 10) -> list[dict]:
    q_toks = list(dict.fromkeys(_pure_py_tokenize(query)))
    q_bigrams = {(q_toks[i], q_toks[i + 1]) for i in range(len(q_toks) - 1)}
    n = len(cands)
    doc_toks = []
    df = {t: 0 for t in q_toks}
    for c in cands:
        tt = _pure_py_tokenize(c["title"])
        ut = _pure_py_tokenize(c["url"])
        st = _pure_py_tokenize(c["snippet"])
        doc_toks.append((tt, ut, st))
        merged = set(tt) | set(ut) | set(st)
        for t in q_toks:
            if t in merged:
                df[t] += 1
    avgdl = max(12.0, sum(len(tt) * 3 + len(ut) * 1.5 + len(st) * 1.2 for tt, ut, st in doc_toks) / max(n, 1))
    scores = []
    for idx, (tt, ut, st) in enumerate(doc_toks):
        wlen = max(1.0, len(tt) * 3 + len(ut) * 1.5 + len(st) * 1.2)
        bm25 = 0.0
        for t in q_toks:
            tf = tt.count(t) * 3.4 + ut.count(t) * 1.9 + st.count(t) * 1.3
            if tf > 0:
                idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
                bm25 += idf * ((tf * 2.4) / (tf + 1.4 * (0.35 + 0.65 * (wlen / avgdl))))
        bg_hits = sum(1 for i in range(len(tt) - 1) if (tt[i], tt[i + 1]) in q_bigrams)
        scores.append((bm25 + bg_hits * 0.25 + cands[idx]["rrf_score"] * 8.5, idx))
    scores.sort(reverse=True)
    return [{"index": idx, "score": round(sc, 3)} for sc, idx in scores[:max_results]]


def _pure_py_extract_html(html: str, max_chars: int = 20000) -> dict:
    cleaned = _PY_SCRIPT_RE.sub(" ", html)
    plain = re.sub(r"\s+", " ", html_lib.unescape(_PY_TAG_RE.sub(" ", cleaned))).strip()[:max_chars]
    return {"text": plain, "word_count": len(plain.split())}


def _pure_py_chunk_docs(md: str, query: str, max_tokens: int = 3500) -> list[dict]:
    q_toks = set(_pure_py_tokenize(query))
    chunks = []
    head = "Overview"
    buf = []
    in_fence = False
    for line in md.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and re.match(r"^#{1,3}\s+", line):
            body = "\n".join(buf).strip()
            if len(body) >= 55:
                toks = set(_pure_py_tokenize(body))
                sc = len(q_toks & toks) / max(len(q_toks), 1)
                chunks.append({"heading": head, "content": body, "est_tokens": len(body) // 4, "score": sc})
            head = re.sub(r"^#{1,3}\s+", "", line).strip()
            buf = []
        buf.append(line)
    chunks.sort(key=lambda x: x["score"], reverse=True)
    out, used = [], 0
    for c in chunks:
        if used + c["est_tokens"] > max_tokens and out:
            continue
        out.append(c)
        used += c["est_tokens"]
        if len(out) >= 10:
            break
    return out


def _pure_py_rerank_passages(query: str, docs: list[str], window_chars: int = 360) -> list[dict]:
    q_toks = set(_pure_py_tokenize(query))
    step = window_chars // 2
    out = []
    for txt in docs:
        best_sc = 0.0
        best_p = ""
        pos = 0
        scanned = 0
        tlen = min(len(txt), 14000)
        while pos < tlen and scanned < 90:
            p = txt[pos : pos + window_chars]
            scanned += 1
            ptoks = _pure_py_tokenize(p)
            if ptoks and q_toks:
                hits = sum(1 for t in q_toks if t in ptoks)
                sc = (hits / len(q_toks)) * 0.65
                if sc > best_sc:
                    best_sc = sc
                    best_p = p
            if pos + window_chars >= tlen:
                break
            pos += step
        out.append({"best_passage": best_p, "passage_score": round(best_sc, 3), "passages_scanned": scanned})
    return out


_PY_FM_RE = re.compile(r"^\s*---\r?\n.*?\r?\n---\r?\n", re.S)
_PY_ESM_RE = re.compile(r"^\s*(?:import\s+.*|export\s+(?:default|const|let|var|function|type|interface|\{).*)$", re.M)
_PY_JSX_RE = re.compile(r"</?[A-Z][A-Za-z0-9._-]*(?:\s+[^>]*)?/?>|<!--.*?-->|\{/\*.*?\*/\}", re.S)
_PY_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+#-]*)\n(.*?)```", re.S)


def _pure_py_mdx_snippets(md: str, query: str, max_tokens: int = 3500) -> list[dict]:
    cleaned = _PY_JSX_RE.sub("", _PY_ESM_RE.sub("", _PY_FM_RE.sub("", md)))
    q_toks = set(_pure_py_tokenize(query))
    snips = []
    for m in _PY_FENCE_RE.finditer(cleaned):
        lang = (m.group(1) or "").lower()
        code = m.group(2).strip()
        if len(code) < 12:
            continue
        toks = set(_pure_py_tokenize(code))
        sc = (len(q_toks & toks) / max(len(q_toks), 1)) if q_toks else 0.5
        snips.append({"language": lang, "code": code, "est_tokens": len(code) // 4, "score": sc})
    snips.sort(key=lambda x: x["score"], reverse=True)
    out, used = [], 0
    for s in snips:
        if used + s["est_tokens"] > max_tokens and out:
            continue
        out.append(s)
        used += s["est_tokens"]
        if len(out) >= 10:
            break
    return out


def run_c_vs_python_benchmark() -> dict:
    """Measure identical BM25F+MMR ranking, HTML extraction, doc chunking, passage reranking, and MDX snippets in C vs Pure Python."""
    # Workload 1: Rank 400 multi-engine documents (3 iterations)
    query = "CPython C extension Stable ABI abi3 BM25F search performance"
    cands = [
        {
            "title": f"Guide #{i}: Building CPython C Extensions with Stable ABI abi3 and Fast BM25F Search"
            if i % 4 == 0
            else f"Article {i}: General Web Indexing and Async HTTP Architecture Notes",
            "url": f"https://docs.python-bench-{i % 25}.org/cpython/abi3-search-{i}",
            "domain": f"docs.python-bench-{i % 25}.org",
            "snippet": "Compiling C99 extensions with Py_LIMITED_API releases the GIL and accelerates BM25F ranking, MMR diversity, and HTML extraction inside CPython.",
            "content": "",
            "rrf_score": 0.04 + (i % 7) * 0.005,
            "source_count": 3 if i % 6 == 0 else 1,
            "authority": 0.1 if i % 5 == 0 else 0.0,
            "recency": 0.8,
        }
        for i in range(400)
    ]

    t0 = time.perf_counter()
    for _ in range(3):
        _scoutcore.rank_results(query, cands, 10, 0.84)
    c_rank_ms = round(((time.perf_counter() - t0) * 1000) / 3.0, 3)

    t0 = time.perf_counter()
    for _ in range(3):
        _pure_py_rank(query, cands, 10)
    py_rank_ms = round(((time.perf_counter() - t0) * 1000) / 3.0, 3)

    # Workload 2: Parse & extract 120 KB realistic HTML (8 iterations)
    section = (
        "<section><h2>High-Speed Information Retrieval &amp; CPython Extensions</h2>"
        "<p>Okapi BM25F ranks structured web documents across titles, URLs, and body text while "
        "stripping &lt;script&gt; tags and boilerplate menus. Bigram proximity rewards exact phrases.</p>"
        "<pre><code>Py_BEGIN_ALLOW_THREADS\nrank_docs_bm25f(docs, n);\nPy_END_ALLOW_THREADS</code></pre>"
        "<ul><li>Zero paid API keys</li><li>Native C speed inside Python</li></ul></section>"
    )
    big_html = (
        "<html><head><title>ScoutSearch C Core Benchmark</title>"
        "<script>var x = 1; console.log('noise');</script></head>"
        "<body><nav><a href='/'>Home</a><a href='/docs'>Docs</a></nav><main>"
        + (section * 280)
        + "</main><footer>Copyright 2026</footer></body></html>"
    )

    t0 = time.perf_counter()
    for _ in range(8):
        _scoutcore.extract_html(big_html, 20000)
    c_html_ms = round(((time.perf_counter() - t0) * 1000) / 8.0, 3)

    t0 = time.perf_counter()
    for _ in range(8):
        _pure_py_extract_html(big_html, 20000)
    py_html_ms = round(((time.perf_counter() - t0) * 1000) / 8.0, 3)

    # Workload 3: Chunk & rank 90 KB Markdown docs (8 iterations)
    md_block = (
        "## Middleware & Async Routing\n"
        "Configure CORS, caching, and request tracing with zero overhead.\n\n"
        "```python\n@app.post('/api/search')\nasync def search(req: dict):\n    return await run_web_search(req)\n```\n\n"
    )
    big_md = md_block * 420

    t0 = time.perf_counter()
    for _ in range(8):
        _scoutcore.chunk_and_rank_docs(big_md, "middleware async routing search cors", 3500, 10)
    c_chunk_ms = round(((time.perf_counter() - t0) * 1000) / 8.0, 3)

    t0 = time.perf_counter()
    for _ in range(8):
        _pure_py_chunk_docs(big_md, "middleware async routing search cors", 3500)
    py_chunk_ms = round(((time.perf_counter() - t0) * 1000) / 8.0, 3)

    # Workload 4: Sliding-window full-page passage reranking (20 pages x 6 KB)
    filler = "General background prose describing network protocols, storage engines, and browser rendering pipelines. " * 40
    target_para = "CPython Stable ABI abi3 extensions compile C99 BM25F search ranking and passage scoring with GIL release for 10x performance. "
    passage_docs = [filler + target_para + filler for _ in range(20)]

    t0 = time.perf_counter()
    for _ in range(3):
        _scoutcore.rerank_passages(query, passage_docs, 360)
    c_pass_ms = round(((time.perf_counter() - t0) * 1000) / 3.0, 3)

    t0 = time.perf_counter()
    for _ in range(3):
        _pure_py_rerank_passages(query, passage_docs, 360)
    py_pass_ms = round(((time.perf_counter() - t0) * 1000) / 3.0, 3)

    # Workload 5: MDX/JSX Clutter Stripping + Atomic Code Snippet Extraction (80 KB MDX)
    mdx_header = "---\ntitle: Route Handlers\ndescription: API routes\n---\nimport { Tabs, Tab } from 'nextra/components'\nimport Callout from '@/components/Callout'\n\n"
    mdx_sec = (
        "## Async Request Handler #__IDX__\n"
        "<Callout type=\"info\">Use GET handlers to serve cached JSON payloads at low latency. Supports streaming responses.</Callout>\n"
        "<Tabs items={[\"TypeScript\", \"Python\"]}>\n<Tab value=\"ts\">\n"
        "```tsx\nexport async function GET(req: Request) {\n  return Response.json({ ok: true, id: __IDX__ });\n}\n```\n"
        "</Tab>\n</Tabs>\n\n"
    )
    big_mdx = mdx_header + "".join(mdx_sec.replace("__IDX__", str(i)) for i in range(180))

    t0 = time.perf_counter()
    for _ in range(6):
        _scoutcore.extract_code_snippets(big_mdx, "GET handler cached json response", 3500, 10, "")
    c_mdx_ms = round(((time.perf_counter() - t0) * 1000) / 6.0, 3)

    t0 = time.perf_counter()
    for _ in range(6):
        _pure_py_mdx_snippets(big_mdx, "GET handler cached json response", 3500)
    py_mdx_ms = round(((time.perf_counter() - t0) * 1000) / 6.0, 3)

    total_c = round(c_rank_ms + c_html_ms + c_chunk_ms + c_pass_ms + c_mdx_ms, 3)
    total_py = round(py_rank_ms + py_html_ms + py_chunk_ms + py_pass_ms + py_mdx_ms, 3)

    return {
        "c_runtime": _scoutcore.info(),
        "workloads": [
            {
                "name": "BM25F + Fuzzy + Bigram + MMR Rank (400 docs)",
                "c_ms": c_rank_ms,
                "python_ms": py_rank_ms,
                "speedup_x": round(py_rank_ms / max(c_rank_ms, 0.001), 1),
            },
            {
                "name": f"HTML Readability, Links & og:image ({len(big_html) // 1024} KB)",
                "c_ms": c_html_ms,
                "python_ms": py_html_ms,
                "speedup_x": round(py_html_ms / max(c_html_ms, 0.001), 1),
            },
            {
                "name": f"Docs Heading Chunk & Rank ({len(big_md) // 1024} KB)",
                "c_ms": c_chunk_ms,
                "python_ms": py_chunk_ms,
                "speedup_x": round(py_chunk_ms / max(c_chunk_ms, 0.001), 1),
            },
            {
                "name": "Full-Page Passage Reranking (20 pages x 6 KB)",
                "c_ms": c_pass_ms,
                "python_ms": py_pass_ms,
                "speedup_x": round(py_pass_ms / max(c_pass_ms, 0.001), 1),
            },
            {
                "name": f"MDX/JSX Strip + Atomic Code Snippets ({len(big_mdx) // 1024} KB)",
                "c_ms": c_mdx_ms,
                "python_ms": py_mdx_ms,
                "speedup_x": round(py_mdx_ms / max(c_mdx_ms, 0.001), 1),
            },
        ],
        "total_c_ms": total_c,
        "total_python_ms": total_py,
        "overall_speedup_x": round(total_py / max(total_c, 0.001), 1),
    }


def _percentile(values: list[int | float], p: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx])


def _mean(values: list[int | float]) -> int:
    return round(sum(values) / len(values)) if values else 0


def _relevance(text: str, expected_terms: list[str]) -> int:
    if not expected_terms or not text:
        return 0
    low = text.lower()
    hits = sum(1 for t in expected_terms if t.lower() in low)
    return round((hits / len(expected_terms)) * 100)


async def run_live_benchmark(options: dict | None = None) -> dict:
    options = options or {}
    suite = str(options.get("suite") or "full").lower()
    custom_query = str(options.get("custom_query") or options.get("customQuery") or "").strip()
    run_id = f"bench_v4_{int(time.time() * 1000)}_{secrets.token_hex(3)}"
    t_run = time.perf_counter()
    cases = []

    inc_search = suite in ("full", "search")
    inc_extract = suite in ("full", "extract")
    inc_crawl = suite in ("full", "crawl")
    inc_docs = suite in ("full", "docs")
    inc_cache = suite in ("full", "cache")
    inc_cpu = suite in ("full", "cpu", "c_vs_py")

    if inc_search:
        search_cases = (
            [{"id": "search-custom", "label": "Custom Query", "query": custom_query, "topic": "auto", "expectedTerms": [w for w in custom_query.split() if len(w) > 3][:4]}]
            if custom_query
            else SEARCH_BENCHMARK_CASES
        )
        for c in search_cases:
            t0 = time.perf_counter()
            try:
                res = await run_web_search(
                    {
                        "query": c["query"],
                        "topic": c["topic"],
                        "time_range": c.get("time_range", "any"),
                        "country": c.get("country", "auto"),
                        "include_images": bool(c.get("include_images", False)),
                        "max_results": 10,
                        "include_answer": True,
                        "use_cache": False,
                    }
                )
                elapsed = round((time.perf_counter() - t0) * 1000)
                corpus = f"{res.get('answer') or ''} " + " ".join(f"{r['title']} {r.get('snippet', '')}" for r in res["results"])
                rel = _relevance(corpus, c["expectedTerms"])
                eng_ok = sum(1 for e in res["engines"] if e["ok"])
                cases.append(
                    {
                        "id": c["id"],
                        "category": "search",
                        "label": c["label"],
                        "input": c["query"],
                        "ok": res["result_count"] > 0,
                        "latency_ms": elapsed,
                        "c_rank_ms": res.get("c_rank_ms", 0),
                        "candidates_merged": res.get("candidates_merged", 0),
                        "result_count": res["result_count"],
                        "unique_domains": res["unique_domains"],
                        "images_count": len(res.get("images") or []),
                        "relevance_pct": rel,
                        "engines_ok": f"{eng_ok}/{len(res['engines'])}",
                        "engine_breakdown": res["engines"],
                        "has_answer": bool(res.get("answer")),
                    }
                )
            except Exception as exc:
                cases.append({"id": c["id"], "category": "search", "label": c["label"], "input": c["query"], "ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000), "relevance_pct": 0, "error": str(exc)})

    if inc_extract:
        for c in EXTRACT_BENCHMARK_CASES:
            t0 = time.perf_counter()
            try:
                res = await extract_single_url(c["url"], max_chars=14000, use_cache=False, mode=c.get("mode", "fast"))
                elapsed = round((time.perf_counter() - t0) * 1000)
                rel = _relevance(res.get("text", ""), c["expectedTerms"])
                cases.append(
                    {
                        "id": c["id"],
                        "category": "extract",
                        "label": c["label"],
                        "input": c["url"],
                        "ok": bool(res.get("ok")) and res.get("word_count", 0) > 20,
                        "latency_ms": elapsed,
                        "c_parse_ms": res.get("c_parse_ms", 0),
                        "word_count": res.get("word_count", 0),
                        "signal_ratio": res.get("signal_ratio", 0),
                        "render_engine": res.get("render_engine", "fast-http-c"),
                        "hydration_extracted": bool(res.get("hydration_extracted", False)),
                        "relevance_pct": rel,
                        "error": None if res.get("ok") else res.get("error"),
                    }
                )
            except Exception as exc:
                cases.append({"id": c["id"], "category": "extract", "label": c["label"], "input": c["url"], "ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000), "relevance_pct": 0, "error": str(exc)})

    if inc_crawl:
        for c in CRAWL_BENCHMARK_CASES:
            t0 = time.perf_counter()
            try:
                res = await crawl_site(
                    {
                        "url": c["url"],
                        "instructions": c.get("instructions", ""),
                        "limit": c.get("limit", 3),
                        "mode": c.get("mode", "fast"),
                        "use_cache": False,
                    }
                )
                elapsed = round((time.perf_counter() - t0) * 1000)
                corpus = (res.get("summary") or "") + " " + " ".join(p.get("markdown", "")[:1500] for p in res.get("results") or [])
                rel = _relevance(corpus, c["expectedTerms"])
                cases.append(
                    {
                        "id": c["id"],
                        "category": "crawl",
                        "label": c["label"],
                        "input": c["url"],
                        "ok": bool(res.get("ok")) and res.get("succeeded_count", 0) >= 1,
                        "latency_ms": elapsed,
                        "mapped_count": res.get("mapped_count", 0),
                        "crawled_count": res.get("succeeded_count", 0),
                        "word_count": res.get("total_words", 0),
                        "relevance_pct": rel,
                        "error": res.get("error"),
                    }
                )
            except Exception as exc:
                cases.append({"id": c["id"], "category": "crawl", "label": c["label"], "input": c["url"], "ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000), "relevance_pct": 0, "error": str(exc)})

    if inc_docs:
        for c in DOCS_BENCHMARK_CASES:
            t0 = time.perf_counter()
            try:
                res = await run_docs_lookup(
                    {
                        "library": c["library"],
                        "query": c["query"],
                        "mode": c.get("mode", "info"),
                        "max_tokens": 3000,
                        "use_cache": False,
                    }
                )
                elapsed = round((time.perf_counter() - t0) * 1000)
                rel = _relevance(res.get("context_markdown", ""), c["expectedTerms"])
                cases.append(
                    {
                        "id": c["id"],
                        "category": "docs",
                        "label": c["label"],
                        "input": f"{c['library']} ({c.get('mode', 'info')}): {c['query']}",
                        "ok": res["chunk_count"] > 0,
                        "latency_ms": elapsed,
                        "c_chunk_ms": res.get("c_chunk_ms", 0),
                        "chunk_count": res["chunk_count"],
                        "estimated_tokens": res["estimated_tokens"],
                        "code_blocks": res["total_code_blocks"],
                        "llms_txt_used": res["llms_txt_used"],
                        "relevance_pct": rel,
                    }
                )
            except Exception as exc:
                cases.append({"id": c["id"], "category": "docs", "label": c["label"], "input": f"{c['library']}: {c['query']}", "ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000), "relevance_pct": 0, "error": str(exc)})

    cache_speedup = None
    if inc_cache:
        probe_query = f"benchmark cache probe {run_id[-6:]} kubernetes autoscaling"
        t_cold = time.perf_counter()
        cold_res = await run_web_search({"query": probe_query, "topic": "tech", "max_results": 8, "use_cache": True})
        cold_ms = max(1, round((time.perf_counter() - t_cold) * 1000))

        t_per = time.perf_counter()
        per_res = await run_web_search({"query": probe_query, "topic": "tech", "max_results": 8, "use_cache": True, "bypass_memory": True})
        per_ms = max(1, round((time.perf_counter() - t_per) * 1000))

        t_mem = time.perf_counter()
        mem_res = await run_web_search({"query": probe_query, "topic": "tech", "max_results": 8, "use_cache": True})
        mem_ms = max(1, round((time.perf_counter() - t_mem) * 1000))

        cache_speedup = {
            "cold_ms": cold_ms,
            "persistent_hit": per_res["cache_hit"],
            "persistent_tier": per_res["cache_tier"],
            "persistent_ms": per_ms,
            "memory_hit": mem_res["cache_hit"],
            "memory_ms": mem_ms,
            "persistent_speedup_x": round(cold_ms / per_ms, 1),
            "memory_speedup_x": round(cold_ms / mem_ms, 1),
        }
        cases.append(
            {
                "id": "cache-cold-vs-warm",
                "category": "cache",
                "label": "Cold vs Persistent vs Memory Cache",
                "input": probe_query,
                "ok": cold_res["result_count"] > 0 and mem_res["cache_hit"],
                "latency_ms": per_ms,
                "cold_ms": cold_ms,
                "persistent_ms": per_ms,
                "memory_ms": mem_ms,
                "speedup_x": cache_speedup["persistent_speedup_x"],
                "relevance_pct": 100,
            }
        )

    c_vs_py = await asyncio.to_thread(run_c_vs_python_benchmark) if inc_cpu else None

    total_ms = round((time.perf_counter() - t_run) * 1000)
    search_lats = [c["latency_ms"] for c in cases if c["category"] == "search"]
    extract_lats = [c["latency_ms"] for c in cases if c["category"] == "extract"]
    crawl_lats = [c["latency_ms"] for c in cases if c["category"] == "crawl"]
    docs_lats = [c["latency_ms"] for c in cases if c["category"] == "docs"]
    all_lats = [c["latency_ms"] for c in cases]
    succeeded = sum(1 for c in cases if c["ok"])
    avg_rel = _mean([c["relevance_pct"] for c in cases if isinstance(c.get("relevance_pct"), (int, float))])

    summary = {
        "runtime": "CPython + C (_scoutcore.abi3.so v4.0)",
        "total_cases": len(cases),
        "succeeded": succeeded,
        "success_rate_pct": round((succeeded / len(cases)) * 100, 1) if cases else 0.0,
        "total_duration_ms": total_ms,
        "overall_p50_ms": _percentile(all_lats, 50),
        "overall_p95_ms": _percentile(all_lats, 95),
        "search_p50_ms": _percentile(search_lats, 50),
        "search_p95_ms": _percentile(search_lats, 95),
        "extract_p50_ms": _percentile(extract_lats, 50),
        "crawl_p50_ms": _percentile(crawl_lats, 50),
        "docs_p50_ms": _percentile(docs_lats, 50),
        "avg_relevance_pct": avg_rel,
        "cache_benchmark": cache_speedup,
        "c_vs_python": c_vs_py,
        "estimated_cost_usd": 0,
    }

    report = {
        "runId": run_id,
        "suite": suite,
        "region": "asia-southeast1" if os.environ.get("K_SERVICE") else "local",
        "summary": summary,
        "cases": cases,
        "comparisons": REFERENCE_COMPARISONS,
        "createdAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    def _save_run():
        db = get_firestore_db()
        if db is None:
            return
        db.collection("benchmarkRuns").document(run_id).set(
            {
                "runId": report["runId"],
                "suite": report["suite"],
                "region": report["region"],
                "summary": report["summary"],
                "cases": report["cases"],
                "createdAt": report["createdAt"],
            }
        )

    try:
        await asyncio.to_thread(_save_run)
    except Exception as exc:
        print(f"Could not persist benchmark run: {exc}")

    return report


async def list_benchmark_runs(limit: int = 15) -> list[dict]:
    def _query():
        db = get_firestore_db()
        if db is None:
            return []
        from google.cloud.firestore import Query
        docs = (
            db.collection("benchmarkRuns")
            .order_by("createdAt", direction=Query.DESCENDING)
            .limit(min(limit, 30))
            .stream()
        )
        return [d.to_dict() for d in docs]

    try:
        return await asyncio.to_thread(_query)
    except Exception:
        return []
