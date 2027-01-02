import json
from .search import run_web_search, run_find_similar
from .extractor import extract_urls
from .crawler import map_site, crawl_site
from .research import run_deep_research
from .docs import run_docs_lookup
from .batch import run_batch_workflow
from .social import run_social_workflow
from .benchmark import run_c_vs_python_benchmark
from .resolve import resolve_once

MCP_TOOLS = [
    {
        "name": "scout_resolve",
        "description": (
            "DEFAULT universal zero-mode evidence resolver (ScoutSearch v8.0). Pass ANY input — a web search question, "
            "direct webpage URL, PDF URL (including arXiv/OpenReview), TikTok/Instagram link, GitHub repo/library docs query, "
            "or newline-separated multi-URL list — and get back ranked citations, full-page grounded C99 passages, structured "
            "PDF tables, social stats, or clean runnable docs snippets in a single call with <1ms Semantic Evidence Memory recall "
            "and silent SPA auto-escalation. Prefer this tool first unless you explicitly need multi-depth site crawling."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": {"type": "string", "description": "Any search query, webpage URL, PDF URL, TikTok/IG link, GitHub repo/docs query, or newline-separated URLs"},
                "ground_top": {"type": "number", "description": "How many top search hits to full-page extract and passage-ground in parallel (0-5, default 2)"},
                "max_results": {"type": "number", "description": "Max ranked results for search queries (1-20, default 8)"},
                "schema": {"type": "object", "description": "Optional JSON Schema for structured extraction on URL/batch inputs"},
                "prompt": {"type": "string", "description": "Optional focus hint for extraction"},
            },
            "required": ["input"],
        },
    },
    {
        "name": "scout_search",
        "description": (
            "Free 31-source general web, social (TikTok/Instagram), news, finance, and research search powered by CPython + native C99 "
            "BM25F/Semantic/Fuzzy/Passage/MMR core (Tavily drop-in). Includes Google-style Wikipedia Knowledge Panel, "
            "live Yahoo Finance stock/IDX/crypto quotes, Weather, Translate, Dictionary, FX converter, and calculator cards."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "topic": {"type": "string", "enum": ["auto", "general", "social", "news", "finance", "research", "tech", "deep"]},
                "time_range": {"type": "string", "enum": ["any", "day", "week", "month", "year"]},
                "country": {"type": "string", "description": "Region preference: auto, id, global, or us"},
                "max_results": {"type": "number", "description": "Max results (1-25, default 10)"},
                "search_depth": {"type": "string", "enum": ["basic", "advanced"]},
                "include_images": {"type": "boolean", "description": "Include relevant image URLs and descriptions"},
                "include_content": {"type": "boolean"},
                "include_raw_content": {"type": "boolean"},
                "rerank_passages": {"type": "boolean", "description": "Fetch top pages and run C sliding-window passage reranking"},
                "scrape_mode": {"type": "string", "enum": ["fast", "camoufox"], "description": "Page extraction engine when fetching full content"},
                "include_domains": {"type": "array", "items": {"type": "string"}},
                "exclude_domains": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query"],
        },
    },
    {
        "name": "scout_deep_research",
        "description": (
            "Multi-step autonomous Deep Research mode: decomposes a complex question into focused sub-queries, "
            "runs parallel 29-source web search, extracts HTML & PDF sources concurrently, and synthesizes a "
            "structured multi-section Markdown report with inline [1]/[2] citations (free native C99 or optional BYOK LLM)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Research question or topic"},
                "depth": {"type": "string", "enum": ["standard", "deep"], "description": "standard (3 angles, 6 sources) or deep (5 angles, 10 sources)"},
                "topic": {"type": "string", "enum": ["auto", "general", "news", "finance", "research", "tech"]},
                "country": {"type": "string", "description": "auto, id, global, or us"},
                "max_sources": {"type": "number", "description": "Max full pages/PDFs to extract (3-12)"},
                "subqueries": {"type": "array", "items": {"type": "string"}, "description": "Optional custom sub-queries"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "scout_extract",
        "description": (
            "Extract clean Markdown and structured JSON tables from up to 10 public HTML or PDF URLs using native C99 HTML parser + "
            "C++ PDFium & C99 v2 PDF table/layout structurer (up to 24 columns, spanner headers, side-by-side & stacked splits, "
            "drawn vector rules, 2-col XY-cut, Markdown & structured JSON `tables`, scanned-PDF detection). Supports mode='fast' or 'camoufox'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "urls": {"type": "array", "items": {"type": "string"}},
                "max_chars": {"type": "number"},
                "mode": {"type": "string", "enum": ["fast", "camoufox"], "description": "fast (default) or camoufox"},
                "schema": {"type": "object", "description": "Optional JSON Schema for Firecrawl/Exa-style structured JSON extraction ($0 Schema.org + KV)"},
                "prompt": {"type": "string", "description": "Optional extraction hint"},
            },
            "required": ["urls"],
        },
    },
    {
        "name": "scout_map",
        "description": (
            "Discover and C-rank URLs across a website via single-pass C HTML link extraction + sitemap.xml "
            "(Tavily /map alternative). Supports optional include_pdfs=True."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Root website URL to map"},
                "instructions": {"type": "string", "description": "Optional topic focus used to rank discovered URLs"},
                "max_depth": {"type": "number", "description": "Link discovery depth (1-3, default 2)"},
                "limit": {"type": "number", "description": "Max URLs to return (1-60, default 30)"},
                "include_pdfs": {"type": "boolean", "description": "Include discovered .pdf links"},
                "include_paths": {"type": "array", "items": {"type": "string"}},
                "exclude_paths": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["url"],
        },
    },
    {
        "name": "scout_crawl",
        "description": (
            "Map a website, C-rank the most relevant pages, concurrently extract clean HTML/PDF Markdown "
            "(fast or camoufox mode), and synthesize a cross-page cited summary (Tavily /crawl alternative)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Root website URL to crawl"},
                "instructions": {"type": "string", "description": "Optional focus instructions for URL ranking & passage synthesis"},
                "limit": {"type": "number", "description": "Max pages to crawl (1-10, default 5)"},
                "max_depth": {"type": "number", "description": "Discovery depth (1-3, default 2)"},
                "mode": {"type": "string", "enum": ["fast", "camoufox"], "description": "fast (default) or camoufox"},
                "include_pdfs": {"type": "boolean", "description": "Also extract discovered .pdf documents"},
                "include_paths": {"type": "array", "items": {"type": "string"}},
                "exclude_paths": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["url"],
        },
    },
    {
        "name": "scout_find_similar",
        "description": "Find semantically similar web pages from a reference URL (Exa /findSimilar alternative).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_results": {"type": "number"},
                "exclude_source_domain": {"type": "boolean"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "scout_get_docs",
        "description": (
            "Fetch token-budgeted documentation with native C MDX/JSX cleaning. Supports mode='code' "
            "(atomic heading + 1-2 sentence explanation + source URL + runnable code snippet) or mode='info'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "library": {"type": "string"},
                "query": {"type": "string"},
                "mode": {"type": "string", "enum": ["code", "info"], "description": "code (atomic snippets) or info (default)"},
                "lang": {"type": "string", "description": "Optional language filter (e.g. ts, python, bash)"},
                "max_tokens": {"type": "number"},
            },
            "required": ["library"],
        },
    },
    {
        "name": "scout_batch_extract",
        "description": (
            "Exa Websets / Firecrawl-style batch structured extraction & multi-query search: discovers top "
            "distinct-domain pages for a query (or accepts explicit URLs), extracts structured JSON matching "
            "your schema across all pages concurrently, and outputs a structured table + CSV."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Discovery query (webset mode)"},
                "queries": {"type": "array", "items": {"type": "string"}, "description": "Up to 8 parallel queries (queries mode)"},
                "urls": {"type": "array", "items": {"type": "string"}, "description": "Explicit URLs to extract into table"},
                "schema": {"type": "object", "description": "JSON Schema for structured columns"},
                "limit": {"type": "number", "description": "Max rows (1-8, default 5)"},
                "country": {"type": "string"},
            },
        },
    },
    {
        "name": "scout_social_scrape",
        "description": (
            "Zero-cost public TikTok & Instagram scraper and discovery tool. Pass TikTok video/profile URLs "
            "or Instagram post/reel/profile URLs to extract structured captions, views, likes, comments, shares, "
            "followers, hashtags, audio, and embed URLs — or pass a search query to discover and enrich public posts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "urls": {"type": "array", "items": {"type": "string"}, "description": "Public TikTok or Instagram URLs"},
                "query": {"type": "string", "description": "Optional discovery keyword when searching TikTok/Instagram"},
                "platform": {"type": "string", "enum": ["all", "tiktok", "instagram"]},
                "limit": {"type": "number", "description": "Max search hits (1-10, default 6)"},
                "enrich": {"type": "boolean", "description": "Enrich top search hits with live stats/captions"},
                "schema": {"type": "object", "description": "Optional JSON Schema for structured fields"},
            },
        },
    },
    {
        "name": "scout_benchmark_c_vs_py",
        "description": "Run live CPU benchmark comparing compiled C (_scoutcore) vs Pure Python across 5 IR & MDX workloads.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


async def handle_mcp_request(rpc_body: dict) -> dict:
    req_id = (rpc_body or {}).get("id")
    method = (rpc_body or {}).get("method")
    params = (rpc_body or {}).get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "scoutsearch-cpython-c-mcp", "version": "8.0.0"},
            },
        }
    if method in ("notifications/initialized", "ping"):
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "scout_resolve":
                output = await resolve_once(args)
            elif name == "scout_search":
                output = await run_web_search(args)
            elif name == "scout_deep_research":
                output = await run_deep_research(args)
            elif name == "scout_extract":
                output = await extract_urls(
                    args.get("urls"),
                    max_chars=args.get("max_chars") or 18000,
                    mode=args.get("mode") or "fast",
                    schema=args.get("schema") if isinstance(args.get("schema"), dict) else None,
                    prompt=str(args.get("prompt") or ""),
                )
            elif name == "scout_map":
                output = await map_site(
                    args.get("url") or "",
                    instructions=args.get("instructions") or "",
                    max_depth=args.get("max_depth") or 2,
                    limit=args.get("limit") or 30,
                    include_paths=args.get("include_paths"),
                    exclude_paths=args.get("exclude_paths"),
                    include_pdfs=bool(args.get("include_pdfs", False)),
                )
            elif name == "scout_crawl":
                output = await crawl_site(args)
            elif name == "scout_find_similar":
                output = await run_find_similar(args)
            elif name == "scout_get_docs":
                output = await run_docs_lookup(args)
            elif name == "scout_batch_extract":
                output = await run_batch_workflow(args)
            elif name == "scout_social_scrape":
                output = await run_social_workflow(args)
            elif name == "scout_benchmark_c_vs_py":
                output = run_c_vs_python_benchmark()
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(output, indent=2)}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
            }

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unsupported MCP method: {method}"}}
