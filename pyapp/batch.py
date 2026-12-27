"""Exa Websets / Firecrawl-Style Batch Search & Structured Table Extraction (POST /api/batch, v7.0).

Supports two modes:
1. `mode="webset"` (default when `schema` or `urls` or single `query` is given):
   Discovers top distinct-domain pages for a query (or uses supplied URLs), runs concurrent
   Schema.org + JSON Schema extraction across all pages, and outputs a structured comparison
   table (`columns`, `rows`, and RFC-4180 `csv`) ready for one-click CSV/JSON export.
2. `mode="queries"` (when `queries: [...]` list is supplied):
   Executes up to 8 search queries concurrently and returns structured top hits, answers,
   instant cards, and a unified summary CSV.
"""
import asyncio
import csv
import io
import json
import time

from .search import run_web_search
from .extractor import extract_single_url
from .structured import _normalize_schema_properties

_DEFAULT_WEBSET_SCHEMA = {
    "name": "string",
    "brand": "string",
    "price": "number",
    "currency": "string",
    "in_stock": "boolean",
    "rating": "number",
    "summary": "string",
}


def _cell_to_csv(val) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, list):
        return "; ".join(
            json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else str(x)
            for x in val[:8]
        )
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    return str(val).replace("\r", " ").replace("\n", " ").strip()


def _rows_to_csv(columns: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: _cell_to_csv(row.get(c)) for c in columns})
    return buf.getvalue()


async def run_batch_workflow(params: dict) -> dict:
    t0 = time.perf_counter()
    queries = params.get("queries")
    urls = params.get("urls")
    query = str(params.get("query") or "").strip()
    schema = params.get("schema") if isinstance(params.get("schema"), dict) else None
    mode = str(params.get("mode") or "").lower().strip()
    scrape_mode = "camoufox" if str(params.get("scrape_mode") or "fast").lower().strip() in ("camoufox", "browser") else "fast"
    country = str(params.get("country") or "auto").lower().strip()
    limit = max(1, min(int(params.get("limit") or 5), 8))
    prompt = str(params.get("prompt") or "")
    llm_api_key = str(params.get("llm_api_key") or "")
    llm_provider = str(params.get("llm_provider") or "openai")
    llm_model = str(params.get("llm_model") or "")
    llm_base_url = str(params.get("llm_base_url") or "")

    # Mode A: Multi-query parallel search batch
    if mode == "queries" or (isinstance(queries, list) and len(queries) > 0):
        clean_qs = [str(q).strip() for q in (queries or []) if str(q).strip()][:8]
        if not clean_qs:
            raise ValueError("Provide at least one query in 'queries'")
        sem = asyncio.Semaphore(4)

        async def _one_q(q_str: str) -> dict:
            async with sem:
                try:
                    res = await run_web_search(
                        {
                            "query": q_str,
                            "country": country,
                            "max_results": min(limit, 5),
                            "include_answer": True,
                            "include_images": False,
                            "include_knowledge": True,
                        }
                    )
                    top = (res.get("results") or [{}])[0]
                    return {
                        "query": q_str,
                        "ok": True,
                        "result_count": res.get("result_count", 0),
                        "top_title": top.get("title", ""),
                        "top_url": top.get("url", ""),
                        "top_domain": top.get("domain", ""),
                        "top_score": top.get("score", 0),
                        "answer": res.get("answer") or "",
                        "instant_card": res.get("instant_card"),
                        "results": res.get("results") or [],
                        "latency_ms": res.get("response_time_ms", 0),
                    }
                except Exception as exc:
                    return {"query": q_str, "ok": False, "error": str(exc), "results": []}

        items = await asyncio.gather(*(_one_q(q) for q in clean_qs))
        columns = ["query", "top_title", "top_domain", "top_url", "top_score", "answer", "latency_ms"]
        csv_text = _rows_to_csv(columns, items)
        elapsed_s = time.perf_counter() - t0
        return {
            "mode": "queries",
            "total": len(items),
            "succeeded": sum(1 for x in items if x.get("ok")),
            "columns": columns,
            "rows": items,
            "csv": csv_text,
            "response_time_ms": round(elapsed_s * 1000),
            "response_time": round(elapsed_s, 3),
        }

    # Mode B: Exa Websets / Structured Schema Comparison Table
    target_urls: list[str] = []
    search_meta: dict | None = None
    if isinstance(urls, list) and urls:
        target_urls = [str(u).strip() for u in urls if str(u).strip()][:8]
    elif query:
        sr = await run_web_search(
            {
                "query": query,
                "country": country,
                "max_results": min(limit + 3, 10),
                "include_answer": False,
                "include_images": False,
                "include_knowledge": False,
            }
        )
        search_meta = {
            "query": query,
            "candidates_merged": sr.get("candidates_merged", 0),
            "search_ms": sr.get("response_time_ms", 0),
        }
        seen_doms: set[str] = set()
        for r in sr.get("results") or []:
            u = r.get("url") or ""
            d = r.get("domain") or ""
            if not u or "youtube.com" in d or "youtu.be" in d:
                continue
            if d in seen_doms:
                continue
            seen_doms.add(d)
            target_urls.append(u)
            if len(target_urls) >= limit:
                break
    else:
        raise ValueError("Provide 'query', 'urls', or 'queries' for /api/batch")

    if not target_urls:
        raise ValueError("No extractable web pages found for the batch query")

    active_schema = schema or _DEFAULT_WEBSET_SCHEMA
    schema_fields = list(_normalize_schema_properties(active_schema).keys())
    sem = asyncio.Semaphore(4)

    async def _one_url(u: str) -> dict:
        async with sem:
            ext = await extract_single_url(
                u,
                max_chars=12000,
                timeout_s=6.0,
                mode=scrape_mode,
                schema=active_schema,
                prompt=prompt,
                llm_api_key=llm_api_key,
                llm_provider=llm_provider,
                llm_model=llm_model,
                llm_base_url=llm_base_url,
            )
            extracted_data = ((ext.get("extracted_json") or {}).get("data")) or {}
            row = {
                "url": ext.get("final_url") or u,
                "domain": ext.get("domain") or "",
                "title": (ext.get("title") or "")[:140],
                "ok": bool(ext.get("ok")),
                "error": ext.get("error"),
                "schema_types": ((ext.get("structured_data") or {}).get("types")) or [],
                "rich_snippet": ext.get("rich_snippet"),
                "fields_filled": (ext.get("extracted_json") or {}).get("fields_filled", 0),
                "latency_ms": ext.get("latency_ms", 0),
            }
            for f in schema_fields:
                row[f] = extracted_data.get(f)
            return row

    rows = await asyncio.gather(*(_one_url(u) for u in target_urls))
    columns = ["domain", "title", *schema_fields, "url"]
    csv_text = _rows_to_csv(columns, rows)
    elapsed_s = time.perf_counter() - t0
    return {
        "mode": "webset",
        "query": query or None,
        "search_meta": search_meta,
        "schema_fields": schema_fields,
        "columns": columns,
        "rows": rows,
        "total": len(rows),
        "succeeded": sum(1 for r in rows if r.get("ok")),
        "csv": csv_text,
        "response_time_ms": round(elapsed_s * 1000),
        "response_time": round(elapsed_s, 3),
    }
