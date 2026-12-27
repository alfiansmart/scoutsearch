"""ScoutSearch Deep Research Mode (/api/research & /research, v5.0).

Multi-step autonomous research pipeline:
1. Query Planner: decomposes a complex question into 3-5 complementary sub-queries
   (comparison-aware and bilingual EN/ID).
2. Parallel Multi-Search: executes main + sub-queries concurrently across ScoutSearch's
   29 engines, merging and enforcing domain diversity.
3. Parallel Deep Extraction: fetches & converts top HTML articles AND PDFs in parallel
   (using C99 HTML extractor + C++ PDFium + C99 PDF layout structurer).
4. Grounded Report Synthesis:
   - Default (100% Free, $0.00): native C99 `_scoutcore.synthesize_research_report`
     builds a structured multi-section Markdown report with inline [1]/[2] citations.
   - Optional BYOK LLM: if caller provides `llm_api_key` (Gemini / OpenAI / Anthropic /
     custom OpenAI-compatible `llm_base_url`), synthesizes via that LLM with strict
     citation grounding — never storing or logging the API key, with automatic C99 fallback.
"""
import asyncio
import json
import re
import time
from urllib.parse import urlparse

import _scoutcore
from .search import run_web_search, _apply_followup_context, _build_suggested_followups
from .extractor import extract_single_url
from .security import get_http_client, validate_public_url, extract_domain, normalize_url
from .cache import get_cached, set_cached

_VS_RE = re.compile(r"^(.+?)\s+(?:vs\.?|versus|dibanding|atau)\s+(.+)$", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(202[4-9])\b")


def plan_research_subqueries(
    query: str,
    *,
    depth: str = "standard",
    lang: str = "en",
    custom_subqueries: list[str] | None = None,
) -> list[dict]:
    """Return list of {'label': section_title, 'query': search_query}."""
    q = (query or "").strip()
    max_n = 5 if depth == "deep" else 3
    if custom_subqueries:
        cleaned = [str(s).strip()[:160] for s in custom_subqueries if str(s).strip()][:max_n]
        if cleaned:
            return [{"label": sq, "query": sq} for sq in cleaned]

    # Comparison query: "X vs Y"
    m_vs = _VS_RE.match(q)
    if m_vs:
        a = m_vs.group(1).strip(" ?.")
        b = m_vs.group(2).strip(" ?.")
        plan = [
            {"label": f"{a} Overview & Strengths", "query": f"{a} architecture features strengths"},
            {"label": f"{b} Overview & Strengths", "query": f"{b} architecture features strengths"},
            {"label": f"{a} vs {b} Benchmarks & Trade-offs", "query": f"{a} vs {b} benchmark comparison pricing"},
        ]
        if depth == "deep":
            plan.append({"label": f"Use Cases & Adoption ({a} vs {b})", "query": f"{a} vs {b} production use cases review"})
        return plan[:max_n]

    has_year = bool(_YEAR_RE.search(q))
    year_suffix = "" if has_year else " 2026"

    if lang == "id":
        plan = [
            {"label": "Ringkasan & Perkembangan Terbaru", "query": f"{q} terbaru perkembangan{year_suffix}"},
            {"label": "Data, Fakta & Statistik Utama", "query": f"{q} data statistik laporan fakta"},
            {"label": "Analisis, Tantangan & Dampak", "query": f"{q} analisis dampak tantangan regulasi"},
            {"label": "Studi Kasus & Implementasi", "query": f"{q} contoh studi kasus implementasi"},
            {"label": "Prospek & Rekomendasi", "query": f"{q} prospek tren masa depan"},
        ]
    else:
        plan = [
            {"label": "Latest Developments & Current State", "query": f"{q} latest developments overview{year_suffix}"},
            {"label": "Key Data, Benchmarks & Metrics", "query": f"{q} statistics data benchmarks report"},
            {"label": "Challenges, Risks & Trade-offs", "query": f"{q} challenges risks limitations analysis"},
            {"label": "Real-World Case Studies & Adoption", "query": f"{q} case study adoption production"},
            {"label": "Technical Architecture & Future Outlook", "query": f"{q} technical architecture roadmap"},
        ]
    return plan[:max_n]


def _format_bibliography(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = ["## Sources", ""]
    for s in sources:
        badge = f" (PDF, {s['page_count']}p)" if s.get("document_type") == "pdf" and s.get("page_count") else ""
        lines.append(f"[{s['ref_idx']}] [{s['title']}]({s['url']}) — `{s['domain']}`{badge}")
    return "\n".join(lines)


async def _synthesize_byok_llm(
    query: str,
    plan: list[dict],
    sources: list[dict],
    *,
    provider: str,
    api_key: str,
    model: str = "",
    base_url: str = "",
) -> tuple[str | None, str | None, str]:
    """Call user-supplied BYOK LLM (never logged/stored). Returns (markdown, error, used_model)."""
    prov = (provider or "openai").lower().strip()
    sec_list = "\n".join(f"- {p['label']}" for p in plan)
    src_blocks = []
    for s in sources[:10]:
        body = (s.get("markdown") or s.get("text") or s.get("snippet") or "")[:2200]
        src_blocks.append(f"SOURCE [{s['ref_idx']}] {s['title']} ({s['url']}):\n{body}")
    context = "\n\n---\n\n".join(src_blocks)

    sys_prompt = (
        "You are an expert research analyst. Write a clear, concise, factual Markdown research report "
        "grounded ONLY in the provided sources. Cite every factual claim inline using [1], [2], etc. "
        "Include an ## Executive Summary, well-organized topic sections, and a ## Key Facts & Figures section. "
        "Do not invent facts or URLs not present in the sources."
    )
    user_prompt = (
        f"Research Question: {query}\n\n"
        f"Suggested Sections:\n{sec_list}\n\n"
        f"Extracted Sources:\n{context}"
    )

    client = get_http_client()
    try:
        if prov == "gemini":
            chosen_model = model or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent"
            resp = await client.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": sys_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2400},
                },
                timeout=22.0,
            )
            if resp.status_code != 200:
                return (None, f"Gemini API HTTP {resp.status_code}", chosen_model)
            data = resp.json()
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts")) if cands else []
            text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
            return (text or None, None if text else "Empty Gemini response", chosen_model)

        if prov == "anthropic":
            chosen_model = model or "claude-3-5-haiku-latest"
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": chosen_model,
                    "max_tokens": 2400,
                    "temperature": 0.2,
                    "system": sys_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=22.0,
            )
            if resp.status_code != 200:
                return (None, f"Anthropic API HTTP {resp.status_code}", chosen_model)
            data = resp.json()
            blocks = data.get("content") or []
            text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
            return (text or None, None if text else "Empty Anthropic response", chosen_model)

        # OpenAI or OpenAI-compatible (OpenRouter, Groq, DeepSeek, Together, etc.)
        chosen_model = model or "gpt-4o-mini"
        endpoint = "https://api.openai.com/v1/chat/completions"
        if base_url:
            clean_base = base_url.strip().rstrip("/")
            await validate_public_url(clean_base)
            endpoint = clean_base if clean_base.endswith("/chat/completions") else f"{clean_base}/chat/completions"

        resp = await client.post(
            endpoint,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            json={
                "model": chosen_model,
                "temperature": 0.2,
                "max_tokens": 2400,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=22.0,
        )
        if resp.status_code != 200:
            return (None, f"OpenAI-compatible API HTTP {resp.status_code}", chosen_model)
        data = resp.json()
        choices = data.get("choices") or []
        text = (((choices[0].get("message") or {}).get("content")) if choices else "") or ""
        text = text.strip()
        return (text or None, None if text else "Empty LLM response", chosen_model)
    except Exception as exc:
        return (None, f"BYOK LLM request failed: {type(exc).__name__}", model or prov)


async def run_deep_research(params: dict) -> dict:
    t0 = time.perf_counter()
    raw_query = str(params.get("query") or params.get("input") or "").strip()
    if not raw_query:
        raise ValueError("Research query (or 'input') is required")
    if len(raw_query) > 400:
        raw_query = raw_query[:400]
    query, followup_ctx = _apply_followup_context(raw_query, params.get("history"))

    depth_raw = str(params.get("depth") or params.get("model") or "standard").lower().strip()
    depth = "deep" if depth_raw in ("deep", "pro", "advanced") else "standard"
    topic = str(params.get("topic") or "auto").lower().strip()
    country = str(params.get("country") or "auto").lower().strip()
    time_range = str(params.get("time_range") or "any").lower().strip()
    scrape_mode = "camoufox" if str(params.get("mode") or "fast").lower().strip() in ("camoufox", "browser") else "fast"
    max_sources = max(3, min(int(params.get("max_sources") or (10 if depth == "deep" else 6)), 12))
    use_cache = params.get("use_cache", True) is not False

    llm_api_key = str(params.get("llm_api_key") or "").strip()
    llm_provider = str(params.get("llm_provider") or "openai").strip().lower()
    llm_model = str(params.get("llm_model") or "").strip()
    llm_base_url = str(params.get("llm_base_url") or "").strip()

    lang_info = _scoutcore.detect_language(query)
    lang_code = "id" if (country == "id" or (country == "auto" and lang_info.get("is_regional_id"))) else "en"
    plan = plan_research_subqueries(
        query,
        depth=depth,
        lang=lang_code,
        custom_subqueries=params.get("subqueries"),
    )

    # Only cache free C99 synthesis runs (never cache or persist BYOK LLM credentials/outputs!)
    cache_payload = {
        "query": query.lower(),
        "depth": depth,
        "topic": topic,
        "country": country,
        "timeRange": time_range,
        "maxSources": max_sources,
        "subqueries": [p["query"].lower() for p in plan],
    }
    if use_cache and not llm_api_key:
        hit, tier, cached = await get_cached("research", cache_payload, use_cache=True)
        if hit and cached:
            elapsed = time.perf_counter() - t0
            return {
                **cached,
                "cache_hit": True,
                "cache_tier": tier,
                "response_time_ms": round(elapsed * 1000),
                "response_time": round(elapsed, 3),
            }

    # Step 1: Parallel search across main query + planned sub-queries
    search_jobs = [
        run_web_search(
            {
                "query": query,
                "topic": topic,
                "country": country,
                "time_range": time_range,
                "max_results": 8,
                "include_answer": False,
                "include_content": False,
                "include_knowledge": True,
                "use_cache": use_cache,
            }
        )
    ]
    for step in plan:
        search_jobs.append(
            run_web_search(
                {
                    "query": step["query"],
                    "topic": topic if topic != "auto" else "general",
                    "country": country,
                    "time_range": time_range,
                    "max_results": 6,
                    "include_answer": False,
                    "include_content": False,
                    "include_knowledge": False,
                    "use_cache": use_cache,
                }
            )
        )

    search_results = await asyncio.gather(*search_jobs, return_exceptions=True)

    main_res = search_results[0] if isinstance(search_results[0], dict) else {}
    knowledge_panel = main_res.get("knowledge_panel")
    instant_card = main_res.get("instant_card")

    # Step 2: Merge, deduplicate, and enforce domain diversity across all sub-queries
    merged: dict[str, dict] = {}
    subquery_summaries = []
    for idx, sr in enumerate(search_results):
        if not isinstance(sr, dict):
            continue
        label = "Primary Query" if idx == 0 else plan[idx - 1]["label"]
        sq_str = query if idx == 0 else plan[idx - 1]["query"]
        res_items = sr.get("results") or []
        subquery_summaries.append({
            "label": label,
            "query": sq_str,
            "result_count": len(res_items),
            "latency_ms": sr.get("response_time_ms", 0),
        })
        weight = 1.25 if idx == 0 else 1.0
        for rank_i, item in enumerate(res_items):
            norm_u = normalize_url(item.get("url") or "")
            dom = extract_domain(norm_u)
            if not norm_u or not dom:
                continue
            sc = float(item.get("score") or 0.5) * weight - rank_i * 0.02
            if norm_u not in merged:
                merged[norm_u] = {
                    "url": norm_u,
                    "title": item.get("title") or dom,
                    "domain": dom,
                    "snippet": item.get("snippet") or "",
                    "published_date": item.get("published_date"),
                    "agg_score": sc,
                    "hit_queries": 1,
                }
            else:
                merged[norm_u]["agg_score"] += sc * 0.55
                merged[norm_u]["hit_queries"] += 1
                if len(item.get("snippet") or "") > len(merged[norm_u]["snippet"]):
                    merged[norm_u]["snippet"] = item.get("snippet") or ""

    # Pick diverse top sources (max 2 URLs per domain)
    ranked_urls = sorted(merged.values(), key=lambda x: (x["agg_score"] + 0.15 * x["hit_queries"]), reverse=True)
    selected_cands = []
    dom_counts: dict[str, int] = {}
    for cand in ranked_urls:
        d = cand["domain"]
        if dom_counts.get(d, 0) >= 2:
            continue
        dom_counts[d] = dom_counts.get(d, 0) + 1
        selected_cands.append(cand)
        if len(selected_cands) >= max_sources:
            break

    # Step 3: Concurrent full-page (HTML + PDF!) extraction on selected sources
    ext_tasks = [
        extract_single_url(
            c["url"],
            max_chars=9000,
            timeout_s=5.5,
            use_cache=use_cache,
            mode=scrape_mode,
        )
        for c in selected_cands
    ]
    extracted_list = await asyncio.gather(*ext_tasks, return_exceptions=True)

    sources_out = []
    c_sources_in = []
    pdf_count = 0
    total_words_read = 0

    for i, cand in enumerate(selected_cands):
        ref_idx = i + 1
        ext = extracted_list[i] if i < len(extracted_list) and isinstance(extracted_list[i], dict) else {}
        extracted_ok = bool(ext.get("ok") and (ext.get("markdown") or ext.get("text")))
        doc_type = ext.get("document_type", "html") if extracted_ok else "snippet"
        if doc_type == "pdf":
            pdf_count += 1
        plain_text = (ext.get("text") or ext.get("markdown") or cand["snippet"]) if extracted_ok else cand["snippet"]
        md_text = (ext.get("markdown") or cand["snippet"]) if extracted_ok else cand["snippet"]
        wc = int(ext.get("word_count") or len(plain_text.split()))
        total_words_read += wc

        src_obj = {
            "ref_idx": ref_idx,
            "title": (ext.get("title") or cand["title"])[:180],
            "url": ext.get("final_url") or cand["url"],
            "domain": cand["domain"],
            "snippet": cand["snippet"][:320],
            "document_type": doc_type,
            "page_count": ext.get("page_count"),
            "word_count": wc,
            "extracted": extracted_ok,
            "score": round(min(0.99, cand["agg_score"]), 3),
        }
        sources_out.append(src_obj)
        c_sources_in.append({
            "ref_idx": ref_idx,
            "title": src_obj["title"],
            "url": src_obj["url"],
            "text": plain_text[:7500],
            "markdown": md_text[:7500],
        })

    # Step 4: Native C99 synthesis (always fast & free) + optional BYOK LLM upgrade
    t_synth = time.perf_counter()
    section_titles = [p["label"] for p in plan]
    c_report = _scoutcore.synthesize_research_report(query, section_titles, c_sources_in, len(plan))
    c_synth_ms = round((time.perf_counter() - t_synth) * 1000, 3)

    report_md = (c_report.get("report_markdown") or "").strip()
    executive_summary = (c_report.get("executive_summary") or "").strip()
    synthesis_mode = "c-native"
    synthesis_model = "scoutcore-c99"
    llm_fallback_reason = None

    if llm_api_key and sources_out:
        llm_md, llm_err, used_model = await _synthesize_byok_llm(
            query,
            plan,
            [{**s, "markdown": c_sources_in[idx]["markdown"], "text": c_sources_in[idx]["text"]} for idx, s in enumerate(sources_out)],
            provider=llm_provider,
            api_key=llm_api_key,
            model=llm_model,
            base_url=llm_base_url,
        )
        if llm_md:
            report_md = llm_md
            synthesis_mode = f"byok-{llm_provider}"
            synthesis_model = used_model
        else:
            llm_fallback_reason = llm_err

    bib = _format_bibliography(sources_out)
    full_report = f"# Research Report: {query}\n\n{report_md}\n\n{bib}".strip() if report_md else bib

    elapsed_s = time.perf_counter() - t0
    suggested_followups = _build_suggested_followups(query, sources_out, lang_code=lang_code, instant_card=instant_card)
    payload = {
        "query": raw_query,
        "resolved_query": query if query != raw_query else None,
        "followup_context": followup_ctx,
        "depth": depth,
        "status": "completed",
        "synthesis_mode": synthesis_mode,
        "synthesis_model": synthesis_model,
        "llm_fallback_reason": llm_fallback_reason,
        "subqueries": subquery_summaries,
        "executive_summary": executive_summary,
        "report": full_report,
        "content": full_report,
        "suggested_followups": suggested_followups,
        "citations_used": c_report.get("citations_used") or [],
        "section_count": int(c_report.get("section_count") or 0),
        "claim_count": int(c_report.get("claim_count") or 0),
        "sources": sources_out,
        "source_count": len(sources_out),
        "pdf_sources_extracted": pdf_count,
        "total_words_analyzed": total_words_read,
        "knowledge_panel": knowledge_panel,
        "instant_card": instant_card,
        "c_synth_ms": c_synth_ms,
        "cache_hit": False,
        "cache_tier": None,
        "response_time_ms": round(elapsed_s * 1000),
        "response_time": round(elapsed_s, 3),
    }

    if use_cache and not llm_api_key and sources_out and report_md:
        await set_cached("research", cache_payload, payload, ttl_ms=20 * 60 * 1000)

    return payload


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_deep_research(params: dict):
    """Perplexity-style SSE stream for Deep Research: planning -> searching -> extracting -> synthesizing -> done."""
    t0 = time.perf_counter()
    raw_query = str(params.get("query") or params.get("input") or "").strip()
    if not raw_query:
        yield _sse_event("error", {"error": "Research query (or 'input') is required"})
        return
    if len(raw_query) > 400:
        raw_query = raw_query[:400]
    query, followup_ctx = _apply_followup_context(raw_query, params.get("history"))

    depth_raw = str(params.get("depth") or params.get("model") or "standard").lower().strip()
    depth = "deep" if depth_raw in ("deep", "pro", "advanced") else "standard"
    topic = str(params.get("topic") or "auto").lower().strip()
    country = str(params.get("country") or "auto").lower().strip()
    time_range = str(params.get("time_range") or "any").lower().strip()
    scrape_mode = "camoufox" if str(params.get("mode") or "fast").lower().strip() in ("camoufox", "browser") else "fast"
    max_sources = max(3, min(int(params.get("max_sources") or (10 if depth == "deep" else 6)), 12))
    use_cache = params.get("use_cache", True) is not False

    llm_api_key = str(params.get("llm_api_key") or "").strip()
    llm_provider = str(params.get("llm_provider") or "openai").strip().lower()
    llm_model = str(params.get("llm_model") or "").strip()
    llm_base_url = str(params.get("llm_base_url") or "").strip()

    yield _sse_event("stage", {"stage": "planning", "message": "Planning research sub-queries...", "progress": 8})

    lang_info = _scoutcore.detect_language(query)
    lang_code = "id" if (country == "id" or (country == "auto" and lang_info.get("is_regional_id"))) else "en"
    plan = plan_research_subqueries(
        query,
        depth=depth,
        lang=lang_code,
        custom_subqueries=params.get("subqueries"),
    )
    yield _sse_event("plan", {"query": query, "depth": depth, "lang": lang_code, "subqueries": plan})

    cache_payload = {
        "query": query.lower(),
        "depth": depth,
        "topic": topic,
        "country": country,
        "timeRange": time_range,
        "maxSources": max_sources,
        "subqueries": [p["query"].lower() for p in plan],
    }
    if use_cache and not llm_api_key:
        hit, tier, cached = await get_cached("research", cache_payload, use_cache=True)
        if hit and cached:
            yield _sse_event("stage", {"stage": "cache_hit", "message": f"Loaded verified report from {tier} cache", "progress": 85})
            for src in cached.get("sources") or []:
                yield _sse_event("source_read", {**src, "progress": 90})
            rep = cached.get("report") or ""
            for block in rep.split("\n\n"):
                if block:
                    yield _sse_event("chunk", {"delta": block + "\n\n"})
                    await asyncio.sleep(0.01)
            elapsed = time.perf_counter() - t0
            final_cached = {
                **cached,
                "cache_hit": True,
                "cache_tier": tier,
                "response_time_ms": round(elapsed * 1000),
                "response_time": round(elapsed, 3),
            }
            yield _sse_event("done", final_cached)
            return

    # Step 1: Parallel search with live subquery completion streaming
    total_searches = 1 + len(plan)
    yield _sse_event(
        "stage",
        {
            "stage": "searching",
            "message": f"Searching 29 engines across {total_searches} queries in parallel...",
            "progress": 18,
        },
    )

    async def _run_sq(idx: int, label: str, sq: str, is_main: bool):
        sr = await run_web_search(
            {
                "query": sq,
                "topic": topic if is_main else (topic if topic != "auto" else "general"),
                "country": country,
                "time_range": time_range,
                "max_results": 8 if is_main else 6,
                "include_answer": False,
                "include_content": False,
                "include_knowledge": is_main,
                "use_cache": use_cache,
            }
        )
        return idx, label, sq, sr

    tasks = [
        asyncio.create_task(_run_sq(0, "Primary Query", query, True)),
        *[asyncio.create_task(_run_sq(i + 1, p["label"], p["query"], False)) for i, p in enumerate(plan)],
    ]

    search_results_by_idx: dict[int, dict] = {}
    subquery_summaries: list[dict] = []
    done_sq = 0
    for fut in asyncio.as_completed(tasks):
        try:
            idx, label, sq_str, sr = await fut
            done_sq += 1
            if isinstance(sr, dict):
                search_results_by_idx[idx] = sr
                summary = {
                    "index": idx,
                    "label": label,
                    "query": sq_str,
                    "result_count": len(sr.get("results") or []),
                    "latency_ms": sr.get("response_time_ms", 0),
                }
                subquery_summaries.append(summary)
                pct = 18 + int((done_sq / max(total_searches, 1)) * 30)
                yield _sse_event("subquery_done", {**summary, "progress": pct})
        except Exception:
            done_sq += 1

    subquery_summaries.sort(key=lambda x: x.get("index", 0))
    main_res = search_results_by_idx.get(0) or {}
    knowledge_panel = main_res.get("knowledge_panel")
    instant_card = main_res.get("instant_card")

    # Step 2: Merge & enforce domain diversity
    merged: dict[str, dict] = {}
    for idx in range(total_searches):
        sr = search_results_by_idx.get(idx)
        if not isinstance(sr, dict):
            continue
        weight = 1.25 if idx == 0 else 1.0
        for rank_i, item in enumerate(sr.get("results") or []):
            norm_u = normalize_url(item.get("url") or "")
            dom = extract_domain(norm_u)
            if not norm_u or not dom:
                continue
            sc = float(item.get("score") or 0.5) * weight - rank_i * 0.02
            if norm_u not in merged:
                merged[norm_u] = {
                    "url": norm_u,
                    "title": item.get("title") or dom,
                    "domain": dom,
                    "snippet": item.get("snippet") or "",
                    "published_date": item.get("published_date"),
                    "agg_score": sc,
                    "hit_queries": 1,
                }
            else:
                merged[norm_u]["agg_score"] += sc * 0.55
                merged[norm_u]["hit_queries"] += 1
                if len(item.get("snippet") or "") > len(merged[norm_u]["snippet"]):
                    merged[norm_u]["snippet"] = item.get("snippet") or ""

    ranked_urls = sorted(merged.values(), key=lambda x: (x["agg_score"] + 0.15 * x["hit_queries"]), reverse=True)
    selected_cands = []
    dom_counts: dict[str, int] = {}
    for cand in ranked_urls:
        d = cand["domain"]
        if dom_counts.get(d, 0) >= 2:
            continue
        dom_counts[d] = dom_counts.get(d, 0) + 1
        selected_cands.append(cand)
        if len(selected_cands) >= max_sources:
            break

    # Step 3: Concurrent HTML + PDF extraction with per-source streaming events
    yield _sse_event(
        "stage",
        {
            "stage": "extracting",
            "message": f"Reading & extracting {len(selected_cands)} top HTML & PDF sources...",
            "progress": 52,
        },
    )

    async def _run_ext(i: int, cand: dict):
        ext = await extract_single_url(
            cand["url"],
            max_chars=9000,
            timeout_s=5.5,
            use_cache=use_cache,
            mode=scrape_mode,
        )
        return i, cand, ext

    ext_tasks = [asyncio.create_task(_run_ext(i, c)) for i, c in enumerate(selected_cands)]
    ext_map: dict[int, tuple[dict, dict]] = {}
    done_ext = 0
    for fut in asyncio.as_completed(ext_tasks):
        try:
            i, cand, ext = await fut
        except Exception:
            done_ext += 1
            continue
        done_ext += 1
        ext_dict = ext if isinstance(ext, dict) else {}
        ext_map[i] = (cand, ext_dict)
        extracted_ok = bool(ext_dict.get("ok") and (ext_dict.get("markdown") or ext_dict.get("text")))
        doc_type = ext_dict.get("document_type", "html") if extracted_ok else "snippet"
        plain_text = (ext_dict.get("text") or ext_dict.get("markdown") or cand["snippet"]) if extracted_ok else cand["snippet"]
        wc = int(ext_dict.get("word_count") or len(plain_text.split()))
        pct = 52 + int((done_ext / max(len(selected_cands), 1)) * 28)
        yield _sse_event(
            "source_read",
            {
                "ref_idx": i + 1,
                "title": (ext_dict.get("title") or cand["title"])[:180],
                "url": ext_dict.get("final_url") or cand["url"],
                "domain": cand["domain"],
                "document_type": doc_type,
                "page_count": ext_dict.get("page_count"),
                "word_count": wc,
                "extracted": extracted_ok,
                "rich_snippet": ext_dict.get("rich_snippet"),
                "progress": pct,
            },
        )

    sources_out = []
    c_sources_in = []
    pdf_count = 0
    total_words_read = 0
    for i, cand in enumerate(selected_cands):
        ref_idx = i + 1
        _, ext = ext_map.get(i, (cand, {}))
        extracted_ok = bool(ext.get("ok") and (ext.get("markdown") or ext.get("text")))
        doc_type = ext.get("document_type", "html") if extracted_ok else "snippet"
        if doc_type == "pdf":
            pdf_count += 1
        plain_text = (ext.get("text") or ext.get("markdown") or cand["snippet"]) if extracted_ok else cand["snippet"]
        md_text = (ext.get("markdown") or cand["snippet"]) if extracted_ok else cand["snippet"]
        wc = int(ext.get("word_count") or len(plain_text.split()))
        total_words_read += wc
        src_obj = {
            "ref_idx": ref_idx,
            "title": (ext.get("title") or cand["title"])[:180],
            "url": ext.get("final_url") or cand["url"],
            "domain": cand["domain"],
            "snippet": cand["snippet"][:320],
            "document_type": doc_type,
            "page_count": ext.get("page_count"),
            "rich_snippet": ext.get("rich_snippet"),
            "word_count": wc,
            "extracted": extracted_ok,
            "score": round(min(0.99, cand["agg_score"]), 3),
        }
        sources_out.append(src_obj)
        c_sources_in.append({
            "ref_idx": ref_idx,
            "title": src_obj["title"],
            "url": src_obj["url"],
            "text": plain_text[:7500],
            "markdown": md_text[:7500],
        })

    # Step 4: Synthesize and stream report progressively
    yield _sse_event(
        "stage",
        {
            "stage": "synthesizing",
            "message": f"Synthesizing cited report from {total_words_read:,} words across {len(sources_out)} sources...",
            "progress": 84,
        },
    )

    t_synth = time.perf_counter()
    section_titles = [p["label"] for p in plan]
    c_report = _scoutcore.synthesize_research_report(query, section_titles, c_sources_in, len(plan))
    c_synth_ms = round((time.perf_counter() - t_synth) * 1000, 3)

    report_md = (c_report.get("report_markdown") or "").strip()
    executive_summary = (c_report.get("executive_summary") or "").strip()
    synthesis_mode = "c-native"
    synthesis_model = "scoutcore-c99"
    llm_fallback_reason = None

    if llm_api_key and sources_out:
        llm_md, llm_err, used_model = await _synthesize_byok_llm(
            query,
            plan,
            [{**s, "markdown": c_sources_in[idx]["markdown"], "text": c_sources_in[idx]["text"]} for idx, s in enumerate(sources_out)],
            provider=llm_provider,
            api_key=llm_api_key,
            model=llm_model,
            base_url=llm_base_url,
        )
        if llm_md:
            report_md = llm_md
            synthesis_mode = f"byok-{llm_provider}"
            synthesis_model = used_model
        else:
            llm_fallback_reason = llm_err

    bib = _format_bibliography(sources_out)
    full_report = f"# Research Report: {query}\n\n{report_md}\n\n{bib}".strip() if report_md else bib

    # Stream report line/paragraph chunks cleanly to the client
    lines = full_report.splitlines(keepends=True)
    buf = ""
    for ln in lines:
        buf += ln
        if len(buf) >= 120 or ln.endswith("\n\n") or ln.startswith("#"):
            yield _sse_event("chunk", {"delta": buf})
            buf = ""
            await asyncio.sleep(0.012)
    if buf:
        yield _sse_event("chunk", {"delta": buf})

    elapsed_s = time.perf_counter() - t0
    suggested_followups = _build_suggested_followups(query, sources_out, lang_code=lang_code, instant_card=instant_card)
    payload = {
        "query": raw_query,
        "resolved_query": query if query != raw_query else None,
        "followup_context": followup_ctx,
        "depth": depth,
        "status": "completed",
        "synthesis_mode": synthesis_mode,
        "synthesis_model": synthesis_model,
        "llm_fallback_reason": llm_fallback_reason,
        "subqueries": [{k: v for k, v in sq.items() if k != "index"} for sq in subquery_summaries],
        "executive_summary": executive_summary,
        "report": full_report,
        "content": full_report,
        "suggested_followups": suggested_followups,
        "citations_used": c_report.get("citations_used") or [],
        "section_count": int(c_report.get("section_count") or 0),
        "claim_count": int(c_report.get("claim_count") or 0),
        "sources": sources_out,
        "source_count": len(sources_out),
        "pdf_sources_extracted": pdf_count,
        "total_words_analyzed": total_words_read,
        "knowledge_panel": knowledge_panel,
        "instant_card": instant_card,
        "c_synth_ms": c_synth_ms,
        "cache_hit": False,
        "cache_tier": None,
        "response_time_ms": round(elapsed_s * 1000),
        "response_time": round(elapsed_s, 3),
    }

    if use_cache and not llm_api_key and sources_out and report_md:
        await set_cached("research", cache_payload, payload, ttl_ms=20 * 60 * 1000)

    yield _sse_event("done", payload)

