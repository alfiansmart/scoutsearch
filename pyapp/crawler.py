"""Tavily-compatible /api/map and /api/crawl site discovery & multi-page extractor.

- Uses native C `_scoutcore.extract_html` for single-pass link & metadata discovery,
  concurrent sitemap.xml parsing, C `_scoutcore.rank_results` for instruction-guided URL
  selection, and C `_scoutcore.rerank_passages` + `extractive_answer` for cross-page synthesis.
- Enforces strict SSRF validation (`validate_public_url`) on the seed URL, sitemaps, and
  every discovered URL before fetching.
- Respects anti-bot/CAPTCHA gates cleanly without attempting automated bypasses.
"""
import asyncio
import re
import time
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

import _scoutcore
from .security import safe_fetch, normalize_url, extract_domain, validate_public_url
from .cache import get_cached, set_cached
from .extractor import extract_single_url
from .camoufox_scraper import _detect_bot_gate, camoufox_runtime_status

_ASSET_EXT_RE = re.compile(
    r"\.(?:png|jpe?g|gif|webp|avif|svg|ico|bmp|tiff|pdf|zip|tar|gz|bz2|rar|7z|"
    r"mp4|webm|mov|avi|mp3|wav|ogg|woff2?|ttf|eot|otf|css|js|mjs|cjs|map|"
    r"xml|rss|atom|dmg|exe|msi|apk|deb|rpm|iso|bin|wasm)(?:\?|$)",
    re.IGNORECASE,
)


def _strip_xml_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _same_site(candidate_domain: str, base_domain: str) -> bool:
    c = (candidate_domain or "").lower().removeprefix("www.")
    b = (base_domain or "").lower().removeprefix("www.")
    if not c or not b:
        return False
    return c == b or c.endswith(f".{b}")


def _matches_path_filters(url: str, include_paths: list[str], exclude_paths: list[str]) -> bool:
    path = urlparse(url).path or "/"
    low_path = path.lower()
    if exclude_paths:
        for pat in exclude_paths:
            p = str(pat or "").strip()
            if not p:
                continue
            try:
                if re.search(p, path, re.IGNORECASE):
                    return False
            except re.error:
                if p.lower() in low_path:
                    return False
    if include_paths:
        matched = False
        for pat in include_paths:
            p = str(pat or "").strip()
            if not p:
                continue
            try:
                if re.search(p, path, re.IGNORECASE):
                    matched = True
                    break
            except re.error:
                if p.lower() in low_path:
                    matched = True
                    break
        if not matched:
            return False
    return True


def _url_depth(url: str) -> int:
    segs = [s for s in (urlparse(url).path or "/").split("/") if s]
    return len(segs)


def _humanize_url_slug(url: str) -> str:
    segs = [s for s in (urlparse(url).path or "/").split("/") if s]
    if not segs:
        return extract_domain(url) or url
    return " ".join(re.sub(r"[-_]+", " ", s) for s in segs[-3:]).strip()


def parse_sitemap_xml(xml_text: str, max_urls: int = 120) -> tuple[list[str], list[str]]:
    """Parse sitemap XML returning (page_urls, child_sitemap_urls)."""
    page_urls: list[str] = []
    child_sitemaps: list[str] = []
    if not xml_text or "<" not in xml_text:
        return page_urls, child_sitemaps
    try:
        root = ET.fromstring(xml_text.strip())
    except Exception:
        # Fallback regex for slightly malformed XML sitemaps
        for loc in re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", xml_text, re.IGNORECASE)[:max_urls]:
            if loc.lower().endswith(".xml"):
                child_sitemaps.append(loc)
            else:
                page_urls.append(loc)
        return page_urls, child_sitemaps

    root_name = _strip_xml_tag(root.tag)
    if root_name == "sitemapindex":
        for elem in root:
            if _strip_xml_tag(elem.tag) == "sitemap":
                for child in elem:
                    if _strip_xml_tag(child.tag) == "loc" and child.text:
                        child_sitemaps.append(child.text.strip())
                        if len(child_sitemaps) >= 6:
                            break
    else:
        for elem in root:
            if _strip_xml_tag(elem.tag) == "url":
                for child in elem:
                    if _strip_xml_tag(child.tag) == "loc" and child.text:
                        page_urls.append(child.text.strip())
                        if len(page_urls) >= max_urls:
                            break
    return page_urls, child_sitemaps


async def _fetch_sitemap_urls(origin: str, max_urls: int = 120, timeout_s: float = 1.9) -> list[str]:
    t0 = time.perf_counter()
    try:
        sitemap_url = f"{origin}/sitemap.xml"
        res = await safe_fetch(
            sitemap_url,
            timeout_s=timeout_s,
            max_bytes=1_500_000,
            use_bot_ua=True,
            headers={"Accept": "application/xml, text/xml, */*"},
        )
        if not res["ok"]:
            return []
        pages, children = parse_sitemap_xml(res["text"], max_urls=max_urls)
        if not pages and children:
            rem = timeout_s - (time.perf_counter() - t0)
            if rem >= 0.45:
                sub_resps = await asyncio.gather(
                    *(
                        safe_fetch(
                            c_url,
                            timeout_s=min(rem, 1.3),
                            max_bytes=1_200_000,
                            use_bot_ua=True,
                            headers={"Accept": "application/xml, text/xml, */*"},
                        )
                        for c_url in children[:2]
                    ),
                    return_exceptions=True,
                )
                for sr in sub_resps:
                    if isinstance(sr, dict) and sr.get("ok"):
                        sub_pages, _ = parse_sitemap_xml(sr["text"], max_urls=max_urls)
                        pages.extend(sub_pages)
                        if len(pages) >= max_urls:
                            break
        return pages[:max_urls]
    except Exception:
        return []


async def map_site(
    raw_url: str,
    *,
    instructions: str = "",
    max_depth: int = 2,
    limit: int = 30,
    include_paths: list[str] | None = None,
    exclude_paths: list[str] | None = None,
    allow_external: bool = False,
    include_pdfs: bool = False,
    use_cache: bool = True,
) -> dict:
    """Discover and rank URLs on a website via C HTML link extraction + sitemap.xml."""
    t0 = time.perf_counter()
    url_in = str(raw_url or "").strip()
    if not url_in:
        raise ValueError("Website URL is required")

    normalized_seed = normalize_url(url_in)
    await validate_public_url(normalized_seed)

    max_depth = max(1, min(int(max_depth or 2), 3))
    limit = max(1, min(int(limit or 30), 60))
    instructions = str(instructions or "").strip()[:300]
    inc_paths = [str(p).strip() for p in (include_paths or []) if str(p).strip()]
    exc_paths = [str(p).strip() for p in (exclude_paths or []) if str(p).strip()]

    cache_payload = {
        "url": normalized_seed,
        "instructions": instructions.lower(),
        "maxDepth": max_depth,
        "limit": limit,
        "includePaths": inc_paths,
        "excludePaths": exc_paths,
        "allowExternal": bool(allow_external),
        "includePdfs": bool(include_pdfs),
    }
    hit, tier, cached = await get_cached("map", cache_payload, use_cache=use_cache)
    if hit and cached:
        return {
            **cached,
            "cache_hit": True,
            "cache_tier": tier,
            "response_time_ms": round((time.perf_counter() - t0) * 1000),
        }

    p_seed = urlparse(normalized_seed)
    origin = f"{p_seed.scheme}://{p_seed.netloc}"
    base_domain = extract_domain(normalized_seed)

    seed_task = safe_fetch(
        normalized_seed,
        timeout_s=4.5,
        max_bytes=2_000_000,
        headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
    )
    sitemap_task = _fetch_sitemap_urls(origin, max_urls=120, timeout_s=2.0)
    seed_res, sitemap_urls = await asyncio.gather(seed_task, sitemap_task, return_exceptions=True)

    if isinstance(sitemap_urls, Exception):
        sitemap_urls = []
    if isinstance(seed_res, Exception):
        raise ValueError(f"Could not fetch target URL: {seed_res}")

    final_seed = normalize_url(seed_res.get("url") or normalized_seed)
    base_domain = extract_domain(final_seed) or base_domain

    bot_reason = _detect_bot_gate(int(seed_res.get("status") or 0), seed_res.get("text") or "")
    if bot_reason and not sitemap_urls:
        return {
            "base_url": final_seed,
            "domain": base_domain,
            "instructions": instructions or None,
            "ok": False,
            "blocked_by_bot_check": True,
            "error": bot_reason,
            "sitemap_used": False,
            "discovered_total": 0,
            "results": [],
            "entries": [],
            "c_rank_ms": 0.0,
            "cache_hit": False,
            "response_time_ms": round((time.perf_counter() - t0) * 1000),
        }

    seed_title = base_domain
    seed_links: list[dict] = []
    if seed_res.get("ok") and seed_res.get("text"):
        ext = _scoutcore.extract_html(seed_res["text"], 14000)
        seed_title = ext.get("title") or base_domain
        seed_links = ext.get("links") or []

    by_url: dict[str, dict] = {}
    by_url[final_seed] = {
        "url": final_seed,
        "title": seed_title,
        "source": "seed",
        "depth": 0,
    }

    def _add_candidate(raw_href: str, text: str, source: str, depth: int) -> None:
        abs_url = urljoin(final_seed, (raw_href or "").strip())
        if not abs_url.startswith(("http://", "https://")):
            return
        norm = normalize_url(abs_url)
        is_pdf_link = urlparse(norm).path.lower().endswith(".pdf")
        if _ASSET_EXT_RE.search(norm) and not (include_pdfs and is_pdf_link):
            return
        dom = extract_domain(norm)
        if not dom:
            return
        if not allow_external and not _same_site(dom, base_domain):
            return
        if not _matches_path_filters(norm, inc_paths, exc_paths):
            return
        if norm in by_url:
            if text and len(text) > len(by_url[norm].get("title") or ""):
                by_url[norm]["title"] = text[:120]
            return
        by_url[norm] = {
            "url": norm,
            "title": (text or _humanize_url_slug(norm))[:120],
            "source": source,
            "depth": depth,
        }

    for link in seed_links:
        _add_candidate(link.get("href") or "", link.get("text") or "", "link", 1)

    for sm_url in sitemap_urls:
        _add_candidate(sm_url, "", "sitemap", max(1, _url_depth(sm_url)))

    # Optional depth-2 link expansion if site has no sitemap and few seed links
    if max_depth >= 2 and len(by_url) < min(limit, 14) and not bot_reason:
        hub_candidates = [
            e["url"]
            for e in by_url.values()
            if e["source"] == "link" and _url_depth(e["url"]) <= 2
        ][:2]
        if hub_candidates:
            hub_resps = await asyncio.gather(
                *(
                    safe_fetch(h_url, timeout_s=1.8, max_bytes=1_000_000)
                    for h_url in hub_candidates
                ),
                return_exceptions=True,
            )
            for hr in hub_resps:
                if isinstance(hr, dict) and hr.get("ok") and hr.get("text"):
                    if _detect_bot_gate(int(hr.get("status") or 0), hr.get("text") or ""):
                        continue
                    hext = _scoutcore.extract_html(hr["text"], 8000)
                    for lk in hext.get("links") or []:
                        _add_candidate(lk.get("href") or "", lk.get("text") or "", "link-d2", 2)

    all_entries = list(by_url.values())
    c_rank_ms = 0.0

    if instructions and len(all_entries) > 1:
        t_rank = time.perf_counter()
        c_input = [
            {
                "title": e["title"],
                "url": e["url"],
                "domain": extract_domain(e["url"]),
                "snippet": _humanize_url_slug(e["url"]),
                "content": "",
                "rrf_score": 0.08 if e["source"] == "seed" else (0.055 if e["source"] == "link" else 0.045),
                "source_count": 2 if e["source"] == "seed" else 1,
                "authority": 0.0,
                "recency": 0.0,
            }
            for e in all_entries
        ]
        ranked = _scoutcore.rank_results(instructions, c_input, min(len(c_input), limit), 0.92)
        c_rank_ms = round((time.perf_counter() - t_rank) * 1000, 3)
        ordered = []
        for rm in ranked:
            ent = dict(all_entries[rm["index"]])
            ent["score"] = rm["score"]
            ordered.append(ent)
    else:
        all_entries.sort(key=lambda e: (0 if e["source"] == "seed" else 1, e["depth"], len(e["url"])))
        ordered = all_entries[:limit]

    payload = {
        "base_url": final_seed,
        "domain": base_domain,
        "instructions": instructions or None,
        "ok": True,
        "blocked_by_bot_check": bool(bot_reason),
        "sitemap_used": bool(sitemap_urls),
        "discovered_total": len(all_entries),
        "returned_count": len(ordered),
        "results": [e["url"] for e in ordered],
        "entries": ordered,
        "c_rank_ms": c_rank_ms,
        "cache_hit": False,
        "cache_tier": None,
        "response_time_ms": round((time.perf_counter() - t0) * 1000),
        "response_time": round(time.perf_counter() - t0, 3),
    }

    if use_cache and ordered:
        await set_cached("map", cache_payload, payload, ttl_ms=15 * 60 * 1000)
    return payload


async def crawl_site(params: dict) -> dict:
    """Tavily-compatible /api/crawl: map, C-rank, concurrently extract (Fast or Camoufox), and synthesize."""
    t0 = time.perf_counter()
    raw_url = str(params.get("url") or "").strip()
    if not raw_url:
        raise ValueError("Website URL is required")

    instructions = str(params.get("instructions") or params.get("query") or "").strip()[:300]
    max_depth = max(1, min(int(params.get("max_depth") or params.get("maxDepth") or 2), 3))
    limit = max(1, min(int(params.get("limit") or params.get("max_pages") or 5), 10))
    max_chars = max(1000, min(int(params.get("max_chars_per_page") or params.get("max_chars") or 10000), 25000))
    mode = (
        "camoufox"
        if str(params.get("mode") or params.get("scrape_mode") or "fast").lower().strip()
        in ("camoufox", "browser", "render")
        else "fast"
    )
    include_paths = params.get("include_paths") or params.get("select_paths") or []
    exclude_paths = params.get("exclude_paths") or []
    allow_external = bool(params.get("allow_external", False))
    include_pdfs = bool(params.get("include_pdfs", False))
    use_cache = params.get("use_cache", True) is not False

    mapped = await map_site(
        raw_url,
        instructions=instructions,
        max_depth=max_depth,
        limit=max(limit * 3, 15),
        include_paths=include_paths,
        exclude_paths=exclude_paths,
        allow_external=allow_external,
        include_pdfs=include_pdfs,
        use_cache=use_cache,
    )

    if not mapped.get("ok") and mapped.get("blocked_by_bot_check"):
        return {
            "base_url": mapped["base_url"],
            "domain": mapped["domain"],
            "instructions": instructions or None,
            "mode": mode,
            "camoufox_status": camoufox_runtime_status() if mode == "camoufox" else None,
            "ok": False,
            "blocked_by_bot_check": True,
            "error": mapped.get("error"),
            "summary": None,
            "mapped_count": 0,
            "crawled_count": 0,
            "succeeded_count": 0,
            "failed_count": 1,
            "total_words": 0,
            "results": [],
            "failed_results": [{"url": mapped["base_url"], "error": mapped.get("error"), "blocked_by_bot_check": True}],
            "response_time_ms": round((time.perf_counter() - t0) * 1000),
        }

    # Always include seed URL + top ranked discovered URLs up to `limit`
    target_urls: list[str] = []
    seen_targets: set[str] = set()
    if mapped.get("base_url"):
        target_urls.append(mapped["base_url"])
        seen_targets.add(mapped["base_url"])
    for u in mapped.get("results") or []:
        if u not in seen_targets:
            seen_targets.add(u)
            target_urls.append(u)
        if len(target_urls) >= limit:
            break

    sem = asyncio.Semaphore(5)
    per_page_timeout = 6.0 if mode == "camoufox" else 4.2

    async def _extract_bounded(u: str) -> dict:
        async with sem:
            return await extract_single_url(
                u, max_chars=max_chars, timeout_s=per_page_timeout, use_cache=use_cache, mode=mode
            )

    extracted_pages = await asyncio.gather(*(_extract_bounded(u) for u in target_urls))

    ok_pages: list[dict] = []
    failed_pages: list[dict] = []
    for ext in extracted_pages:
        if ext.get("ok") and ext.get("markdown"):
            ok_pages.append(
                {
                    "url": ext["final_url"],
                    "title": ext["title"],
                    "domain": ext["domain"],
                    "excerpt": ext.get("excerpt") or "",
                    "og_image": ext.get("og_image"),
                    "markdown": ext["markdown"],
                    "raw_content": ext["markdown"],
                    "text": ext.get("text") or ext["markdown"],
                    "headings": ext.get("headings") or [],
                    "word_count": ext.get("word_count", 0),
                    "signal_ratio": ext.get("signal_ratio", 0.0),
                    "render_engine": ext.get("render_engine", "fast-http-c"),
                    "hydration_extracted": bool(ext.get("hydration_extracted", False)),
                    "social_data": ext.get("social_data"),
                    "rich_snippet": ext.get("rich_snippet"),
                    "latency_ms": ext.get("latency_ms", 0),
                    "c_parse_ms": ext.get("c_parse_ms", 0.0),
                }
            )
        else:
            failed_pages.append(
                {
                    "url": ext.get("url"),
                    "error": ext.get("error") or "Extraction failed",
                    "blocked_by_bot_check": bool(ext.get("blocked_by_bot_check", False)),
                }
            )

    c_passage_ms = 0.0
    summary = None
    if ok_pages:
        if instructions:
            p_t0 = time.perf_counter()
            texts = [p["text"] for p in ok_pages]
            hits = _scoutcore.rerank_passages(instructions, texts, 400)
            c_passage_ms = round((time.perf_counter() - p_t0) * 1000, 3)
            for i, ph in enumerate(hits):
                ok_pages[i]["best_passage"] = (ph.get("best_passage") or "").strip()
                ok_pages[i]["passage_score"] = float(ph.get("passage_score") or 0.0)
            ok_pages.sort(key=lambda item: item.get("passage_score", 0.0), reverse=True)
            passages = [
                (p.get("best_passage") or p.get("excerpt") or p["text"][:1200])[:2000]
                for p in ok_pages[:6]
            ]
            raw_sum = _scoutcore.extractive_answer(instructions, passages, 4)
            summary = raw_sum if raw_sum else None
        else:
            summary_bits = [
                f"{p['title']}: {(p.get('excerpt') or p['text'][:180]).strip()} [{idx + 1}]"
                for idx, p in enumerate(ok_pages[:3])
                if p.get("title")
            ]
            summary = " ".join(summary_bits) if summary_bits else None

        # Strip redundant plain `text` from final response to keep JSON slim (`markdown`/`raw_content` kept)
        for p in ok_pages:
            p.pop("text", None)

    total_words = sum(p.get("word_count", 0) for p in ok_pages)

    return {
        "base_url": mapped["base_url"],
        "domain": mapped["domain"],
        "instructions": instructions or None,
        "mode": mode,
        "camoufox_status": camoufox_runtime_status() if mode == "camoufox" else None,
        "ok": bool(ok_pages),
        "blocked_by_bot_check": bool(mapped.get("blocked_by_bot_check")) or (
            not ok_pages and any(f.get("blocked_by_bot_check") for f in failed_pages)
        ),
        "sitemap_used": bool(mapped.get("sitemap_used")),
        "mapped_count": mapped.get("discovered_total", len(target_urls)),
        "crawled_count": len(target_urls),
        "succeeded_count": len(ok_pages),
        "failed_count": len(failed_pages),
        "total_words": total_words,
        "summary": summary,
        "c_rank_ms": mapped.get("c_rank_ms", 0.0),
        "c_passage_ms": c_passage_ms,
        "results": ok_pages,
        "failed_results": failed_pages,
        "response_time_ms": round((time.perf_counter() - t0) * 1000),
        "response_time": round(time.perf_counter() - t0, 3),
    }
