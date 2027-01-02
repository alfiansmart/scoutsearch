import asyncio
import re
import time
from urllib.parse import urlparse, urljoin
import _scoutcore
from .security import safe_fetch, normalize_url, extract_domain
from .cache import get_cached, set_cached
from .camoufox_scraper import scrape_with_camoufox_mode, camoufox_runtime_status
from .pdf_extractor import extract_pdf_bytes, is_pdf_url_or_response
from .structured import extract_structured_metadata, extract_with_schema
from .social import detect_social_platform, extract_social_url

_GITHUB_BLOB_RE = re.compile(r"^/([^/]+)/([^/]+)/blob/(.+)$")
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)


def _rewrite_fast_path(raw_url: str) -> str:
    try:
        p = urlparse(raw_url)
        if p.hostname == "github.com":
            m = _GITHUB_BLOB_RE.match(p.path)
            if m:
                return f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/{m.group(3)}"
        return raw_url
    except Exception:
        return raw_url


def _strip_md_to_text(md: str) -> str:
    text = re.sub(r"```[^\n]*\n?", "", md)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_`~>|]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def extract_single_url(
    raw_url: str,
    *,
    max_chars: int = 18000,
    timeout_s: float = 6.0,
    use_cache: bool = True,
    bypass_memory: bool = False,
    mode: str = "fast",
    include_links: bool = False,
    schema: dict | None = None,
    prompt: str = "",
    llm_api_key: str = "",
    llm_provider: str = "openai",
    llm_model: str = "",
    llm_base_url: str = "",
    worker_url: str = "",
    worker_key: str = "",
    wait_selector: str = "",
) -> dict:
    t0 = time.perf_counter()
    max_chars = max(500, min(int(max_chars or 18000), 60000))
    clean_mode = "camoufox" if str(mode or "fast").lower().strip() in ("camoufox", "browser", "render") else "fast"
    normalized = normalize_url(raw_url)
    # Always route direct .pdf URLs through our C/C++ PDFium + C99 pipeline
    if is_pdf_url_or_response(normalized):
        clean_mode = "fast"

    # Never cache responses that depend on user secrets, custom schemas, or custom remote workers
    allow_cache = bool(use_cache and not schema and not llm_api_key and not worker_url and not worker_key)
    cache_payload = {"url": normalized, "maxChars": max_chars, "mode": clean_mode, "links": include_links, "v": 2}

    if allow_cache:
        hit, tier, cached_data = await get_cached(
            "extract", cache_payload, use_cache=True, bypass_memory=bypass_memory
        )
        if hit and cached_data:
            return {
                **cached_data,
                "cache_hit": True,
                "cache_tier": tier,
                "latency_ms": round((time.perf_counter() - t0) * 1000),
            }

    # Auto-route TikTok & Instagram URLs through dedicated zero-cost public social extractor
    if detect_social_platform(normalized) and not worker_url:
        social_res = await extract_social_url(
            raw_url,
            max_chars=max_chars,
            timeout_s=max(timeout_s, 8.0),
            schema=schema,
        )
        if social_res is not None:
            if allow_cache and social_res.get("ok") and social_res.get("word_count", 0) > 8:
                await set_cached("extract", cache_payload, social_res, ttl_ms=20 * 60 * 1000)
            return social_res

    if clean_mode == "camoufox":
        result = await scrape_with_camoufox_mode(
            raw_url,
            max_chars=max_chars,
            timeout_s=max(timeout_s, 8.0),
            include_links=include_links,
            worker_url=worker_url,
            worker_key=worker_key,
            wait_selector=wait_selector,
            schema=schema,
            prompt=prompt,
            llm_api_key=llm_api_key,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )
        if allow_cache and result.get("ok") and result.get("word_count", 0) > 15:
            await set_cached("extract", cache_payload, result, ttl_ms=30 * 60 * 1000)
        return result

    target_url = _rewrite_fast_path(normalized)
    use_bot = "wikipedia.org" in target_url or "wikimedia.org" in target_url
    pdf_hint = is_pdf_url_or_response(target_url)
    fetch_timeout = max(timeout_s, 10.0) if pdf_hint else timeout_s
    fetch_max_bytes = 12_000_000 if pdf_hint else 2_500_000

    try:
        res = await safe_fetch(
            target_url,
            timeout_s=fetch_timeout,
            max_bytes=fetch_max_bytes,
            use_bot_ua=use_bot,
            return_bytes=True,
        )
        if not res["ok"]:
            return {
                "url": raw_url,
                "final_url": res["url"],
                "domain": extract_domain(res["url"]),
                "ok": False,
                "status": res["status"],
                "render_engine": "fast-http-c",
                "error": f"HTTP {res['status']}",
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "cache_hit": False,
            }

        ct = res["content_type"].lower()
        final_url = res["url"]
        domain = extract_domain(final_url)
        raw_bytes = res.get("bytes") or b""

        if res.get("is_pdf") or is_pdf_url_or_response(final_url, ct, raw_bytes):
            fallback_name = (urlparse(final_url).path.rsplit("/", 1)[-1] or domain).replace(".pdf", "").replace("-", " ").replace("_", " ").strip()
            pdf_res = await extract_pdf_bytes(
                raw_bytes,
                max_chars=max_chars,
                max_pages=40,
                fallback_title=fallback_name or domain,
            )
            if not pdf_res.get("ok"):
                return {
                    "url": raw_url,
                    "final_url": final_url,
                    "domain": domain,
                    "ok": False,
                    "status": res["status"],
                    "document_type": "pdf",
                    "render_engine": pdf_res.get("pdf_engine") or "pypdfium2+scoutcore-c99-v2",
                    "encrypted_pdf": bool(pdf_res.get("encrypted_pdf")),
                    "error": pdf_res.get("error") or "PDF extraction failed",
                    "latency_ms": round((time.perf_counter() - t0) * 1000),
                    "cache_hit": False,
                }
            result = {
                "url": raw_url,
                "final_url": final_url,
                "domain": domain,
                "ok": True,
                "status": res["status"],
                "document_type": "pdf",
                "render_engine": pdf_res.get("pdf_engine") or "pypdfium2+scoutcore-c99-v2",
                "title": pdf_res["title"],
                "author": pdf_res["author"],
                "og_image": None,
                "site_name": domain,
                "excerpt": pdf_res["excerpt"],
                "markdown": pdf_res["markdown"],
                "raw_content": pdf_res["markdown"],
                "text": pdf_res["text"],
                "headings": pdf_res["headings"],
                "links_count": 0,
                "page_count": pdf_res["page_count"],
                "pages_extracted": pdf_res["pages_extracted"],
                "table_count": pdf_res["table_count"],
                "tables": pdf_res.get("tables") or [],
                "two_column_pages": pdf_res["two_column_pages"],
                "scanned_pdf_detected": pdf_res["scanned_pdf_detected"],
                "encrypted_pdf": False,
                "word_count": pdf_res["word_count"],
                "char_count": pdf_res["char_count"],
                "raw_html_chars": pdf_res["pdf_bytes"],
                "signal_ratio": 1.0,
                "truncated": pdf_res["truncated"],
                "c_parse_ms": pdf_res["c_parse_ms"],
                "pdf_parse_ms": pdf_res["pdf_parse_ms"],
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "cache_hit": False,
                "cache_tier": None,
            }
            if schema:
                result["extracted_json"] = await extract_with_schema(
                    "",
                    pdf_res["markdown"],
                    pdf_res["text"],
                    final_url,
                    pdf_res["title"],
                    schema,
                    prompt=prompt,
                    llm_api_key=llm_api_key,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    llm_base_url=llm_base_url,
                )
            if allow_cache and pdf_res["word_count"] > 10 and not pdf_res["scanned_pdf_detected"]:
                await set_cached("extract", cache_payload, result, ttl_ms=30 * 60 * 1000)
            return result

        body = res["text"]
        raw_len = max(len(body), 1)

        t_parse = time.perf_counter()
        og_image = ""
        raw_links: list[dict] = []
        structured: dict | None = None
        if "text/markdown" in ct or "text/plain" in ct or final_url.endswith((".md", ".mdx", ".txt")):
            md_src = _scoutcore.clean_mdx(body) if final_url.endswith((".mdx", ".md")) else body
            md_clean = re.sub(r"\n{3,}", "\n\n", md_src.replace("\r\n", "\n")).strip()
            truncated = len(md_clean) > max_chars
            final_md = f"{md_clean[:max_chars]}\n\n...[truncated]" if truncated else md_clean
            plain = _strip_md_to_text(final_md)
            heads = [m.group(1).strip() for m in _HEADING_RE.finditer(final_md)][:16]
            title = heads[0] if heads else domain
            author = ""
            excerpt = plain[:280]
            word_count = len(plain.split())
            sig_ratio = round(min(len(plain) / raw_len, 1.0), 3)
        elif "application/json" in ct:
            truncated = len(body) > max_chars
            final_md = f"```json\n{body[:max_chars]}\n```"
            plain = body[:max_chars]
            title = f"JSON Resource ({domain})"
            author = ""
            excerpt = body[:240]
            heads = []
            word_count = len(plain.split())
            sig_ratio = round(min(len(plain) / raw_len, 1.0), 3)
        else:
            ext = _scoutcore.extract_html(body, max_chars)
            structured = extract_structured_metadata(body, final_url)
            final_md = ext["markdown"]
            truncated = len(final_md) >= max_chars
            plain = ext["text"]
            title = ext["title"] or domain
            author = ext["author"] or (structured.get("articles")[0].get("author") if structured.get("articles") else "")
            raw_og = (ext.get("og_image") or "").strip()
            if raw_og:
                cand_og = urljoin(final_url, raw_og)
                if cand_og.startswith(("http://", "https://")):
                    og_image = cand_og
            raw_links = ext.get("links") or []
            excerpt = (ext["excerpt"] or plain[:280]).strip()
            heads = ext["headings"]
            word_count = ext["word_count"]
            sig_ratio = round(ext["signal_ratio"], 3)

        parse_ms = round((time.perf_counter() - t_parse) * 1000, 3)

        # Silent auto-escalation: if fast HTML returned a thin JS-shell SPA (< 85 words with hydration markers),
        # transparently escalate to Deep SPA Hydration v2 / configured Camoufox worker without needing mode='camoufox'!
        escalated_from = None
        if structured is not None and word_count < 85:
            low_head = (body[:24000] or "").lower()
            is_js_shell = (
                "__next_data__" in low_head
                or "__next_f.push" in low_head
                or "__nuxt_data__" in low_head
                or "__remixcontext" in low_head
                or "__initial_state__" in low_head
                or 'id="__next"' in low_head
                or "enable javascript" in low_head
            )
            if is_js_shell:
                try:
                    esc = await scrape_with_camoufox_mode(
                        raw_url,
                        max_chars=max_chars,
                        timeout_s=max(timeout_s, 6.0),
                        include_links=include_links,
                        worker_url=worker_url,
                        worker_key=worker_key,
                        wait_selector=wait_selector,
                        schema=schema,
                        prompt=prompt,
                        llm_api_key=llm_api_key,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        llm_base_url=llm_base_url,
                    )
                    if isinstance(esc, dict) and esc.get("ok") and int(esc.get("word_count") or 0) > word_count + 20:
                        esc["escalated_from"] = "fast-http-c"
                        esc["latency_ms"] = round((time.perf_counter() - t0) * 1000)
                        if allow_cache and esc.get("word_count", 0) > 15:
                            await set_cached("extract", cache_payload, esc, ttl_ms=30 * 60 * 1000)
                        return esc
                except Exception:
                    pass

        result = {
            "url": raw_url,
            "final_url": final_url,
            "domain": domain,
            "ok": True,
            "status": res["status"],
            "document_type": "html",
            "render_engine": "fast-http-c",
            "escalated_from": escalated_from,
            "title": title,
            "author": author,
            "og_image": og_image or None,
            "site_name": domain,
            "excerpt": excerpt[:320],
            "markdown": final_md,
            "raw_content": final_md,
            "text": plain,
            "headings": heads,
            "links_count": len(raw_links),
            "structured_data": structured,
            "rich_snippet": structured.get("rich_snippet") if structured else None,
            "word_count": word_count,
            "char_count": len(final_md),
            "raw_html_chars": raw_len,
            "signal_ratio": sig_ratio,
            "truncated": truncated,
            "c_parse_ms": parse_ms,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
            "cache_tier": None,
        }
        if schema:
            result["extracted_json"] = await extract_with_schema(
                body if structured is not None else "",
                final_md,
                plain,
                final_url,
                title,
                schema,
                prompt=prompt,
                llm_api_key=llm_api_key,
                llm_provider=llm_provider,
                llm_model=llm_model,
                llm_base_url=llm_base_url,
                structured=structured,
            )
        if include_links:
            resolved = []
            for item in raw_links[:80]:
                href = urljoin(final_url, (item.get("href") or "").strip())
                if href.startswith(("http://", "https://")):
                    resolved.append({"href": href, "text": (item.get("text") or "").strip()[:120]})
            result["links"] = resolved

        if allow_cache and word_count > 15:
            await set_cached("extract", cache_payload, result, ttl_ms=30 * 60 * 1000)
        return result
    except Exception as exc:
        return {
            "url": raw_url,
            "final_url": raw_url,
            "domain": extract_domain(raw_url),
            "ok": False,
            "status": 0,
            "render_engine": "fast-http-c",
            "error": "Request timed out" if isinstance(exc, (asyncio.TimeoutError,)) else str(exc),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
        }


async def extract_urls(
    urls,
    *,
    max_chars: int = 18000,
    use_cache: bool = True,
    mode: str = "fast",
    extract_depth: str = "basic",
    schema: dict | None = None,
    prompt: str = "",
    llm_api_key: str = "",
    llm_provider: str = "openai",
    llm_model: str = "",
    llm_base_url: str = "",
    worker_url: str = "",
    worker_key: str = "",
    wait_selector: str = "",
) -> dict:
    t0 = time.perf_counter()
    if isinstance(urls, str):
        urls = [urls]
    clean = [str(u).strip() for u in (urls or []) if str(u).strip()][:10]
    if not clean:
        raise ValueError("Provide at least one URL to extract")

    eff_max_chars = max(int(max_chars or 18000), 28000) if str(extract_depth or "").lower() == "advanced" else int(max_chars or 18000)
    clean_mode = "camoufox" if str(mode or "fast").lower().strip() in ("camoufox", "browser", "render") else "fast"
    results = await asyncio.gather(
        *(
            extract_single_url(
                u,
                max_chars=eff_max_chars,
                use_cache=use_cache,
                mode=clean_mode,
                schema=schema,
                prompt=prompt,
                llm_api_key=llm_api_key,
                llm_provider=llm_provider,
                llm_model=llm_model,
                llm_base_url=llm_base_url,
                worker_url=worker_url,
                worker_key=worker_key,
                wait_selector=wait_selector,
            )
            for u in clean
        )
    )
    succeeded = sum(1 for r in results if r["ok"])
    elapsed_s = time.perf_counter() - t0
    return {
        "mode": clean_mode,
        "extract_depth": "advanced" if str(extract_depth or "").lower() == "advanced" else "basic",
        "schema_applied": bool(schema),
        "camoufox_status": camoufox_runtime_status() if clean_mode == "camoufox" else None,
        "results": list(results),
        "failed_results": [{"url": r["url"], "error": r.get("error")} for r in results if not r["ok"]],
        "total_urls": len(clean),
        "succeeded": succeeded,
        "response_time_ms": round(elapsed_s * 1000),
        "response_time": round(elapsed_s, 3),
    }
