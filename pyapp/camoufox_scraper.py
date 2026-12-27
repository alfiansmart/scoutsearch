"""Camoufox & Deep SPA Hydration v2 scraping adapter for /api/extract (mode='camoufox').

- If `camoufox` + Firefox binary are installed locally OR `CAMOUFOX_WORKER_URL` (or a validated
  per-request `worker_url`) is configured, delegates full JS rendering to the Camoufox browser
  worker and feeds the rendered DOM into `_scoutcore.extract_html` + Schema.org structured extractor.
- On serverless Starter Tier (`--no-build` Python 3.13, where headless Firefox binaries exceed
  Starter Tier limits), runs **Deep SPA Hydration v2**: extracts structured data from Next.js Pages
  (`__NEXT_DATA__`), Next.js App Router RSC (`self.__next_f.push`), Nuxt 3 (`__NUXT_DATA__`),
  Remix (`__remixContext`), Apollo/Redux (`__INITIAL_STATE__`), and Schema.org JSON-LD.
- Strictly refuses to bypass CAPTCHAs or anti-bot challenges (detects and reports them cleanly).
"""
import asyncio
import importlib.util
import json
import os
import re
import time
from urllib.parse import urljoin, urlparse

import _scoutcore
from .security import safe_fetch, normalize_url, extract_domain, validate_public_url, get_http_client
from .structured import extract_structured_metadata, extract_with_schema

_NEXT_DATA_RE = re.compile(r'<script[^>]+id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>', re.I | re.S)
_NUXT_DATA_RE = re.compile(r'<script[^>]+id=["\']__NUXT_DATA__["\'][^>]*>(.*?)</script>', re.I | re.S)
_NEXT_RSC_RE = re.compile(r'self\.__next_f\.push\(\s*\[\s*\d+\s*,\s*"((?:[^"\\]|\\.)*)"\s*\]\s*\)', re.S)
_REMIX_RE = re.compile(r'window\.__remixContext\s*=\s*(\{.*?\})\s*;?\s*</script>', re.I | re.S)
_INIT_STATE_RE = re.compile(
    r'window\.__(?:INITIAL_STATE|APOLLO_STATE|PRELOADED_STATE)__\s*=\s*(\{.*?\})\s*;?\s*</script>',
    re.I | re.S,
)
_JSON_LD_RE = re.compile(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S)

_BOT_GATE_MARKERS = (
    "cf-turnstile",
    "challenges.cloudflare.com",
    "g-recaptcha",
    "h-captcha",
    "verify you are human",
    "checking your browser before accessing",
    "just a moment...",
)


def is_camoufox_installed() -> bool:
    return importlib.util.find_spec("camoufox") is not None


def get_camoufox_worker_url() -> str:
    return os.environ.get("CAMOUFOX_WORKER_URL", "").strip().rstrip("/")


def camoufox_runtime_status() -> dict:
    installed = is_camoufox_installed()
    worker_url = get_camoufox_worker_url()
    if installed:
        engine = "camoufox-local"
    elif worker_url:
        engine = "camoufox-remote-worker"
    else:
        engine = "deep-spa-hydration-v2"
    return {
        "camoufox_installed": installed,
        "remote_worker_configured": bool(worker_url),
        "remote_worker_host": urlparse(worker_url).hostname if worker_url else None,
        "active_engine": engine,
        "hydration_frameworks": ["Next.js __NEXT_DATA__", "Next.js App Router RSC", "Nuxt 3", "Remix", "Apollo/Redux", "Schema.org JSON-LD"],
        "mode_note": (
            None
            if (installed or worker_url)
            else "Deep SPA Hydration v2 (Next.js RSC/__NEXT_DATA__, Nuxt 3, Remix, Apollo & Schema.org JSON-LD) + C99 Readability is active. Connect a Camoufox Docker worker URL (or upgrade from Starter Tier to deploy camoufox-worker on Cloud Run) for full headless Firefox JS execution."
        ),
    }


def _detect_bot_gate(status: int, html_text: str) -> str | None:
    low = (html_text[:8000] or "").lower()
    for marker in _BOT_GATE_MARKERS:
        if marker in low:
            return f"Target site presented an anti-bot/CAPTCHA gate ({marker}); automated bypass is not performed."
    if status in (403, 429) and ("captcha" in low or "cloudflare" in low or "access denied" in low):
        return f"Target site blocked automated access (HTTP {status})."
    return None


def _collect_strings_from_json(obj, out: list[str], depth: int = 0) -> None:
    if depth > 8 or len(out) >= 140:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if (
            32 <= len(s) <= 2200
            and not s.startswith(("http://", "https://", "/", "{", "[", "function(", "webpack"))
            and " " in s
            and not re.match(r"^[A-Za-z0-9+/=_-]{40,}$", s)
        ):
            out.append(s)
    elif isinstance(obj, dict):
        priority_keys = ("title", "name", "headline", "description", "articleBody", "body", "content", "summary", "text", "excerpt")
        for k in priority_keys:
            if k in obj:
                _collect_strings_from_json(obj[k], out, depth + 1)
        skip_keys = ("buildId", "assetPrefix", "gssp", "scriptLoader", "image", "images", "__N_SSP", "chunks", "runtimeConfig")
        for k, v in obj.items():
            if k not in priority_keys and k not in skip_keys:
                _collect_strings_from_json(v, out, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:35]:
            _collect_strings_from_json(item, out, depth + 1)


def _extract_rsc_strings(html_text: str, out: list[str]) -> bool:
    """Extract readable text payloads from Next.js App Router self.__next_f.push chunks."""
    found_any = False
    for m in _NEXT_RSC_RE.finditer(html_text[:450000]):
        if len(out) >= 140:
            break
        raw_escaped = m.group(1)
        if len(raw_escaped) < 40:
            continue
        try:
            decoded = json.loads(f'"{raw_escaped}"')
        except Exception:
            continue
        # Pull long quoted prose strings inside RSC JSON payload frames
        for sm in re.finditer(r'"((?:[^"\\]|\\.){36,1500})"', decoded):
            try:
                cand = json.loads(f'"{sm.group(1)}"').strip()
            except Exception:
                continue
            if (
                " " in cand
                and not cand.startswith(("http://", "https://", "/", "$", "{", "["))
                and sum(ch.isalpha() for ch in cand) >= len(cand) * 0.55
            ):
                out.append(cand)
                found_any = True
                if len(out) >= 140:
                    break
    return found_any


def _extract_hydration_payloads(html_text: str) -> tuple[list[str], list[dict], list[str]]:
    """Deep SPA Hydration v2: pull Next.js Pages/RSC, Nuxt 3, Remix, Apollo/Redux & JSON-LD."""
    structured_texts: list[str] = []
    json_ld_items: list[dict] = []
    sources_used: list[str] = []

    for m in _JSON_LD_RE.finditer(html_text[:300000]):
        raw = m.group(1).strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                json_ld_items.append(parsed)
                _collect_strings_from_json(parsed, structured_texts)
            elif isinstance(parsed, list):
                for entry in parsed[:5]:
                    if isinstance(entry, dict):
                        json_ld_items.append(entry)
                        _collect_strings_from_json(entry, structured_texts)
        except Exception:
            continue
    if json_ld_items:
        sources_used.append("json_ld")

    m_next = _NEXT_DATA_RE.search(html_text)
    if m_next:
        try:
            parsed = json.loads(m_next.group(1).strip())
            page_props = (parsed.get("props") or {}).get("pageProps") or parsed
            before = len(structured_texts)
            _collect_strings_from_json(page_props, structured_texts)
            if len(structured_texts) > before:
                sources_used.append("next_data")
        except Exception:
            pass

    if _extract_rsc_strings(html_text, structured_texts):
        sources_used.append("next_rsc")

    m_nuxt = _NUXT_DATA_RE.search(html_text)
    if m_nuxt:
        try:
            parsed = json.loads(m_nuxt.group(1).strip())
            before = len(structured_texts)
            _collect_strings_from_json(parsed, structured_texts)
            if len(structured_texts) > before:
                sources_used.append("nuxt_data")
        except Exception:
            pass

    m_remix = _REMIX_RE.search(html_text)
    if m_remix:
        try:
            parsed = json.loads(m_remix.group(1).strip())
            before = len(structured_texts)
            _collect_strings_from_json(parsed, structured_texts)
            if len(structured_texts) > before:
                sources_used.append("remix_context")
        except Exception:
            pass

    m_init = _INIT_STATE_RE.search(html_text)
    if m_init:
        try:
            parsed = json.loads(m_init.group(1).strip())
            before = len(structured_texts)
            _collect_strings_from_json(parsed, structured_texts)
            if len(structured_texts) > before:
                sources_used.append("initial_state")
        except Exception:
            pass

    deduped = list(dict.fromkeys(structured_texts))
    return deduped, json_ld_items, sources_used


async def probe_camoufox_worker(worker_url: str = "", worker_key: str = "") -> dict:
    """Safely probe a Camoufox render worker's /health endpoint."""
    target = (worker_url or get_camoufox_worker_url()).strip().rstrip("/")
    if not target:
        return {
            "ok": False,
            "connected": False,
            "error": "No Camoufox worker URL configured",
            "status": camoufox_runtime_status(),
        }
    try:
        parsed = urlparse(target)
        if parsed.scheme not in ("https", "http"):
            raise ValueError("Worker URL must start with https:// or http://")
        await validate_public_url(target)
    except Exception as exc:
        return {"ok": False, "connected": False, "error": f"Invalid worker URL: {exc}"}

    client = get_http_client()
    t0 = time.perf_counter()
    try:
        headers = {}
        eff_key = (worker_key or os.environ.get("CAMOUFOX_WORKER_KEY", "")).strip()
        if eff_key:
            headers["X-Worker-Key"] = eff_key
        resp = await client.get(f"{target}/health", headers=headers, timeout=5.0)
        ms = round((time.perf_counter() - t0) * 1000)
        if resp.status_code != 200:
            return {"ok": False, "connected": False, "status_code": resp.status_code, "latency_ms": ms, "error": f"Worker returned HTTP {resp.status_code}"}
        data = resp.json()
        return {
            "ok": bool(data.get("ok")),
            "connected": True,
            "worker_host": parsed.hostname,
            "service": data.get("service", "camoufox-worker"),
            "version": data.get("version", ""),
            "auth_enabled": bool(data.get("auth_enabled")),
            "latency_ms": ms,
        }
    except Exception as exc:
        return {
            "ok": False,
            "connected": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": f"Could not reach worker: {type(exc).__name__}",
        }


async def _render_via_local_camoufox(url: str, timeout_s: float = 12.0) -> tuple[str, str, int]:
    """Render public JS page using native Camoufox when installed in a full container."""
    from camoufox.async_api import AsyncCamoufox  # type: ignore

    async with AsyncCamoufox(headless=True) as browser:
        page = await browser.new_page()
        resp = await page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_s * 1000))
        await asyncio.sleep(0.8)
        html_content = await page.content()
        final_url = page.url
        status = resp.status if resp else 200
        return final_url, html_content, status


async def _render_via_remote_worker(
    worker_url: str,
    url: str,
    timeout_s: float = 15.0,
    *,
    worker_key: str = "",
    wait_selector: str = "",
) -> tuple[str, str, int]:
    clean_worker = worker_url.strip().rstrip("/")
    await validate_public_url(clean_worker)
    client = get_http_client()
    headers = {"Content-Type": "application/json"}
    eff_key = (worker_key or os.environ.get("CAMOUFOX_WORKER_KEY", "")).strip()
    if eff_key:
        headers["X-Worker-Key"] = eff_key
    body: dict = {"url": url, "timeout_s": timeout_s}
    if wait_selector:
        body["wait_selector"] = wait_selector[:120]
    resp = await client.post(
        f"{clean_worker}/render",
        json=body,
        headers=headers,
        timeout=timeout_s + 4.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Camoufox worker HTTP {resp.status_code}")
    data = resp.json()
    return data.get("final_url") or url, data.get("html") or "", int(data.get("status") or 200)


async def scrape_with_camoufox_mode(
    raw_url: str,
    *,
    max_chars: int = 18000,
    timeout_s: float = 8.0,
    include_links: bool = False,
    worker_url: str = "",
    worker_key: str = "",
    wait_selector: str = "",
    schema: dict | None = None,
    prompt: str = "",
    llm_api_key: str = "",
    llm_provider: str = "openai",
    llm_model: str = "",
    llm_base_url: str = "",
) -> dict:
    t0 = time.perf_counter()
    normalized = normalize_url(raw_url)
    await validate_public_url(normalized)

    render_engine = "deep-spa-hydration-v2"
    eff_worker_url = (worker_url or get_camoufox_worker_url()).strip().rstrip("/")
    final_url = normalized
    html_text = ""
    status = 200

    try:
        if eff_worker_url:
            final_url, html_text, status = await _render_via_remote_worker(
                eff_worker_url,
                normalized,
                timeout_s=min(timeout_s + 4.0, 16.0),
                worker_key=worker_key,
                wait_selector=wait_selector,
            )
            render_engine = "camoufox-remote-worker"
        elif is_camoufox_installed():
            final_url, html_text, status = await _render_via_local_camoufox(normalized, timeout_s=min(timeout_s + 4.0, 15.0))
            render_engine = "camoufox-local"
        else:
            res = await safe_fetch(
                normalized,
                timeout_s=timeout_s,
                max_bytes=2_500_000,
                headers={
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Sec-Fetch-Dest": "document",
                    "Sec-Fetch-Mode": "navigate",
                    "Sec-Fetch-Site": "none",
                },
            )
            final_url = res["url"]
            html_text = res["text"]
            status = res["status"]

        bot_reason = _detect_bot_gate(status, html_text)
        if bot_reason:
            return {
                "url": raw_url,
                "final_url": final_url,
                "domain": extract_domain(final_url),
                "ok": False,
                "status": status,
                "blocked_by_bot_check": True,
                "render_engine": render_engine,
                "error": bot_reason,
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "cache_hit": False,
            }

        if not (200 <= status < 300):
            return {
                "url": raw_url,
                "final_url": final_url,
                "domain": extract_domain(final_url),
                "ok": False,
                "status": status,
                "render_engine": render_engine,
                "error": f"HTTP {status}",
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "cache_hit": False,
            }

        t_parse = time.perf_counter()
        ext = _scoutcore.extract_html(html_text, max_chars)
        hydration_texts, json_ld, hydration_sources = _extract_hydration_payloads(html_text)
        structured = extract_structured_metadata(html_text, final_url)

        markdown = ext["markdown"]
        plain = ext["text"]
        word_count = ext["word_count"]
        raw_og = (ext.get("og_image") or "").strip()
        og_image = ""
        if raw_og:
            cand_og = urljoin(final_url, raw_og)
            if cand_og.startswith(("http://", "https://")):
                og_image = cand_og

        # Enrich thin SPA shells with extracted Next.js / Nuxt / Remix / JSON-LD structured content
        hydration_used = False
        if hydration_texts and (word_count < 160 or len(hydration_texts) >= 3):
            extra_block = "\n\n".join(hydration_texts[:40])
            if extra_block and extra_block[:80] not in plain:
                hydration_used = True
                combined_md = (
                    f"{markdown}\n\n## Structured Page Data\n\n{extra_block}"
                    if markdown.strip()
                    else extra_block
                )[:max_chars]
                markdown = combined_md
                plain = (f"{plain}\n\n{extra_block}" if plain.strip() else extra_block)[:max_chars]
                word_count = len(plain.split())

        c_parse_ms = round((time.perf_counter() - t_parse) * 1000, 3)
        raw_len = max(len(html_text), 1)
        raw_links = ext.get("links") or []

        payload = {
            "url": raw_url,
            "final_url": final_url,
            "domain": extract_domain(final_url),
            "ok": True,
            "status": status,
            "document_type": "html",
            "render_engine": render_engine,
            "hydration_extracted": hydration_used,
            "hydration_sources": hydration_sources,
            "json_ld_count": len(json_ld),
            "structured_data": structured,
            "rich_snippet": structured.get("rich_snippet"),
            "title": ext["title"] or extract_domain(final_url),
            "author": ext["author"] or (structured.get("articles")[0].get("author") if structured.get("articles") else ""),
            "og_image": og_image or None,
            "site_name": extract_domain(final_url),
            "excerpt": (ext["excerpt"] or plain[:280]).strip()[:320],
            "markdown": markdown,
            "raw_content": markdown,
            "text": plain,
            "headings": ext["headings"],
            "links_count": len(raw_links),
            "word_count": word_count,
            "char_count": len(markdown),
            "raw_html_chars": raw_len,
            "signal_ratio": round(min(len(plain) / raw_len, 1.0), 3),
            "truncated": len(markdown) >= max_chars,
            "c_parse_ms": c_parse_ms,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
            "cache_tier": None,
            "camoufox_note": (
                None
                if render_engine.startswith("camoufox-")
                else "Deep SPA Hydration v2 (Next.js RSC/__NEXT_DATA__, Nuxt 3, Remix, Apollo & Schema.org JSON-LD) + C99 Readability extracted this page. Connect a Camoufox worker URL for full headless Firefox JS execution."
            ),
        }
        if schema:
            payload["extracted_json"] = await extract_with_schema(
                html_text,
                markdown,
                plain,
                final_url,
                payload["title"],
                schema,
                prompt=prompt,
                llm_api_key=llm_api_key,
                llm_provider=llm_provider,
                llm_model=llm_model,
                llm_base_url=llm_base_url,
                structured=structured,
            )
        if include_links:
            resolved_links = []
            for item in raw_links[:80]:
                href = urljoin(final_url, (item.get("href") or "").strip())
                if href.startswith(("http://", "https://")):
                    resolved_links.append({"href": href, "text": (item.get("text") or "").strip()[:120]})
            payload["links"] = resolved_links
        return payload
    except Exception as exc:
        return {
            "url": raw_url,
            "final_url": final_url,
            "domain": extract_domain(raw_url),
            "ok": False,
            "status": 0,
            "render_engine": render_engine,
            "error": str(exc),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
        }
