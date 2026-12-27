"""Camoufox & Smart SPA/Hydration scraping adapter for /api/extract (mode='camoufox').

- If the `camoufox` package + Firefox binary are installed locally (e.g. local dev / upgraded
  custom-container Cloud Run with 2Gi+ RAM) OR `CAMOUFOX_WORKER_URL` is set, uses Camoufox to
  render legitimate public JS-rendered pages and feeds rendered DOM into `_scoutcore.extract_html`.
- On serverless Starter Tier (`--no-build` Python 3.13, where headless Firefox binaries exceed
  the 250 MiB / no-Dockerfile limit), automatically uses fast SPA Hydration Extraction
  (`__NEXT_DATA__`, `__NUXT__`, JSON-LD `application/ld+json`, OpenGraph + C readability) to
  extract structured content from modern JS web apps without needing a browser binary.
- Strictly refuses to bypass CAPTCHAs or anti-bot challenges (detects and reports them cleanly).
"""
import asyncio
import importlib.util
import json
import os
import re
import time

import _scoutcore
from .security import safe_fetch, normalize_url, extract_domain, validate_public_url, get_http_client

_NEXT_DATA_RE = re.compile(r'<script[^>]+id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.I | re.S)
_JSON_LD_RE = re.compile(r'<script[^>]+type="application/ld\+json"[^>]*>(.*?)</script>', re.I | re.S)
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
        engine = "spa-hydration-fallback"
    return {
        "camoufox_installed": installed,
        "remote_worker_configured": bool(worker_url),
        "active_engine": engine,
        "mode_note": (
            None
            if (installed or worker_url)
            else "Smart SPA Hydration (__NEXT_DATA__ & JSON-LD) + C Readability is active. Attach CAMOUFOX_WORKER_URL or deploy in a browser-enabled container (2 GiB+ RAM) to activate full headless Firefox rendering."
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
    if depth > 8 or len(out) >= 120:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if 35 <= len(s) <= 2000 and not s.startswith(("http://", "https://", "/", "{", "[")) and " " in s:
            out.append(s)
    elif isinstance(obj, dict):
        priority_keys = ("title", "name", "headline", "description", "articleBody", "body", "content", "summary", "text")
        for k in priority_keys:
            if k in obj:
                _collect_strings_from_json(obj[k], out, depth + 1)
        for k, v in obj.items():
            if k not in priority_keys and k not in ("buildId", "assetPrefix", "gssp", "scriptLoader", "image", "images"):
                _collect_strings_from_json(v, out, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:30]:
            _collect_strings_from_json(item, out, depth + 1)


def _extract_hydration_payloads(html_text: str) -> tuple[list[str], list[dict]]:
    """Pull structured JSON-LD & Next.js __NEXT_DATA__ hydration text from JS-heavy pages."""
    structured_texts: list[str] = []
    json_ld_items: list[dict] = []

    for m in _JSON_LD_RE.finditer(html_text):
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

    m_next = _NEXT_DATA_RE.search(html_text)
    if m_next:
        try:
            parsed = json.loads(m_next.group(1).strip())
            page_props = (parsed.get("props") or {}).get("pageProps") or parsed
            _collect_strings_from_json(page_props, structured_texts)
        except Exception:
            pass

    # Deduplicate preserving order
    deduped = list(dict.fromkeys(structured_texts))
    return deduped, json_ld_items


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


async def _render_via_remote_worker(worker_url: str, url: str, timeout_s: float = 15.0) -> tuple[str, str, int]:
    client = get_http_client()
    headers = {"Content-Type": "application/json"}
    worker_key = os.environ.get("CAMOUFOX_WORKER_KEY", "").strip()
    if worker_key:
        headers["X-Worker-Key"] = worker_key
    resp = await client.post(
        f"{worker_url}/render",
        json={"url": url, "timeout_s": timeout_s},
        headers=headers,
        timeout=timeout_s + 3.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Camoufox worker HTTP {resp.status_code}")
    data = resp.json()
    return data.get("final_url") or url, data.get("html") or "", int(data.get("status") or 200)


async def scrape_with_camoufox_mode(
    raw_url: str, *, max_chars: int = 18000, timeout_s: float = 8.0, include_links: bool = False
) -> dict:
    t0 = time.perf_counter()
    normalized = normalize_url(raw_url)
    await validate_public_url(normalized)

    render_engine = "spa-hydration-fallback"
    worker_url = get_camoufox_worker_url()
    final_url = normalized
    html_text = ""
    status = 200

    try:
        if is_camoufox_installed():
            final_url, html_text, status = await _render_via_local_camoufox(normalized, timeout_s=min(timeout_s + 4.0, 15.0))
            render_engine = "camoufox-local"
        elif worker_url:
            final_url, html_text, status = await _render_via_remote_worker(worker_url, normalized, timeout_s=min(timeout_s + 4.0, 15.0))
            render_engine = "camoufox-remote-worker"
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
        hydration_texts, json_ld = _extract_hydration_payloads(html_text)

        markdown = ext["markdown"]
        plain = ext["text"]
        word_count = ext["word_count"]
        raw_og = (ext.get("og_image") or "").strip()
        og_image = ""
        if raw_og:
            from urllib.parse import urljoin
            cand_og = urljoin(final_url, raw_og)
            if cand_og.startswith(("http://", "https://")):
                og_image = cand_og

        # Enrich thin SPA shells with extracted Next.js / JSON-LD structured content
        hydration_used = False
        if hydration_texts and (word_count < 120 or len(hydration_texts) >= 3):
            extra_block = "\n\n".join(hydration_texts[:35])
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
            "json_ld_count": len(json_ld),
            "title": ext["title"] or extract_domain(final_url),
            "author": ext["author"],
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
                else "Smart SPA Hydration (__NEXT_DATA__ & JSON-LD) + C Readability extracted this page (configure CAMOUFOX_WORKER_URL or a headless browser container for full Firefox JS execution)."
            ),
        }
        if include_links:
            from urllib.parse import urljoin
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
