"""Fast Live Autocomplete / Typeahead Suggestions (GET /api/suggest, v7.0).

Combines an instant 0 ms in-memory LRU cache (10-min TTL) with fast concurrent
Google Suggest + Wikipedia OpenSearch fallback (<= 750 ms timeout) and operator hints.
"""
import asyncio
from collections import OrderedDict
import time
from urllib.parse import quote_plus

import _scoutcore
from .security import get_http_client, BROWSER_UA, BOT_UA

_SUGGEST_CACHE: OrderedDict[str, tuple[float, list[str], str]] = OrderedDict()
_MAX_CACHE = 400
_TTL_S = 600.0

_OPERATOR_HINTS = [
    {"op": "site:", "example": "site:kompas.com ", "desc": "Restrict to a specific domain"},
    {"op": "filetype:pdf", "example": "filetype:pdf ", "desc": "Find PDF documents & papers"},
    {"op": "\"...\"", "example": "\"exact phrase\" ", "desc": "Enforce exact phrase match"},
    {"op": "-term", "example": "-pinterest ", "desc": "Exclude a word or domain"},
]


async def get_autocomplete_suggestions(query: str, *, country: str = "auto", limit: int = 8) -> dict:
    t0 = time.perf_counter()
    q = (query or "").strip()
    limit = max(1, min(int(limit or 8), 10))
    if not q or len(q) < 2:
        return {
            "query": q,
            "suggestions": [],
            "operator_hints": _OPERATOR_HINTS,
            "source": "none",
            "cache_hit": False,
            "latency_ms": 0,
        }

    # Skip external suggest if user is actively typing an operator prefix like "site:"
    if q.endswith(":") or q.endswith("\""):
        return {
            "query": q,
            "suggestions": [],
            "operator_hints": _OPERATOR_HINTS,
            "source": "operator",
            "cache_hit": False,
            "latency_ms": 0,
        }

    lang_info = _scoutcore.detect_language(q)
    hl = "id" if (country == "id" or (country == "auto" and lang_info.get("is_regional_id"))) else "en"
    cache_key = f"{hl}:{q.lower()}"
    now = time.monotonic()

    cached = _SUGGEST_CACHE.get(cache_key)
    if cached and cached[0] > now:
        _SUGGEST_CACHE.move_to_end(cache_key)
        return {
            "query": q,
            "suggestions": cached[1][:limit],
            "source": cached[2],
            "cache_hit": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    client = get_http_client()

    async def _google_suggest() -> list[str]:
        try:
            r = await client.get(
                "https://suggestqueries.google.com/complete/search",
                params={"client": "firefox", "hl": hl, "q": q},
                headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
                timeout=0.75,
            )
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list):
                    return [str(s).strip() for s in data[1] if str(s).strip()][:limit]
        except Exception:
            pass
        return []

    async def _wiki_suggest() -> list[str]:
        try:
            r = await client.get(
                f"https://{hl}.wikipedia.org/w/api.php",
                params={"action": "opensearch", "search": q, "limit": min(limit, 6), "format": "json"},
                headers={"User-Agent": BOT_UA},
                timeout=0.75,
            )
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list):
                    return [str(s).strip() for s in data[1] if str(s).strip()][:limit]
        except Exception:
            pass
        return []

    g_list, w_list = await asyncio.gather(_google_suggest(), _wiki_suggest())
    source = "google-suggest" if g_list else ("wikipedia-opensearch" if w_list else "none")
    merged: list[str] = []
    seen: set[str] = {q.lower()}
    for item in g_list + w_list:
        low = item.lower()
        if low not in seen:
            seen.add(low)
            merged.append(item)
        if len(merged) >= limit:
            break

    if merged:
        _SUGGEST_CACHE[cache_key] = (now + _TTL_S, merged, source)
        if len(_SUGGEST_CACHE) > _MAX_CACHE:
            _SUGGEST_CACHE.popitem(last=False)

    return {
        "query": q,
        "suggestions": merged,
        "source": source,
        "cache_hit": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
