import asyncio
import base64
from datetime import datetime, timezone
import html as html_lib
import json
import re
import time
from urllib.parse import quote_plus, urlparse, parse_qs, unquote, urljoin
import xml.etree.ElementTree as ET

import _scoutcore
from .security import safe_fetch, normalize_url, extract_domain, get_http_client, get_http1_client, BROWSER_UA
from .cache import get_cached, set_cached
from .extractor import extract_single_url
from .structured import extract_structured_metadata
from .knowledge import build_knowledge_and_cards, fetch_knowledge_panel
from .circuit import should_skip_engine, record_engine_outcome
from .navboost import (
    refresh_signals_if_needed,
    get_domain_authority,
    is_domain_blocked,
    get_signals_version,
)

_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

_BING_ALGO_SPLIT_RE = re.compile(r'<li[^>]+class=["\'][^"\']*b_algo[^"\']*["\'][^>]*>', re.IGNORECASE)
_BING_LINK_RE = re.compile(r'<h2[^>]*>.*?<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
_BING_SNIP_RE = re.compile(r'<p[^>]*>(.*?)</p>', re.IGNORECASE | re.DOTALL)

_DDG_LINK_RE = re.compile(
    r'<a[^>]+class=["\'][^"\']*result__a[^"\']*["\'][^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIP_RE = re.compile(
    r'class=["\'][^"\']*result__snippet[^"\']*["\'][^>]*>(.*?)</(?:a|div|span)>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_LITE_LINK_RE = re.compile(
    r'<a[^>]+class=["\'][^"\']*result-link[^"\']*["\'][^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_LITE_SNIP_RE = re.compile(
    r'<td[^>]+class=["\'][^"\']*result-snippet[^"\']*["\'][^>]*>(.*?)</td>',
    re.IGNORECASE | re.DOTALL,
)
_YAHOO_RU_LINK_RE = re.compile(
    r'<a[^>]+href="(https?://[^"]*?/RU=[^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_YT_VIDEO_RE = re.compile(
    r'"videoRenderer":\{"videoId":"([a-zA-Z0-9_-]{11})".*?"title":\{"runs":\[\{"text":"((?:[^"\\]|\\.)+)"\}\]',
)

_ddg_pace_lock = asyncio.Lock()
_ddg_last_req_ts: float = 0.0

_LOGIN_SPAM_DOMAINS = {
    "drive.google.com",
    "https.drive.google.com",
    "accounts.google.com",
    "login.live.com",
    "login.microsoftonline.com",
}

_CONV_QUERY_WORDS = {
    "apa", "bagaimana", "berapa", "mengapa", "kenapa", "siapa", "dimana", "kapan",
    "cara", "harga", "review", "perbedaan", "rekomendasi",
    "what", "how", "why", "where", "when", "who", "best", "compare", "difference", "tutorial", "versus", "vs",
}


def _clean_html_text(raw: str) -> str:
    if not raw:
        return ""
    stripped = _TAG_STRIP_RE.sub(" ", raw)
    return _WS_RE.sub(" ", html_lib.unescape(stripped)).strip()


def _decode_bing_url(href: str) -> str:
    href = html_lib.unescape(href.strip())
    if "bing.com/ck/a" in href:
        try:
            qs = parse_qs(urlparse(href).query)
            u = (qs.get("u") or [""])[0]
            if u.startswith("a1"):
                b64 = u[2:]
                b64 += "=" * ((4 - len(b64) % 4) % 4)
                decoded = base64.urlsafe_b64decode(b64).decode("utf-8", errors="ignore")
                if decoded.startswith("http"):
                    return decoded
        except Exception:
            pass
    return href if href.startswith("http") else ""


def _parse_bing_html(html_text: str, limit: int) -> list[dict]:
    """Parse Bing b_algo blocks resiliently even when nested <li> elements appear inside a result."""
    results = []
    seen = set()
    parts = _BING_ALGO_SPLIT_RE.split(html_text)
    for blk in parts[1:]:
        # Clip block at next top-level sibling result container or list end
        end_idx = blk.find("</ol>")
        if end_idx != -1:
            blk = blk[:end_idx]
        chunk = blk[:5000]
        link_m = _BING_LINK_RE.search(chunk)
        if not link_m:
            continue
        url = _decode_bing_url(link_m.group(1))
        title = _clean_html_text(link_m.group(2))
        if not url or not title or url in seen or "bing.com" in extract_domain(url):
            continue
        snip_m = _BING_SNIP_RE.search(chunk)
        snippet = _clean_html_text(snip_m.group(1)) if snip_m else ""
        seen.add(url)
        results.append(
            {"title": title, "url": url, "snippet": snippet, "engine": "bing_web", "engineRank": len(results) + 1}
        )
        if len(results) >= limit:
            break
    return results


def _is_valid_spell_correction(orig: str, sug: str) -> bool:
    """Accept an OpenSearch suggestion only when it closely matches the original query (spell fix, not topic drift)."""
    a = _WS_RE.sub(" ", (orig or "").strip().lower())
    b = _WS_RE.sub(" ", (sug or "").strip().lower())
    if not a or not b or a == b:
        return False
    # Character bigram Dice similarity >= 0.55 prevents unrelated completions
    def _bigrams(s: str) -> set[str]:
        return {s[i : i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}

    ba, bb = _bigrams(a), _bigrams(b)
    dice = (2.0 * len(ba & bb)) / max(len(ba) + len(bb), 1)
    return dice >= 0.55


async def _fetch_bing_spell_suggestion(query: str, timeout_s: float = 0.8) -> str | None:
    try:
        res = await safe_fetch(
            f"https://api.bing.com/osjson.aspx?query={quote_plus(query)}",
            timeout_s=timeout_s,
            skip_dns_check=True,
            use_bot_ua=True,
            headers={"Accept": "application/json"},
        )
        if not res["ok"]:
            return None
        parsed = json.loads(res["text"])
        if isinstance(parsed, list) and len(parsed) >= 2 and isinstance(parsed[1], list):
            for candidate in parsed[1][:4]:
                if isinstance(candidate, str) and _is_valid_spell_correction(query, candidate):
                    return candidate.strip()
        return None
    except Exception:
        return None


def _unwrap_ddg_url(href: str) -> str:
    if not href:
        return ""
    href = html_lib.unescape(href.strip())
    if href.startswith("//"):
        href = f"https:{href}"
    try:
        p = urlparse(href)
        qs = parse_qs(p.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
        if "duckduckgo.com" in (p.hostname or ""):
            return ""
        return href if href.startswith("http") else ""
    except Exception:
        return ""


def _unwrap_yahoo_url(href: str) -> str:
    href = html_lib.unescape(href.strip())
    m = re.search(r"/RU=([^/]+)/", href)
    if m:
        decoded = unquote(m.group(1))
        if decoded.startswith("http") and "yahoo.com" not in extract_domain(decoded):
            return decoded
    return ""


def _distill_query(query: str, max_terms: int = 3) -> str:
    kws = _scoutcore.extract_keywords(query, query, max_terms)
    if kws:
        return " ".join(kws[:max_terms])
    toks = _scoutcore.tokenize(query)
    return " ".join(toks[:max_terms]) if toks else query


_ID_FILLER_WORDS = {
    "apa", "itu", "dan", "yang", "di", "ke", "dari", "untuk", "dengan", "adalah",
    "ini", "berapa", "bagaimana", "kenapa", "mengapa", "cara", "atau", "juga", "bisa", "pada",
}


def _maybe_build_expanded_query(query: str, include_domains: list[str]) -> str | None:
    """Build a concise entity-focused sub-query for long or conversational queries."""
    if include_domains:
        return None
    words = [w.strip("?.,!\"'()") for w in query.split() if w.strip("?.,!\"'()")]
    if len(words) < 4:
        return None
    is_conversational = len(words) >= 5 or any(w.lower() in _CONV_QUERY_WORDS for w in words)
    if not is_conversational:
        return None
    cleaned = " ".join(w for w in words if w.lower() not in _ID_FILLER_WORDS)
    distilled = _distill_query(cleaned or query, 4).strip()
    if not distilled or len(distilled.split()) < 2:
        return None
    if distilled.lower() == query.strip().lower():
        return None
    return distilled


_TIME_RANGE_MAP = {
    "d": "day", "day": "day", "24h": "day", "1d": "day", "past_day": "day",
    "w": "week", "week": "week", "7d": "week", "past_week": "week",
    "m": "month", "month": "month", "30d": "month", "past_month": "month",
    "y": "year", "year": "year", "365d": "year", "past_year": "year",
    "any": "any", "all": "any", "": "any",
}

_FINANCE_FILLER_WORDS = {
    "stock", "stocks", "share", "shares", "price", "prices", "saham", "harga",
    "earnings", "outlook", "news", "forecast", "today", "hari", "ini", "terbaru",
    "dividend", "dividen", "analysis", "analisis", "chart", "grafik", "market",
    "cap", "ticker", "quote", "quotes", "etf", "live", "kurs", "nilai", "tukar",
    "update", "report", "revenue", "q1", "q2", "q3", "q4", "2025", "2026",
}

_BING_IMG_M_ATTR_RE = re.compile(r'm="(\{[^"]*?murl[^"]*?\})"', re.IGNORECASE)
_BAD_IMG_EXT_RE = re.compile(r"\.(?:svg|ico|gif)(?:\?|$)", re.IGNORECASE)
_BAD_IMG_PATH_RE = re.compile(
    r"(?:favicon|apple-touch-icon|site-icon|sprite|blank\.|spacer|1x1|pixel|gravatar\.com/avatar|default[-_]avatar)",
    re.IGNORECASE,
)
_YT_ID_RE = re.compile(r"(?:youtube\.com/(?:watch\?v=|shorts/|embed/)|youtu\.be/)([a-zA-Z0-9_-]{11})")
_META_OG_IMG_RE_1 = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:image|og:image:secure_url|twitter:image)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_META_OG_IMG_RE_2 = re.compile(
    r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:image|og:image:secure_url|twitter:image)["\']',
    re.IGNORECASE,
)


def _normalize_time_range(time_range: str | None = None, days=None) -> str:
    if time_range is not None and str(time_range).strip():
        key = str(time_range).strip().lower()
        if key in _TIME_RANGE_MAP:
            return _TIME_RANGE_MAP[key]
    if days is not None and str(days).strip() != "":
        try:
            d = float(days)
            if d <= 1:
                return "day"
            if d <= 7:
                return "week"
            if d <= 31:
                return "month"
            return "year"
        except Exception:
            pass
    return "any"


def _clean_finance_query(query: str) -> str:
    """Strip finance filler terms (stock, saham, price, earnings...) so Yahoo Finance Search returns quotes + news."""
    words = [w.strip("?.,!\"'():;") for w in (query or "").split() if w.strip("?.,!\"'():;")]
    kept = [w for w in words if w.lower() not in _FINANCE_FILLER_WORDS]
    if kept:
        return " ".join(kept[:3])
    return _distill_query(query, 2) or query.strip()


def _compute_recency(pub_date: str | None) -> float:
    if not pub_date:
        return 0.0
    try:
        m = re.search(r"(20[12]\d)", str(pub_date))
        if not m:
            return 0.0
        yr = int(m.group(1))
        now_yr = datetime.now(timezone.utc).year
        diff = max(0, now_yr - yr)
        return max(0.0, 1.0 - diff * 0.2)
    except Exception:
        return 0.0


def _is_valid_image_url(url: str) -> bool:
    u = (url or "").strip()
    if not u.startswith("https://"):
        return False
    if _BAD_IMG_EXT_RE.search(u) or _BAD_IMG_PATH_RE.search(u):
        return False
    return True


def _canonical_image_dedup_key(url: str) -> str:
    """Normalize image URLs to catch Wikimedia thumb vs upload duplicates and query-string variants."""
    try:
        p = urlparse((url or "").strip())
        host = (p.hostname or "").lower()
        path = unquote(p.path or "")
        # Wikimedia thumb URLs look like /wikipedia/id/thumb/1/16/Logo_Djarum_76.png/330px-Logo_Djarum_76.png
        if "wikimedia.org" in host:
            segs = [s for s in path.split("/") if s]
            for seg in reversed(segs):
                if re.search(r"\.(?:png|jpe?g|webp)$", seg, re.I):
                    cleaned = re.sub(r"^\d+px-", "", seg, flags=re.I)
                    return f"wikimedia:{cleaned.lower()}"
        if "ytimg.com" in host:
            m = re.search(r"/vi/([a-zA-Z0-9_-]{11})/", path)
            if m:
                return f"yt:{m.group(1)}"
        return f"{host}{path.lower()}"
    except Exception:
        return (url or "").strip().lower()


def _extract_youtube_thumb(url: str) -> str | None:
    m = _YT_ID_RE.search(url or "")
    if m:
        return f"https://i.ytimg.com/vi/{m.group(1)}/hqdefault.jpg"
    return None


def _image_matches_query(query: str, description: str, page_url: str = "", img_url: str = "") -> bool:
    """Strictly verify an external image candidate is on-topic (blocks Bing datacenter decoy images)."""
    q_toks = [t for t in _scoutcore.tokenize(query or "", 12) if len(t) >= 2]
    if not q_toks:
        return True
    hay_raw = f"{description or ''} {unquote(page_url or '')} {unquote(img_url or '')}"
    hay_low = hay_raw.lower()
    hay_toks = set(_scoutcore.tokenize(hay_raw, 80))

    matched = 0
    for qt in q_toks:
        if qt in hay_toks or (len(qt) >= 4 and qt in hay_low):
            matched += 1

    if len(q_toks) == 1:
        return matched >= 1
    return matched >= 2 or (matched >= 1 and (matched / len(q_toks)) >= 0.45)


async def _fetch_query_images(query: str, limit: int = 6, timeout_s: float = 1.35) -> list[dict]:
    """Fetch external images (Wikimedia Commons + strictly relevance-verified Bing Images)."""
    async def _bing() -> list[dict]:
        try:
            res = await safe_fetch(
                f"https://www.bing.com/images/search?q={quote_plus(query)}&form=HDRSC3&first=1&setlang=en&cc=US",
                timeout_s=timeout_s,
                max_bytes=900_000,
                skip_dns_check=True,
                headers={
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )
            if not res["ok"]:
                return []
            out: list[dict] = []
            seen: set[str] = set()
            for raw_m in _BING_IMG_M_ATTR_RE.findall(res["text"]):
                try:
                    obj = json.loads(html_lib.unescape(raw_m))
                    murl = str(obj.get("murl") or "").strip()
                    turl = str(obj.get("turl") or "").strip()
                    purl = str(obj.get("purl") or "").strip()
                    desc = _clean_html_text(str(obj.get("t") or obj.get("desc") or ""))[:140]
                    img_url = murl if _is_valid_image_url(murl) else (turl if _is_valid_image_url(turl) else "")
                    if not img_url or not desc:
                        continue
                    # Reject Bing datacenter decoy/honeypot images (e.g. Oreo, iPhone SE2, Cat Coloring)
                    if not _image_matches_query(query, desc, purl, img_url):
                        continue
                    dk = _canonical_image_dedup_key(img_url)
                    if dk in seen:
                        continue
                    seen.add(dk)
                    out.append({
                        "url": img_url,
                        "thumbnail": turl if _is_valid_image_url(turl) else img_url,
                        "description": desc,
                        "source": "bing_images",
                    })
                    if len(out) >= limit:
                        break
                except Exception:
                    continue
            return out
        except Exception:
            return []

    async def _wikimedia() -> list[dict]:
        try:
            api_url = (
                "https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6"
                f"&gsrsearch={quote_plus(query)}&gsrlimit={limit}&prop=imageinfo&iiprop=url|mime&iiurlwidth=640&format=json"
            )
            res = await safe_fetch(
                api_url,
                timeout_s=timeout_s,
                max_bytes=350_000,
                skip_dns_check=True,
                use_bot_ua=True,
                headers={"Accept": "application/json"},
            )
            if not res["ok"]:
                return []
            pages = ((json.loads(res["text"]).get("query") or {}).get("pages")) or {}
            out: list[dict] = []
            for p in pages.values():
                title = str(p.get("title") or "").replace("File:", "").strip()
                ii = (p.get("imageinfo") or [{}])[0]
                mime = str(ii.get("mime") or "").lower()
                if not mime.startswith(("image/jpeg", "image/png", "image/webp")):
                    continue
                thumb = str(ii.get("thumburl") or ii.get("url") or "").strip()
                full_u = str(ii.get("url") or thumb).strip()
                if not _is_valid_image_url(thumb):
                    continue
                if not _image_matches_query(query, title, "", full_u):
                    continue
                out.append({
                    "url": full_u if _is_valid_image_url(full_u) else thumb,
                    "thumbnail": thumb,
                    "description": re.sub(r"\.[a-zA-Z0-9]+$", "", title)[:140] or query,
                    "source": "wikimedia_commons",
                })
                if len(out) >= limit:
                    break
            return out
        except Exception:
            return []

    bing_res, wm_res = await asyncio.gather(_bing(), _wikimedia())
    return (wm_res + bing_res)[:limit]


async def _fetch_head_og_images(results: list[dict], *, limit: int = 5, timeout_s: float = 1.25) -> list[dict]:
    """Fast parallel <head>-only (72 KB cap) og:image + Schema.org rich_snippet extraction."""
    candidates = []
    for r in results:
        u = str(r.get("url") or "")
        if not u.startswith("https://"):
            continue
        if _extract_youtube_thumb(u):
            continue
        if urlparse(u).path.lower().endswith(".pdf"):
            continue
        candidates.append(r)
        if len(candidates) >= limit:
            break

    if not candidates:
        return []

    async def _one(r: dict) -> dict | None:
        try:
            u = r["url"]
            use_bot = "wikipedia.org" in u or "wikimedia.org" in u
            resp = await safe_fetch(u, timeout_s=timeout_s, max_bytes=72_000, use_bot_ua=use_bot)
            if not resp.get("ok") or not resp.get("text"):
                return None
            html_head = resp["text"]
            # Piggyback zero-cost Schema.org / JSON-LD / OpenGraph rich snippet extraction!
            if not r.get("rich_snippet"):
                try:
                    sd = extract_structured_metadata(html_head, resp["url"])
                    if sd.get("rich_snippet"):
                        r["rich_snippet"] = sd["rich_snippet"]
                except Exception:
                    pass
            if r.get("image_url"):
                return None
            ext = _scoutcore.extract_html(html_head, 600)
            raw_og = (ext.get("og_image") or "").strip()
            if not raw_og:
                m = _META_OG_IMG_RE_1.search(html_head) or _META_OG_IMG_RE_2.search(html_head)
                if m:
                    raw_og = html_lib.unescape(m.group(1)).strip()
            if not raw_og:
                return None
            resolved = urljoin(resp["url"], raw_og)
            if not _is_valid_image_url(resolved):
                return None
            r["image_url"] = resolved
            return {
                "url": resolved,
                "thumbnail": resolved,
                "description": (r.get("title") or r.get("domain") or "")[:140],
                "source": r.get("domain") or "page",
            }
        except Exception:
            return None

    gathered = await asyncio.gather(*(_one(r) for r in candidates), return_exceptions=True)
    return [item for item in gathered if isinstance(item, dict)]


_VIMEO_ID_RE = re.compile(r"vimeo\.com/(?:video/)?(\d{6,12})")
_DM_ID_RE = re.compile(r"dailymotion\.com/video/([a-zA-Z0-9]+)")


def _extract_videos_from_pool(top_results: list[dict], all_candidates: list[dict], limit: int = 12) -> list[dict]:
    """Build dedicated Videos tab list with embed URLs & thumbnails from top results + candidate pool."""
    videos: list[dict] = []
    seen_keys: set[str] = set()
    for item in list(top_results) + list(all_candidates):
        if len(videos) >= limit:
            break
        u = str(item.get("url") or "")
        if not u:
            continue
        vid = None
        platform = ""
        embed_url = ""
        thumb = ""
        m_yt = _YT_ID_RE.search(u)
        if m_yt:
            vid = m_yt.group(1)
            platform = "youtube"
            embed_url = f"https://www.youtube-nocookie.com/embed/{vid}?autoplay=1"
            thumb = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
        else:
            m_vm = _VIMEO_ID_RE.search(u)
            if m_vm:
                vid = m_vm.group(1)
                platform = "vimeo"
                embed_url = f"https://player.vimeo.com/video/{vid}?autoplay=1"
                thumb = item.get("image_url") or ""
            else:
                m_dm = _DM_ID_RE.search(u)
                if m_dm:
                    vid = m_dm.group(1)
                    platform = "dailymotion"
                    embed_url = f"https://www.dailymotion.com/embed/video/{vid}?autoplay=1"
                    thumb = item.get("image_url") or ""
                else:
                    m_tt = re.search(r"tiktok\.com/@[^/]+/video/(\d{8,24})", u, re.I)
                    if m_tt:
                        vid = m_tt.group(1)
                        platform = "tiktok"
                        embed_url = f"https://www.tiktok.com/player/v1/{vid}"
                        thumb = item.get("image_url") or ""
                    else:
                        m_ig = re.search(r"instagram\.com/(?:reel|reels|tv)/([A-Za-z0-9_-]{5,32})", u, re.I)
                        if m_ig:
                            vid = m_ig.group(1)
                            platform = "instagram"
                            embed_url = f"https://www.instagram.com/reel/{vid}/embed/captioned/"
                            thumb = item.get("image_url") or ""
        if not vid:
            continue
        dedup_k = f"{platform}:{vid}"
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)
        videos.append({
            "video_id": vid,
            "platform": platform,
            "title": (item.get("title") or u)[:160],
            "url": u,
            "embed_url": embed_url,
            "thumbnail": thumb,
            "domain": item.get("domain") or platform,
            "snippet": (item.get("snippet") or "")[:220],
            "published_date": item.get("published_date"),
        })
    return videos


# =============================================================================
# 29 Free Zero-API-Key Search Engines (Web, Finance, Regional, Video, Dev, AI)
# =============================================================================

async def search_bing_web(
    query: str, limit: int = 10, timeout_s: float = 2.4, lang: str = "en", time_range: str = "any"
) -> dict:
    """Stateless Bing Web HTML search with cc=US market guard, time_range filter, and OpenSearch spell-fix fallback."""
    t0 = time.perf_counter()
    corrected_query = None
    try:
        # Always use en-US Accept-Language so SEA Cloud Run IPs don't hit Bing's empty id-ID (b_no) market
        hdrs = {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        cc_qs = "&cc=US&setlang=en" if lang == "id" else ""
        ez_map = {"day": "ez1", "week": "ez2", "month": "ez3"}
        tr_qs = f"&filters=ex1%3a%22{ez_map[time_range]}%22" if time_range in ez_map else ""
        res = await safe_fetch(
            f"https://www.bing.com/search?q={quote_plus(query)}&count={min(limit + 2, 15)}{cc_qs}{tr_qs}",
            timeout_s=timeout_s,
            skip_dns_check=True,
            headers=hdrs,
        )
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = _parse_bing_html(res["text"], limit)

        # If Bing returned 0 results (e.g. misspelled query like 'djarum 76 aksra'), try Bing OpenSearch spell suggestion
        if not results:
            rem = timeout_s - (time.perf_counter() - t0)
            if rem >= 0.7:
                sug = await _fetch_bing_spell_suggestion(query, timeout_s=min(0.65, rem * 0.45))
                rem2 = timeout_s - (time.perf_counter() - t0)
                if sug and rem2 >= 0.45:
                    res2 = await safe_fetch(
                        f"https://www.bing.com/search?q={quote_plus(sug)}&count={min(limit + 2, 15)}{cc_qs}{tr_qs}",
                        timeout_s=rem2,
                        skip_dns_check=True,
                        headers=hdrs,
                    )
                    if res2["ok"]:
                        results = _parse_bing_html(res2["text"], limit)
                        if results:
                            corrected_query = sug

        return {
            "engine": "bing_web",
            "ok": bool(results),
            "count": len(results),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": None if results else "No b_algo hits",
            "corrected_query": corrected_query,
            "results": results,
        }
    except Exception as exc:
        return {"engine": "bing_web", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_bing_rss(query: str, limit: int = 10, timeout_s: float = 2.4) -> dict:
    t0 = time.perf_counter()
    try:
        res = await safe_fetch(
            f"https://www.bing.com/search?format=rss&q={quote_plus(query)}&count={limit}",
            timeout_s=timeout_s,
            skip_dns_check=True,
            headers={"Accept": "application/rss+xml, application/xml, text/xml"},
        )
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        root = ET.fromstring(res["text"])
        results = []
        for idx, item in enumerate(root.findall(".//item")[:limit]):
            title = _clean_html_text(item.findtext("title") or "")
            url = (item.findtext("link") or "").strip()
            snippet = _clean_html_text(item.findtext("description") or "")
            pub = (item.findtext("pubDate") or "").strip() or None
            if title and url.startswith("http"):
                results.append(
                    {"title": title, "url": url, "snippet": snippet, "published_date": pub, "engine": "bing_rss", "engineRank": idx + 1}
                )
        return {"engine": "bing_rss", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None if results else "Empty feed", "results": results}
    except Exception as exc:
        return {"engine": "bing_rss", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_bing_news(query: str, limit: int = 8, timeout_s: float = 2.4, time_range: str = "any") -> dict:
    t0 = time.perf_counter()
    try:
        interval_map = {"day": "4", "week": "7", "month": "9"}
        qft = f"&qft=interval%3d%22{interval_map[time_range]}%22" if time_range in interval_map else ""
        res = await safe_fetch(
            f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss{qft}",
            timeout_s=timeout_s,
            skip_dns_check=True,
            headers={"Accept": "application/rss+xml, application/xml, text/xml"},
        )
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        root = ET.fromstring(res["text"])
        results = []
        for idx, item in enumerate(root.findall(".//item")[:limit]):
            title = _clean_html_text(item.findtext("title") or "")
            raw_link = (item.findtext("link") or "").strip()
            qs = parse_qs(urlparse(raw_link).query)
            url = unquote(qs["url"][0]) if qs.get("url") else raw_link
            snippet = _clean_html_text(item.findtext("description") or "")
            pub = (item.findtext("pubDate") or "").strip() or None
            if title and url.startswith("http"):
                results.append(
                    {"title": title, "url": url, "snippet": snippet, "published_date": pub, "engine": "bing_news", "engineRank": idx + 1}
                )
        return {"engine": "bing_news", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None if results else "No news items", "results": results}
    except Exception as exc:
        return {"engine": "bing_news", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def _search_ddg_instant_answer(query: str, limit: int, timeout_s: float) -> list[dict]:
    """Official DuckDuckGo public Instant Answer JSON API fallback (zero scraping / zero bot friction)."""
    candidates = []
    q2 = _distill_query(query, 2)
    q1 = _distill_query(query, 1)
    if q2:
        candidates.append(q2)
    if q1 and q1 != q2:
        candidates.append(q1)

    t0 = time.perf_counter()
    for q_try in candidates:
        rem = timeout_s - (time.perf_counter() - t0)
        if rem < 0.25:
            break
        try:
            res = await safe_fetch(
                f"https://api.duckduckgo.com/?q={quote_plus(q_try)}&format=json&no_html=1&skip_disambig=1",
                timeout_s=min(rem, 1.0),
                skip_dns_check=True,
                use_bot_ua=True,
                headers={"Accept": "application/json"},
            )
            if not res["ok"]:
                continue
            data = json.loads(res["text"])
            out = []
            if data.get("AbstractURL") and data.get("Heading"):
                out.append({
                    "title": data["Heading"],
                    "url": data["AbstractURL"],
                    "snippet": data.get("AbstractText") or f"DuckDuckGo Instant Answer ({data.get('AbstractSource') or 'Summary'}).",
                    "engine": "duckduckgo",
                    "engineRank": 1,
                })
            for topic in data.get("RelatedTopics") or []:
                if isinstance(topic, dict) and topic.get("FirstURL") and topic.get("Text"):
                    out.append({
                        "title": topic["Text"].split(" - ")[0][:110],
                        "url": topic["FirstURL"],
                        "snippet": topic["Text"][:260],
                        "engine": "duckduckgo",
                        "engineRank": len(out) + 1,
                    })
                if len(out) >= limit:
                    break
            if out:
                return out
        except Exception:
            continue
    return []


async def search_duckduckgo(
    query: str, limit: int = 10, timeout_s: float = 2.5, lang: str = "en", time_range: str = "any"
) -> dict:
    global _ddg_last_req_ts
    t0 = time.perf_counter()
    results = []
    err = None
    challenged = False
    client = get_http_client()
    kl = "id-id" if lang == "id" else "wt-wt"
    df_map = {"day": "d", "week": "w", "month": "m", "year": "y"}
    post_data = {"q": query, "kl": kl}
    if time_range in df_map:
        post_data["df"] = df_map[time_range]

    # Polite spacing prevents self-inflicted burst throttling from back-to-back searches
    async with _ddg_pace_lock:
        gap = time.perf_counter() - _ddg_last_req_ts
        if 0 < gap < 0.22:
            await asyncio.sleep(0.22 - gap)
        _ddg_last_req_ts = time.perf_counter()

    # Strategy 1: Stateless POST to DuckDuckGo HTML
    try:
        resp = await client.post(
            "https://html.duckduckgo.com/html/",
            data=post_data,
            timeout=timeout_s,
            headers={
                "User-Agent": BROWSER_UA,
                "Referer": "https://html.duckduckgo.com/",
                "Origin": "https://html.duckduckgo.com",
                "Accept": "text/html,application/xhtml+xml",
            },
        )
        if resp.status_code == 202 or "anomaly-modal" in resp.text:
            challenged = True
            err = "Rate-limited (upstream)"
        elif resp.status_code == 200:
            links = _DDG_LINK_RE.findall(resp.text)
            snips = _DDG_SNIP_RE.findall(resp.text)
            for idx, (raw_href, raw_title) in enumerate(links[:limit]):
                url = _unwrap_ddg_url(raw_href)
                title = _clean_html_text(raw_title)
                snippet = _clean_html_text(snips[idx]) if idx < len(snips) else ""
                if url and title:
                    results.append({"title": title, "url": url, "snippet": snippet, "engine": "duckduckgo", "engineRank": idx + 1})
    except Exception as exc:
        err = str(exc)[:60]

    # Strategy 2: Only try DuckDuckGo Lite on non-challenge network/parse misses (never retry to bypass a 202 challenge)
    rem_s = timeout_s - (time.perf_counter() - t0)
    if not results and not challenged and rem_s >= 0.45:
        try:
            resp = await client.post(
                "https://lite.duckduckgo.com/lite/",
                data=post_data,
                timeout=min(rem_s, 1.5),
                headers={"User-Agent": BROWSER_UA, "Referer": "https://lite.duckduckgo.com/"},
            )
            if resp.status_code == 200 and "anomaly-modal" not in resp.text:
                links = _DDG_LITE_LINK_RE.findall(resp.text)
                snips = _DDG_LITE_SNIP_RE.findall(resp.text)
                for idx, (raw_href, raw_title) in enumerate(links[:limit]):
                    url = _unwrap_ddg_url(raw_href) or raw_href
                    title = _clean_html_text(raw_title)
                    snippet = _clean_html_text(snips[idx]) if idx < len(snips) else ""
                    if url.startswith("http") and title:
                        results.append({"title": title, "url": url, "snippet": snippet, "engine": "duckduckgo", "engineRank": idx + 1})
                if results:
                    err = None
        except Exception:
            pass

    # Strategy 3: Official public Instant Answer JSON API fallback when HTML endpoint is rate-limited
    rem_s2 = timeout_s - (time.perf_counter() - t0)
    if not results and rem_s2 >= 0.35:
        ia_hits = await _search_ddg_instant_answer(query, min(limit, 5), rem_s2)
        if ia_hits:
            results = ia_hits
            err = None

    return {"engine": "duckduckgo", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None if results else (err or "No results"), "results": results}


_YAHOO_ALGO_BLOCK_RE = re.compile(
    r'<div[^>]+class="[^"]*\bdd\s+algo\b[^"]*"[^>]*>(.*?)(?=<div[^>]+class="[^"]*\bdd\s+algo\b|<ol|</ol>|$)',
    re.I | re.S,
)
_YAHOO_RU_HREF_RE = re.compile(r'href="(https?://r[a-z]?\.search\.yahoo\.com/[^"]+/RU=[^"]+)"', re.I)
_YAHOO_H3_RE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.I | re.S)
_YAHOO_SNIP_RE = re.compile(
    r'<(?:p|span|div)[^>]+class="[^"]*(?:compText|fc-dustygray|fz-14|lh-22)[^"]*"[^>]*>(.*?)</(?:p|span|div)>',
    re.I | re.S,
)
_YAHOO_BREADCRUMB_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z0-9._\-\s]{1,28}\s+)?(?:https?://|www\s*\.\s*)[A-Za-z0-9.\-\s]{3,42}(?:\s*›\s*[^\s]{1,40})+\s+",
    re.I,
)
_YAHOO_URL_PREFIX_RE = re.compile(r"^(?:[A-Za-z0-9._\-\s]{1,24}\s+)?https?://\S+\s+", re.I)


def _clean_yahoo_title(raw_title: str) -> str:
    txt = _clean_html_text(raw_title)
    # Strip leading "TikTok https://www.tiktok.com › @user › video " or "www . tiktok . com › @user › video "
    cleaned = _YAHOO_BREADCRUMB_PREFIX_RE.sub("", txt).strip()
    cleaned = _YAHOO_URL_PREFIX_RE.sub("", cleaned).strip()
    if len(cleaned) >= 4:
        return cleaned
    return txt.strip()


def _parse_yahoo_algo_results(html_text: str, limit: int) -> list[dict]:
    """Parse Yahoo <div class='dd algo'> blocks for accurate titles, URLs, and description snippets."""
    results: list[dict] = []
    seen: set[str] = set()
    for block in _YAHOO_ALGO_BLOCK_RE.findall(html_text or ""):
        m_href = _YAHOO_RU_HREF_RE.search(block)
        if not m_href:
            continue
        url = _unwrap_yahoo_url(m_href.group(1))
        if not url or url in seen:
            continue
        m_h3 = _YAHOO_H3_RE.search(block)
        title = _clean_yahoo_title(m_h3.group(1)) if m_h3 else ""
        if not title or len(title) < 3:
            continue
        snippet = ""
        for raw_sn in _YAHOO_SNIP_RE.findall(block):
            sn = _clean_html_text(raw_sn)
            if not sn or "›" in sn[:50] or len(sn) < 18 or sn == title:
                continue
            snippet = sn[:320]
            break
        seen.add(url)
        results.append({
            "title": title[:180],
            "url": url,
            "snippet": snippet,
            "engine": "yahoo_web",
            "engineRank": len(results) + 1,
        })
        if len(results) >= limit:
            break

    # Also harvest any additional /RU= links not captured by <div class='dd algo'> blocks (e.g. 6th-8th items)
    if len(results) < limit:
        for raw_href, raw_title in _YAHOO_RU_LINK_RE.findall(html_text or ""):
            url = _unwrap_yahoo_url(raw_href)
            title = _clean_yahoo_title(raw_title)
            if not url or not title or len(title) < 4 or url in seen:
                continue
            seen.add(url)
            results.append({
                "title": title[:180],
                "url": url,
                "snippet": "",
                "engine": "yahoo_web",
                "engineRank": len(results) + 1,
            })
            if len(results) >= limit:
                break
    return results


_yahoo_client = None


def _get_yahoo_client():
    global _yahoo_client
    import httpx
    if _yahoo_client is None or _yahoo_client.is_closed:
        limits = httpx.Limits(max_connections=24, max_keepalive_connections=12, keepalive_expiry=30.0)
        _yahoo_client = httpx.AsyncClient(
            http2=False,
            follow_redirects=True,
            limits=limits,
            timeout=httpx.Timeout(3.5, connect=2.0),
        )
    return _yahoo_client


async def _fetch_one_yahoo_base(base: str, qs: str, req_headers: dict, timeout_s: float, limit: int) -> tuple[list[dict], str | None]:
    try:
        ycli = _get_yahoo_client()
        resp = await ycli.get(f"{base}?{qs}", headers=req_headers, timeout=timeout_s)
        if resp.status_code < 200 or resp.status_code >= 300:
            return ([], f"HTTP {resp.status_code}")
        parsed = _parse_yahoo_algo_results(resp.text, limit)
        return (parsed, None if parsed else "No links parsed")
    except Exception as exc:
        return ([], str(exc)[:60])


async def search_yahoo_web(
    query: str, limit: int = 10, timeout_s: float = 2.4, lang: str = "en", time_range: str = "any", base_offset: int = 0
) -> dict:
    """Yahoo Web Search over HTTP/1.1 racing 2 regional hosts in parallel (sg + id/global) for ~300ms 99.9% reliability."""
    t0 = time.perf_counter()
    results: list[dict] = []
    last_err: str | None = None

    raw_bases = (
        ("https://sg.search.yahoo.com/search", "https://id.search.yahoo.com/search", "https://search.yahoo.com/search")
        if lang == "id"
        else ("https://sg.search.yahoo.com/search", "https://search.yahoo.com/search", "https://id.search.yahoo.com/search")
    )
    off = base_offset % len(raw_bases)
    bases = raw_bases[off:] + raw_bases[:off]
    accept_lang = "id-ID,id;q=0.9,en-US;q=0.8" if lang == "id" else "en-US,en;q=0.9,id;q=0.8"
    btf_map = {"day": "d", "week": "w", "month": "m"}
    btf_qs = f"&btf={btf_map[time_range]}" if time_range in btf_map else ""
    qs = f"p={quote_plus(query)}{btf_qs}"

    from .security import BROWSER_UA

    req_headers = {
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": accept_lang,
    }

    # Try primary Yahoo host first (halves burst traffic vs parallel racing to prevent HTTP 500 throttling);
    # fail over quickly to 2nd and 3rd regional hosts only if needed.
    first_to = min(timeout_s, 1.65)
    parsed, err = await _fetch_one_yahoo_base(bases[0], qs, req_headers, first_to, limit)
    if parsed:
        results = parsed
    else:
        if err:
            last_err = err
        for fb_base in bases[1:3]:
            rem = timeout_s - (time.perf_counter() - t0)
            if rem < 0.35:
                break
            parsed, err = await _fetch_one_yahoo_base(fb_base, qs, req_headers, min(rem, 1.4), limit)
            if parsed:
                results = parsed
                break
            if err:
                last_err = err

    return {"engine": "yahoo_web", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None if results else (last_err or "No links parsed"), "results": results}


async def search_yahoo_finance(query: str, limit: int = 8, timeout_s: float = 2.2) -> dict:
    """Free Yahoo Finance Search JSON API returning live stock tickers + financial news & thumbnails."""
    t0 = time.perf_counter()
    try:
        clean_q = _clean_finance_query(query)
        api_url = (
            f"https://query1.finance.yahoo.com/v1/finance/search"
            f"?q={quote_plus(clean_q)}&quotesCount=4&newsCount={min(limit, 6)}&enableFuzzyQuery=true"
        )
        res = await safe_fetch(
            api_url,
            timeout_s=timeout_s,
            skip_dns_check=True,
            headers={"Accept": "application/json", "Accept-Language": "en-US,en;q=0.9"},
        )
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        data = json.loads(res["text"])
        results: list[dict] = []

        for q_item in (data.get("quotes") or [])[:3]:
            sym = (q_item.get("symbol") or "").strip()
            name = (q_item.get("shortname") or q_item.get("longname") or sym).strip()
            if not sym:
                continue
            parts = []
            if q_item.get("exchDisp"):
                parts.append(f"Exchange: {q_item['exchDisp']}")
            if q_item.get("typeDisp"):
                parts.append(f"Type: {q_item['typeDisp']}")
            if q_item.get("sectorDisp"):
                parts.append(f"Sector: {q_item['sectorDisp']}")
            if q_item.get("industryDisp"):
                parts.append(f"Industry: {q_item['industryDisp']}")
            results.append(
                {
                    "title": f"{name} ({sym}) Stock Quote & Financials — Yahoo Finance",
                    "url": f"https://finance.yahoo.com/quote/{quote_plus(sym)}",
                    "snippet": " | ".join(parts) if parts else f"Live quote, financials, and charts for {name} ({sym}).",
                    "engine": "yahoo_finance",
                    "engineRank": len(results) + 1,
                }
            )

        for n_item in (data.get("news") or [])[:limit]:
            title = (n_item.get("title") or "").strip()
            link = (n_item.get("link") or "").strip()
            if not title or not link.startswith("http"):
                continue
            pub_ts = n_item.get("providerPublishTime")
            pub_iso = datetime.fromtimestamp(pub_ts, timezone.utc).isoformat() if isinstance(pub_ts, (int, float)) else None
            publisher = (n_item.get("publisher") or "Yahoo Finance").strip()
            tickers = ", ".join((n_item.get("relatedTickers") or [])[:4])
            thumb_url = ""
            resols = (n_item.get("thumbnail") or {}).get("resolutions") or []
            if resols and isinstance(resols, list):
                thumb_url = str(resols[0].get("url") or "").strip()
            snip = f"{publisher} finance report" + (f" ({tickers})" if tickers else "") + f": {title}."
            row = {
                "title": title,
                "url": link,
                "snippet": snip,
                "published_date": pub_iso,
                "engine": "yahoo_finance",
                "engineRank": len(results) + 1,
            }
            if thumb_url.startswith("https://"):
                row["image_url"] = thumb_url
            results.append(row)
            if len(results) >= limit:
                break

        return {
            "engine": "yahoo_finance",
            "ok": bool(results),
            "count": len(results),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": None if results else "No finance matches",
            "results": results,
        }
    except Exception as exc:
        return {"engine": "yahoo_finance", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_youtube(query: str, limit: int = 8, timeout_s: float = 2.2) -> dict:
    """Fast YouTube search parsing embedded videoRenderer metadata (~60-150 ms)."""
    t0 = time.perf_counter()
    try:
        res = await safe_fetch(
            f"https://www.youtube.com/results?search_query={quote_plus(query)}",
            timeout_s=timeout_s,
            max_bytes=1_200_000,
            skip_dns_check=True,
        )
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        seen = set()
        for vid, raw_title in _YT_VIDEO_RE.findall(res["text"]):
            if vid in seen:
                continue
            seen.add(vid)
            try:
                title = json.loads(f'"{raw_title}"')
            except Exception:
                title = raw_title
            if title:
                results.append(
                    {
                        "title": f"{title} — YouTube",
                        "url": f"https://www.youtube.com/watch?v={vid}",
                        "snippet": f"YouTube video: {title}.",
                        "image_url": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                        "engine": "youtube",
                        "engineRank": len(results) + 1,
                    }
                )
                if len(results) >= limit:
                    break
        return {"engine": "youtube", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None if results else "No videos", "results": results}
    except Exception as exc:
        return {"engine": "youtube", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def _search_wikipedia_lang(query: str, lang: str, engine_name: str, limit: int = 6, timeout_s: float = 2.2) -> dict:
    t0 = time.perf_counter()
    try:
        api_url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={quote_plus(query)}&srlimit={limit}&utf8=1&format=json"
        )
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        items = json.loads(res["text"]).get("query", {}).get("search", [])
        label = "Wikipedia" if lang == "en" else f"Wikipedia ({lang.upper()})"
        results = [
            {
                "title": f"{it['title']} — {label}",
                "url": f"https://{lang}.wikipedia.org/wiki/{quote_plus(it['title'].replace(' ', '_'))}",
                "snippet": _clean_html_text(it.get("snippet", "")),
                "published_date": it.get("timestamp"),
                "engine": engine_name,
                "engineRank": idx + 1,
            }
            for idx, it in enumerate(items)
        ]
        return {"engine": engine_name, "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": engine_name, "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_wikipedia(query: str, limit: int = 6, timeout_s: float = 2.2) -> dict:
    return await _search_wikipedia_lang(query, "en", "wikipedia", limit, timeout_s)


async def search_wikipedia_id(query: str, limit: int = 6, timeout_s: float = 2.2) -> dict:
    return await _search_wikipedia_lang(query, "id", "wikipedia_id", limit, timeout_s)


async def search_wikidata(query: str, limit: int = 5, timeout_s: float = 2.2) -> dict:
    t0 = time.perf_counter()
    try:
        q_short = _distill_query(query, 3)
        api_url = f"https://www.wikidata.org/w/api.php?action=wbsearchentities&search={quote_plus(q_short)}&language=en&limit={limit}&format=json"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, it in enumerate(json.loads(res["text"]).get("search", [])):
            url = it.get("concepturi") or it.get("url") or ""
            if url.startswith("//"):
                url = f"https:{url}"
            if url and it.get("label"):
                results.append({"title": f"{it['label']} ({it.get('id', 'Wikidata')})", "url": url, "snippet": it.get("description") or "Structured entity in Wikidata.", "engine": "wikidata", "engineRank": idx + 1})
        return {"engine": "wikidata", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "wikidata", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def _search_google_news_locale(
    query: str, hl: str, gl: str, ceid: str, engine_name: str, limit: int = 8, timeout_s: float = 2.2, time_range: str = "any"
) -> dict:
    t0 = time.perf_counter()
    try:
        when_map = {"day": "1d", "week": "7d", "month": "30d", "year": "1y"}
        gn_q = f"{query} when:{when_map[time_range]}" if time_range in when_map else query
        api_url = f"https://news.google.com/rss/search?q={quote_plus(gn_q)}&hl={hl}&gl={gl}&ceid={ceid}"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, headers={"Accept": "application/rss+xml"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        root = ET.fromstring(res["text"])
        results = []
        for idx, item in enumerate(root.findall(".//item")[:limit]):
            title = _clean_html_text(item.findtext("title") or "")
            url = (item.findtext("link") or "").strip()
            src = (item.findtext("source") or "").strip()
            pub = (item.findtext("pubDate") or "").strip() or None
            desc = _clean_html_text(item.findtext("description") or "")
            if title and url:
                snip = f"{src} — {desc[:250]}" if src else desc[:280]
                results.append({"title": title, "url": url, "snippet": snip, "published_date": pub, "engine": engine_name, "engineRank": idx + 1})
        return {"engine": engine_name, "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": engine_name, "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_google_news(query: str, limit: int = 8, timeout_s: float = 2.2, time_range: str = "any") -> dict:
    return await _search_google_news_locale(query, "en-US", "US", "US:en", "google_news", limit, timeout_s, time_range=time_range)


async def search_google_news_id(query: str, limit: int = 8, timeout_s: float = 2.2, time_range: str = "any") -> dict:
    return await _search_google_news_locale(query, "id", "ID", "ID:id", "google_news_id", limit, timeout_s, time_range=time_range)


async def search_mdn(query: str, limit: int = 6, timeout_s: float = 2.2) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 3)
        api_url = f"https://developer.mozilla.org/api/v1/search?q={quote_plus(q_dist)}&locale=en-US&size={limit}"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = [
            {
                "title": f"{doc.get('title', 'MDN Docs')} — MDN Web Docs",
                "url": f"https://developer.mozilla.org{doc['mdn_url']}",
                "snippet": _clean_html_text(doc.get("summary") or ""),
                "engine": "mdn",
                "engineRank": idx + 1,
            }
            for idx, doc in enumerate(json.loads(res["text"]).get("documents", [])[:limit])
            if doc.get("mdn_url")
        ]
        return {"engine": "mdn", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "mdn", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_hackernews(query: str, limit: int = 8, timeout_s: float = 1.6) -> dict:
    t0 = time.perf_counter()
    try:
        q_use = _distill_query(query, 4) if len(query.split()) > 4 else query
        url = f"https://hn.algolia.com/api/v1/search?query={quote_plus(q_use)}&tags=story&hitsPerPage={limit}"
        r = await safe_fetch(url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not r["ok"]:
            raise RuntimeError(f"HTTP {r['status']}")
        results = []
        for idx, h in enumerate(json.loads(r["text"]).get("hits", [])):
            if not h.get("title"):
                continue
            item_url = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
            snip = _clean_html_text(h.get("story_text", ""))[:300] if h.get("story_text") else f"Hacker News ({h.get('points', 0)} points, {h.get('num_comments', 0)} comments)."
            results.append({"title": h["title"], "url": item_url, "snippet": snip, "published_date": h.get("created_at"), "engine": "hackernews", "engineRank": idx + 1})
        return {"engine": "hackernews", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "hackernews", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_github(query: str, limit: int = 6, timeout_s: float = 2.4) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 3)
        api_url = f"https://api.github.com/search/repositories?q={quote_plus(q_dist)}&per_page={limit}&sort=stars"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = [
            {
                "title": f"{repo['full_name']}" + (f" ({repo['language']})" if repo.get("language") else ""),
                "url": repo["html_url"],
                "snippet": f"{repo.get('description') or 'Open-source repository on GitHub.'} — {repo.get('stargazers_count', 0):,} stars.",
                "published_date": repo.get("pushed_at"),
                "engine": "github",
                "engineRank": idx + 1,
            }
            for idx, repo in enumerate(json.loads(res["text"]).get("items", []))
        ]
        return {"engine": "github", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "github", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_stackoverflow(query: str, limit: int = 6, timeout_s: float = 2.4) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 3)
        api_url = f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&q={quote_plus(q_dist)}&site=stackoverflow&pagesize={limit}"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = [
            {
                "title": _clean_html_text(q.get("title", "")),
                "url": q.get("link", ""),
                "snippet": f"Stack Overflow Q&A (score {q.get('score', 0)}, {q.get('answer_count', 0)} answers) — tags: {', '.join((q.get('tags') or [])[:5])}.",
                "published_date": datetime.fromtimestamp(q["last_activity_date"], timezone.utc).isoformat() if q.get("last_activity_date") else None,
                "engine": "stackoverflow",
                "engineRank": idx + 1,
            }
            for idx, q in enumerate(json.loads(res["text"]).get("items", []))
            if q.get("title") and q.get("link")
        ]
        return {"engine": "stackoverflow", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "stackoverflow", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_softwareengineering_se(query: str, limit: int = 6, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 3)
        api_url = f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&q={quote_plus(q_dist)}&site=softwareengineering&pagesize={limit}"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = [
            {
                "title": _clean_html_text(q.get("title", "")),
                "url": q.get("link", ""),
                "snippet": f"Software Engineering SE (score {q.get('score', 0)}, {q.get('answer_count', 0)} answers) — tags: {', '.join((q.get('tags') or [])[:4])}.",
                "engine": "softwareengineering_se",
                "engineRank": idx + 1,
            }
            for idx, q in enumerate(json.loads(res["text"]).get("items", []))
            if q.get("title") and q.get("link")
        ]
        return {"engine": "softwareengineering_se", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "softwareengineering_se", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_npm(query: str, limit: int = 5, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 3)
        api_url = f"https://registry.npmjs.org/-/v1/search?text={quote_plus(q_dist)}&size={limit}"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, obj in enumerate(json.loads(res["text"]).get("objects", [])):
            pkg = obj.get("package", {})
            links = pkg.get("links", {})
            url = links.get("homepage") or links.get("repository") or links.get("npm") or ""
            if url and pkg.get("name"):
                results.append({"title": f"{pkg['name']} v{pkg.get('version', '')} — npm", "url": url, "snippet": pkg.get("description") or "JS/TS package on npm.", "published_date": pkg.get("date"), "engine": "npm", "engineRank": idx + 1})
        return {"engine": "npm", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "npm", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_pypi(query: str, limit: int = 3, timeout_s: float = 1.8) -> dict:
    """Fast PyPI direct package lookup for top query tokens (60 ms)."""
    t0 = time.perf_counter()
    try:
        kws = _scoutcore.extract_keywords(query, query, 3)
        candidates = [re.sub(r"[^a-z0-9._-]", "", k.lower()) for k in kws if len(k) >= 2][:limit]
        results = []
        for idx, pkg in enumerate(candidates):
            r = await safe_fetch(f"https://pypi.org/pypi/{quote_plus(pkg)}/json", timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
            if r["ok"]:
                info = json.loads(r["text"]).get("info", {})
                url = info.get("package_url") or f"https://pypi.org/project/{pkg}/"
                results.append({"title": f"{info.get('name', pkg)} {info.get('version', '')} — PyPI", "url": url, "snippet": info.get("summary") or "Python package on PyPI.", "engine": "pypi", "engineRank": idx + 1})
        return {"engine": "pypi", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "pypi", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_crates_io(query: str, limit: int = 5, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 2)
        res = await safe_fetch(f"https://crates.io/api/v1/crates?q={quote_plus(q_dist)}&per_page={limit}", timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, cr in enumerate(json.loads(res["text"]).get("crates", [])):
            url = cr.get("homepage") or cr.get("repository") or f"https://crates.io/crates/{cr.get('id', '')}"
            if cr.get("name"):
                results.append({"title": f"{cr['name']} v{cr.get('newest_version', '')} — crates.io", "url": url, "snippet": f"{cr.get('description') or 'Rust crate.'} ({cr.get('downloads', 0):,} downloads).", "engine": "crates_io", "engineRank": idx + 1})
        return {"engine": "crates_io", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "crates_io", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_dockerhub(query: str, limit: int = 5, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 2)
        res = await safe_fetch(f"https://hub.docker.com/v2/search/repositories/?query={quote_plus(q_dist)}&page_size={limit}", timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, repo in enumerate(json.loads(res["text"]).get("results", [])):
            name = repo.get("repo_name") or ""
            if name:
                url = f"https://hub.docker.com/_/{name}" if "/" not in name else f"https://hub.docker.com/r/{name}"
                results.append({"title": f"{name} — Docker Hub", "url": url, "snippet": f"{repo.get('short_description') or 'Container image on Docker Hub.'} ({repo.get('star_count', 0):,} stars).", "engine": "dockerhub", "engineRank": idx + 1})
        return {"engine": "dockerhub", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "dockerhub", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_huggingface_models(query: str, limit: int = 5, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        q_dist = _distill_query(query, 3)
        res = await safe_fetch(f"https://huggingface.co/api/models?search={quote_plus(q_dist)}&sort=downloads&direction=-1&limit={limit}", timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = [
            {
                "title": f"{m['id']} — Hugging Face Model",
                "url": f"https://huggingface.co/{m['id']}",
                "snippet": f"Open AI model ({m.get('pipeline_tag') or 'ML'}, {m.get('downloads', 0):,} downloads, {m.get('likes', 0)} likes).",
                "engine": "huggingface_models",
                "engineRank": idx + 1,
            }
            for idx, m in enumerate(json.loads(res["text"]))
            if m.get("id")
        ]
        return {"engine": "huggingface_models", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "huggingface_models", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_huggingface_papers(query: str, limit: int = 6, timeout_s: float = 2.2) -> dict:
    t0 = time.perf_counter()
    try:
        res = await safe_fetch(f"https://huggingface.co/api/papers/search?q={quote_plus(query)}", timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, row in enumerate(json.loads(res["text"])[:limit]):
            p = row.get("paper") or {}
            pid = p.get("id")
            title = p.get("title")
            if pid and title:
                summary = (p.get("summary") or "").replace("\n", " ").strip()[:280]
                results.append({"title": f"{title} — HF Papers", "url": f"https://huggingface.co/papers/{pid}", "snippet": summary, "published_date": p.get("publishedAt"), "engine": "huggingface_papers", "engineRank": idx + 1})
        return {"engine": "huggingface_papers", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "huggingface_papers", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_semantic_scholar(query: str, limit: int = 6, timeout_s: float = 2.4) -> dict:
    t0 = time.perf_counter()
    try:
        api_url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={quote_plus(query)}&limit={limit}&fields=title,url,year,citationCount,abstract"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, p in enumerate(json.loads(res["text"]).get("data", [])):
            if p.get("title") and p.get("url"):
                abst = (p.get("abstract") or "")[:240]
                snip = f"({p.get('year', 'n.d.')}, {p.get('citationCount', 0):,} citations) {abst}".strip()
                results.append({"title": p["title"], "url": p["url"], "snippet": snip, "published_date": f"{p['year']}-01-01" if p.get("year") else None, "engine": "semantic_scholar", "engineRank": idx + 1})
        return {"engine": "semantic_scholar", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "semantic_scholar", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_arxiv(query: str, limit: int = 6, timeout_s: float = 2.8) -> dict:
    t0 = time.perf_counter()
    try:
        api_url = f"https://export.arxiv.org/api/query?search_query=all:{quote_plus(query)}&start=0&max_results={limit}&sortBy=relevance"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/atom+xml"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        root = ET.fromstring(res["text"])
        ns = {"a": "http://www.w3.org/2005/Atom"}
        results = []
        for idx, entry in enumerate(root.findall("a:entry", ns)):
            title = _WS_RE.sub(" ", entry.findtext("a:title", "", ns)).strip()
            url = (entry.findtext("a:id", "", ns) or "").strip()
            summary = _WS_RE.sub(" ", entry.findtext("a:summary", "", ns)).strip()
            pub = (entry.findtext("a:published", "", ns) or "").strip() or None
            authors = [a.text.strip() for a in entry.findall("a:author/a:name", ns) if a.text][:3]
            if title and url:
                prefix = f"{', '.join(authors)} — " if authors else ""
                results.append({"title": title, "url": url, "snippet": f"{prefix}{summary[:320]}", "published_date": pub, "engine": "arxiv", "engineRank": idx + 1})
        return {"engine": "arxiv", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "arxiv", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_openalex(query: str, limit: int = 6, timeout_s: float = 2.4) -> dict:
    t0 = time.perf_counter()
    try:
        api_url = f"https://api.openalex.org/works?search={quote_plus(query)}&per-page={limit}&select=id,title,publication_year,cited_by_count,doi,primary_location"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, w in enumerate(json.loads(res["text"]).get("results", [])):
            if not w.get("title"):
                continue
            loc = w.get("primary_location") or {}
            url = loc.get("landing_page_url") or w.get("doi") or w.get("id")
            venue = (loc.get("source") or {}).get("display_name")
            snip = f"Scholarly work ({w.get('publication_year', 'n.d.')}) — cited {w.get('cited_by_count', 0):,} times." + (f" Venue: {venue}." if venue else "")
            results.append({"title": w["title"], "url": url, "snippet": snip, "published_date": f"{w['publication_year']}-01-01" if w.get("publication_year") else None, "engine": "openalex", "engineRank": idx + 1})
        return {"engine": "openalex", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "openalex", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_crossref(query: str, limit: int = 6, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        api_url = f"https://api.crossref.org/works?query={quote_plus(query)}&rows={limit}&select=DOI,title,URL,published,is-referenced-by-count,container-title"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, it in enumerate(json.loads(res["text"]).get("message", {}).get("items", [])):
            titles = it.get("title") or []
            title = titles[0] if titles else ""
            url = it.get("URL") or (f"https://doi.org/{it['DOI']}" if it.get("DOI") else "")
            if title and url:
                venue = (it.get("container-title") or [""])[0]
                cites = it.get("is-referenced-by-count", 0)
                yr = ((it.get("published") or {}).get("date-parts") or [[None]])[0][0]
                results.append({"title": title, "url": url, "snippet": f"Peer-reviewed DOI ({yr or 'n.d.'}, {cites:,} citations)." + (f" {venue}." if venue else ""), "published_date": f"{yr}-01-01" if yr else None, "engine": "crossref", "engineRank": idx + 1})
        return {"engine": "crossref", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "crossref", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_europepmc(query: str, limit: int = 6, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        api_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={quote_plus(query)}&format=json&pageSize={limit}"
        res = await safe_fetch(api_url, timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = []
        for idx, it in enumerate(json.loads(res["text"]).get("resultList", {}).get("result", [])):
            title = it.get("title") or ""
            url = f"https://doi.org/{it['doi']}" if it.get("doi") else (f"https://europepmc.org/article/MED/{it['pmid']}" if it.get("pmid") else "")
            if title and url:
                yr = it.get("pubYear")
                results.append({"title": title, "url": url, "snippet": f"Europe PMC ({yr or 'n.d.'}, {it.get('citedByCount', 0)} citations) — {it.get('journalTitle') or ''}.", "published_date": f"{yr}-01-01" if yr else None, "engine": "europepmc", "engineRank": idx + 1})
        return {"engine": "europepmc", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "europepmc", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


async def search_devto(query: str, limit: int = 5, timeout_s: float = 2.0) -> dict:
    t0 = time.perf_counter()
    try:
        kws = _scoutcore.extract_keywords(query, query, 2)
        tag = re.sub(r"[^a-z0-9]", "", (kws[0] if kws else "").lower())
        if not tag:
            return {"engine": "devto", "ok": False, "count": 0, "latency_ms": 0, "error": "No tag", "results": []}
        res = await safe_fetch(f"https://dev.to/api/articles?tag={quote_plus(tag)}&per_page={limit}&top=365", timeout_s=timeout_s, skip_dns_check=True, use_bot_ua=True, headers={"Accept": "application/json"})
        if not res["ok"]:
            raise RuntimeError(f"HTTP {res['status']}")
        results = [
            {"title": it.get("title", ""), "url": it.get("url", ""), "snippet": it.get("description") or f"DEV Community ({it.get('positive_reactions_count', 0)} reactions).", "published_date": it.get("published_at"), "engine": "devto", "engineRank": idx + 1}
            for idx, it in enumerate(json.loads(res["text"]))
            if it.get("title") and it.get("url")
        ]
        return {"engine": "devto", "ok": bool(results), "count": len(results), "latency_ms": round((time.perf_counter() - t0) * 1000), "error": None, "results": results}
    except Exception as exc:
        return {"engine": "devto", "ok": False, "count": 0, "latency_ms": round((time.perf_counter() - t0) * 1000), "error": str(exc)[:60], "results": []}


def _social_url_priority(url: str, platform: str) -> int:
    """Return 0 for posts/videos/reels, 1 for accounts/profiles, 2 for tags/discover/other."""
    try:
        path = (urlparse(url).path or "/").strip("/")
    except Exception:
        return 2
    low_p = path.lower()
    if not low_p:
        return 2
    if platform == "tiktok":
        if "/video/" in f"/{low_p}/" or "/photo/" in f"/{low_p}/":
            return 0
        if low_p.startswith("@") and "/" not in low_p:
            return 1
        return 2
    if platform == "instagram":
        first = low_p.split("/")[0]
        if first in ("reel", "reels", "p", "tv"):
            return 0
        if first not in ("popular", "explore", "tags", "stories", "accounts", "directory") and "/" not in low_p:
            return 1
        return 2
    return 2


def _blend_social_posts_and_accounts(items: list[dict], platform: str) -> list[dict]:
    """Order social hits so real posts/videos/reels lead while keeping top relevant accounts visible."""
    posts = [x for x in items if _social_url_priority(x.get("url") or "", platform) == 0]
    profiles = [x for x in items if _social_url_priority(x.get("url") or "", platform) == 1]
    others = [x for x in items if _social_url_priority(x.get("url") or "", platform) >= 2]
    if not posts:
        return profiles + others
    # Lead with top 2 posts, then top 1 profile (if any), then remaining posts, remaining profiles, tags/other last
    blended: list[dict] = []
    blended.extend(posts[:2])
    if profiles:
        blended.append(profiles[0])
    blended.extend(posts[2:])
    blended.extend(profiles[1:])
    blended.extend(others)
    return blended


_YV_TIKTOK_CARD_RE = re.compile(
    r'data-referenceurl=["\'](https?://(?:www\.|m\.)?tiktok\.com/@([A-Za-z0-9_.]+)/(video|photo)/(\d{8,24}))["\'](.*?)(?=data-referenceurl=|$)',
    re.I | re.S,
)
_YV_IMG_ALT_RE = re.compile(
    r'<img[^>]+src=["\'](https?://[^"\']+)["\'][^>]*?(?:alt|title)=["\']([^"\']*)["\']',
    re.I,
)
_BING_VRHM_RE = re.compile(r'\bvrhm=["\']([^"\']+)["\']')


def _parse_dur_seconds(raw: str) -> int | None:
    s = (raw or "").strip()
    if not s or ":" not in s:
        return None
    parts = s.split(":")
    try:
        vals = [int(p) for p in parts]
        if len(vals) == 2:
            return vals[0] * 60 + vals[1]
        if len(vals) == 3:
            return vals[0] * 3600 + vals[1] * 60 + vals[2]
    except ValueError:
        return None
    return None


def _matches_video_query(title: str, handle: str, query_tokens: list[str]) -> bool:
    if not query_tokens:
        return True
    hay = f"{title} {handle}".lower()
    return any(tok in hay for tok in query_tokens)


async def _search_yahoo_video_tiktok(
    query: str,
    *,
    limit: int = 8,
    timeout_s: float = 2.4,
    target_handle: str = "",
) -> dict:
    """Zero-cost TikTok video post discovery via Yahoo Video (returns HD vertical thumbnails & clean titles, immune to Yahoo Web 500s)."""
    t0 = time.perf_counter()
    import httpx
    from .security import BROWSER_UA

    clean_h = target_handle.lstrip("@").strip().lower()
    q_str = f"@{clean_h} tiktok" if clean_h else (f"tiktok {query}" if "tiktok" not in query.lower() else query)
    q_toks = [
        t for t in re.findall(r"[a-z0-9]{2,}", query.lower())
        if t not in ("tiktok", "video", "videos", "fyp", "viral", "terbaru", "shorts")
    ]
    results: list[dict] = []
    seen_ids: set[str] = set()
    try:
        hdrs = {
            "User-Agent": BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
        }
        async with httpx.AsyncClient(http2=False, follow_redirects=True, timeout=timeout_s) as cli:
            resp = await cli.get(f"https://video.search.yahoo.com/search/video?p={quote_plus(q_str)}", headers=hdrs)
        if 200 <= resp.status_code < 300:
            for m in _YV_TIKTOK_CARD_RE.finditer(resp.text or ""):
                raw_u, handle, kind, vid_id, tail = m.group(1), m.group(2), m.group(3).lower(), m.group(4), m.group(5)[:1600]
                if vid_id in seen_ids:
                    continue
                if clean_h and handle.lower() != clean_h:
                    continue
                m_img = _YV_IMG_ALT_RE.search(tail)
                img_url = html_lib.unescape(m_img.group(1)) if m_img else ""
                raw_t = html_lib.unescape(m_img.group(2)) if m_img else ""
                title = _WS_RE.sub(" ", re.sub(r"<[^>]+>", "", raw_t)).strip()
                if not clean_h and not _matches_video_query(title, handle, q_toks):
                    continue
                seen_ids.add(vid_id)
                canon_u = f"https://www.tiktok.com/@{handle}/{kind}/{vid_id}"
                results.append({
                    "title": (title or f"@{handle} TikTok {kind}")[:180],
                    "url": canon_u,
                    "snippet": title or f"TikTok {kind} by @{handle}",
                    "image_url": img_url or None,
                    "engine": "tiktok_search",
                    "engineRank": len(results) + 1,
                    "video_id": vid_id,
                    "author_handle": handle,
                })
                if len(results) >= limit:
                    break
        return {
            "engine": "yahoo_video_tiktok",
            "ok": bool(results),
            "count": len(results),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": None if results else "No Yahoo Video TikTok hits",
            "results": results,
        }
    except Exception as exc:
        return {
            "engine": "yahoo_video_tiktok",
            "ok": False,
            "count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": str(exc)[:60],
            "results": [],
        }


async def _search_bing_video_tiktok(
    query: str,
    *,
    limit: int = 8,
    timeout_s: float = 2.4,
    target_handle: str = "",
) -> dict:
    """Zero-cost TikTok video post discovery via Bing Video vrhm JSON (titles, durations, and Bing CDN thumbnails)."""
    t0 = time.perf_counter()
    import httpx
    from .security import BROWSER_UA

    clean_h = target_handle.lstrip("@").strip().lower()
    q_str = f"@{clean_h} tiktok" if clean_h else (f"{query} tiktok" if "tiktok" not in query.lower() else query)
    q_toks = [
        t for t in re.findall(r"[a-z0-9]{2,}", query.lower())
        if t not in ("tiktok", "video", "videos", "fyp", "viral", "terbaru", "shorts")
    ]
    results: list[dict] = []
    seen_ids: set[str] = set()
    try:
        hdrs = {
            "User-Agent": BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
        }
        async with httpx.AsyncClient(http2=False, follow_redirects=True, timeout=timeout_s) as cli:
            resp = await cli.get(f"https://www.bing.com/videos/search?q={quote_plus(q_str)}", headers=hdrs)
        if 200 <= resp.status_code < 300:
            for raw_j in _BING_VRHM_RE.findall(resp.text or ""):
                try:
                    obj = json.loads(html_lib.unescape(raw_j))
                except Exception:
                    continue
                u = str(obj.get("murl") or obj.get("pgurl") or "").strip()
                mv = re.match(r"^https?://(?:www\.|m\.)?tiktok\.com/@([A-Za-z0-9_.]+)/(video|photo)/(\d{8,24})", u, re.I)
                if not mv:
                    continue
                handle, kind, vid_id = mv.group(1), mv.group(2).lower(), mv.group(3)
                if vid_id in seen_ids:
                    continue
                if clean_h and handle.lower() != clean_h:
                    continue
                title = _WS_RE.sub(" ", str(obj.get("vt") or "")).strip()
                if not clean_h and not _matches_video_query(title, handle, q_toks):
                    continue
                seen_ids.add(vid_id)
                thid = str(obj.get("thid") or "").strip()
                img_url = f"https://tse1.mm.bing.net/th?id={quote_plus(thid)}&pid=Api" if thid else ""
                dur_s = _parse_dur_seconds(str(obj.get("du") or ""))
                canon_u = f"https://www.tiktok.com/@{handle}/{kind}/{vid_id}"
                results.append({
                    "title": (title or f"@{handle} TikTok {kind}")[:180],
                    "url": canon_u,
                    "snippet": title or f"TikTok {kind} by @{handle}",
                    "image_url": img_url or None,
                    "duration_s": dur_s,
                    "engine": "tiktok_search",
                    "engineRank": len(results) + 1,
                    "video_id": vid_id,
                    "author_handle": handle,
                })
                if len(results) >= limit:
                    break
        return {
            "engine": "bing_video_tiktok",
            "ok": bool(results),
            "count": len(results),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": None if results else "No Bing Video TikTok hits",
            "results": results,
        }
    except Exception as exc:
        return {
            "engine": "bing_video_tiktok",
            "ok": False,
            "count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": str(exc)[:60],
            "results": [],
        }


async def _search_social_site(
    platform: str,
    domain_root: str,
    query: str,
    limit: int = 8,
    timeout_s: float = 2.8,
    lang: str = "en",
    time_range: str = "any",
) -> dict:
    """Zero-cost social discovery engine querying public video & web indices scoped to TikTok / Instagram posts & accounts."""
    t0 = time.perf_counter()
    clean_q = re.sub(r"\b(?:tiktok|instagram|reels?|ig|site:\S+)\b", " ", query, flags=re.I)
    clean_q = _WS_RE.sub(" ", clean_q).strip() or query.strip()
    wants_shop = bool(re.search(r"\b(?:shop|store|beli|jual|harga|price|produk|product)\b", clean_q, re.I))

    def _collect(sources: list[dict], results: list[dict], seen: set[str], max_keep: int) -> None:
        for src in sources:
            for it in src.get("results") or []:
                u = it.get("url") or ""
                d = extract_domain(u)
                if domain_root not in d:
                    continue
                low_u = u.lower()
                path_clean = (urlparse(u).path or "/").strip("/").lower()
                if not path_clean or path_clean in ("en", "id", "discover", "explore", "foryou", "following", "live", "upload"):
                    continue
                if not wants_shop and (d.startswith("shop.") or "/pdp/" in low_u):
                    continue
                if any(bad in low_u for bad in ("/accounts/login", "/signup", "/about", "/legal", "/privacy", "/terms", "/login", "/community", "/safety")):
                    continue
                if u in seen:
                    # Merge missing thumbnail/duration onto existing item if newly discovered source has it
                    for ex in results:
                        if ex.get("url") == u:
                            if it.get("image_url") and not ex.get("image_url"):
                                ex["image_url"] = it["image_url"]
                            if it.get("duration_s") and not ex.get("duration_s"):
                                ex["duration_s"] = it["duration_s"]
                            break
                    continue
                seen.add(u)
                results.append({
                    **it,
                    "engine": f"{platform}_search",
                    "engineRank": len(results) + 1,
                })
                if len(results) >= max_keep:
                    return

    site_target = domain_root
    scoped_q = f"site:{site_target} {clean_q}"
    kw_q = f"{clean_q} {platform}"
    max_pool = max(limit + 8, 14)
    try:
        y_off = 1 if platform == "instagram" else 0
        per_req_to = min(timeout_s * 0.65, 2.1)

        if platform == "tiktok":
            # Run 3 independent zero-cost engines in parallel:
            # 1) Yahoo Video (direct TikTok /video/ posts + HD vertical thumbnails, no Yahoo Web 500s)
            # 2) Bing Video (direct TikTok /video/ posts + vrhm titles/durations/thumbnails)
            # 3) Yahoo Web (TikTok accounts + indexed likes/comments snippets — single primary-first call)
            r_yv, r_bv, r_yw = await asyncio.gather(
                asyncio.wait_for(_search_yahoo_video_tiktok(clean_q, limit=limit, timeout_s=per_req_to), timeout=per_req_to + 0.45),
                asyncio.wait_for(_search_bing_video_tiktok(clean_q, limit=limit, timeout_s=per_req_to), timeout=per_req_to + 0.45),
                asyncio.wait_for(
                    search_yahoo_web(scoped_q, limit=limit + 2, timeout_s=min(per_req_to, 1.8), lang=lang, time_range=time_range, base_offset=0),
                    timeout=min(per_req_to, 1.8) + 0.55,
                ),
                return_exceptions=True,
            )
            ok_sources = [s for s in (r_yv, r_bv, r_yw) if isinstance(s, dict)]
        else:
            r_y, r_b_site = await asyncio.gather(
                asyncio.wait_for(
                    search_yahoo_web(scoped_q, limit=limit + 2, timeout_s=per_req_to, lang=lang, time_range=time_range, base_offset=y_off),
                    timeout=per_req_to + 0.65,
                ),
                asyncio.wait_for(
                    search_bing_web(scoped_q, limit=limit + 2, timeout_s=min(per_req_to, 1.3), lang=lang, time_range=time_range),
                    timeout=min(per_req_to, 1.3) + 0.3,
                ),
                return_exceptions=True,
            )
            ok_sources = [s for s in (r_y, r_b_site) if isinstance(s, dict)]

        results: list[dict] = []
        seen: set[str] = set()
        _collect(ok_sources, results, seen, max_pool)

        post_count = sum(1 for r in results if _social_url_priority(r.get("url") or "", platform) == 0)

        # If TikTok returned < 2 real posts (e.g. niche regional phrases on SG edge returned only accounts),
        # run a fast parallel post-discovery pass: site:tiktok.com video + discovered @handle posts + broadened video query.
        if platform == "tiktok" and post_count < 2 and len(clean_q) >= 2:
            tt_post_tasks = [
                asyncio.wait_for(
                    search_yahoo_web(
                        f"site:{site_target} video {clean_q}",
                        limit=limit + 2,
                        timeout_s=1.55,
                        lang=lang,
                        time_range=time_range,
                        base_offset=1,
                    ),
                    timeout=1.8,
                )
            ]
            first_handle = ""
            for r in results:
                mp = re.match(r"^/@([A-Za-z0-9_.]{2,32})/?$", urlparse(r.get("url") or "").path or "")
                if mp:
                    first_handle = mp.group(1)
                    break
            if first_handle:
                tt_post_tasks.append(
                    asyncio.wait_for(
                        search_yahoo_web(
                            f"site:tiktok.com/@{first_handle}",
                            limit=6,
                            timeout_s=1.55,
                            lang=lang,
                            base_offset=2,
                        ),
                        timeout=1.8,
                    )
                )
            q_words = clean_q.split()
            if len(q_words) >= 3:
                broad_q = " ".join(q_words[:2])
                tt_post_tasks.append(
                    asyncio.wait_for(
                        _search_yahoo_video_tiktok(broad_q, limit=6, timeout_s=1.65),
                        timeout=1.85,
                    )
                )
            fb_tt = await asyncio.gather(*tt_post_tasks, return_exceptions=True)
            fb_tt_dicts = [s for s in fb_tt if isinstance(s, dict)]
            ok_sources.extend(fb_tt_dicts)
            _collect(fb_tt_dicts, results, seen, max_pool)

        # Typo resilience & DDG fallback ONLY if we still have < 2 social hits
        if len(results) < 2 and len(clean_q) >= 4:
            fallback_tasks = [
                asyncio.wait_for(
                    search_duckduckgo(kw_q, limit=limit + 2, timeout_s=1.2, lang=lang, time_range=time_range),
                    timeout=1.35,
                )
            ]
            try:
                from .suggest import get_suggestions
                sug = await asyncio.wait_for(
                    get_suggestions(clean_q, country="id" if lang == "id" else "global", limit=3),
                    timeout=0.9,
                )
                cand_q = ""
                for s_item in sug.get("suggestions") or []:
                    s_clean = re.sub(r"\b(?:tiktok|instagram|reels?)\b", " ", str(s_item), flags=re.I)
                    s_clean = _WS_RE.sub(" ", s_clean).strip()
                    if s_clean and s_clean.lower() != clean_q.lower():
                        cand_q = s_clean
                        break
                if cand_q:
                    if platform == "tiktok":
                        fallback_tasks.append(
                            asyncio.wait_for(_search_yahoo_video_tiktok(cand_q, limit=limit, timeout_s=1.6), timeout=1.8)
                        )
                    else:
                        fallback_tasks.append(
                            asyncio.wait_for(
                                search_yahoo_web(
                                    f"site:{site_target} {cand_q}",
                                    limit=limit + 2,
                                    timeout_s=1.45,
                                    lang=lang,
                                    time_range=time_range,
                                    base_offset=y_off + 1,
                                ),
                                timeout=1.65,
                            )
                        )
            except Exception:
                pass
            fb_out = await asyncio.gather(*fallback_tasks, return_exceptions=True)
            fb_dicts = [s for s in fb_out if isinstance(s, dict)]
            ok_sources.extend(fb_dicts)
            _collect(fb_dicts, results, seen, max_pool)

        # Blend posts ahead of accounts/tags and re-assign engineRank for RRF
        ordered_res = _blend_social_posts_and_accounts(results, platform)[:limit]
        for idx_r, item in enumerate(ordered_res):
            item["engineRank"] = idx_r + 1

        upstream_ok = any(src.get("ok") for src in ok_sources)
        return {
            "engine": f"{platform}_search",
            "ok": bool(ordered_res) or upstream_ok,
            "count": len(ordered_res),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": None if ordered_res else f"No public {platform} index hits",
            "results": ordered_res,
        }
    except Exception as exc:
        return {
            "engine": f"{platform}_search",
            "ok": False,
            "count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "error": str(exc)[:60],
            "results": [],
        }


async def search_tiktok(
    query: str, limit: int = 8, timeout_s: float = 2.8, lang: str = "en", time_range: str = "any"
) -> dict:
    return await _search_social_site("tiktok", "tiktok.com", query, limit=limit, timeout_s=timeout_s, lang=lang, time_range=time_range)


async def search_instagram(
    query: str, limit: int = 8, timeout_s: float = 2.8, lang: str = "en", time_range: str = "any"
) -> dict:
    return await _search_social_site("instagram", "instagram.com", query, limit=limit, timeout_s=timeout_s, lang=lang, time_range=time_range)


ENGINE_RUNNERS = {
    "bing_web": search_bing_web,
    "bing_rss": search_bing_rss,
    "bing_news": search_bing_news,
    "duckduckgo": search_duckduckgo,
    "yahoo_web": search_yahoo_web,
    "yahoo_finance": search_yahoo_finance,
    "youtube": search_youtube,
    "tiktok_search": search_tiktok,
    "instagram_search": search_instagram,
    "wikipedia": search_wikipedia,
    "wikipedia_id": search_wikipedia_id,
    "wikidata": search_wikidata,
    "google_news": search_google_news,
    "google_news_id": search_google_news_id,
    "mdn": search_mdn,
    "hackernews": search_hackernews,
    "github": search_github,
    "stackoverflow": search_stackoverflow,
    "softwareengineering_se": search_softwareengineering_se,
    "npm": search_npm,
    "pypi": search_pypi,
    "crates_io": search_crates_io,
    "dockerhub": search_dockerhub,
    "devto": search_devto,
    "huggingface_models": search_huggingface_models,
    "huggingface_papers": search_huggingface_papers,
    "semantic_scholar": search_semantic_scholar,
    "arxiv": search_arxiv,
    "openalex": search_openalex,
    "crossref": search_crossref,
    "europepmc": search_europepmc,
}

ENGINE_WEIGHTS = {
    "bing_web": 1.55,
    "duckduckgo": 1.50,
    "yahoo_web": 1.42,
    "yahoo_finance": 1.38,
    "bing_rss": 1.25,
    "bing_news": 1.20,
    "youtube": 1.15,
    "tiktok_search": 2.45,
    "instagram_search": 2.45,
    "wikipedia": 1.32,
    "wikipedia_id": 1.32,
    "mdn": 1.32,
    "github": 1.24,
    "stackoverflow": 1.24,
    "softwareengineering_se": 1.15,
    "hackernews": 1.15,
    "arxiv": 1.28,
    "semantic_scholar": 1.25,
    "huggingface_papers": 1.22,
    "huggingface_models": 1.18,
    "openalex": 1.18,
    "crossref": 1.15,
    "europepmc": 1.12,
    "google_news": 1.20,
    "google_news_id": 1.22,
    "npm": 1.08,
    "pypi": 1.12,
    "crates_io": 1.08,
    "dockerhub": 1.05,
    "wikidata": 0.98,
    "devto": 1.02,
}


def detect_topic(query: str, requested_topic: str = "auto") -> str:
    req = (requested_topic or "auto").lower().strip()
    if req != "auto":
        return req
    q = query.lower()
    if re.search(r"\b(tiktok|instagram|ig\s+reels?|reels?|fyp|influencer|selebgram)\b", q) or re.search(r"(?:^|\s)@[a-z0-9_.]{3,}", q):
        return "social"
    if re.search(
        r"\b(stock|stocks|saham|ihsg|idx|bbca|bmri|bbri|tlkm|nasdaq|nyse|s&p\s*500|dow\s*jones|earnings|dividend|dividen|etf|bitcoin|btc|ethereum|crypto|kurs|rupiah|forex|inflation|inflasi|market\s*cap|ticker|ipo|obligasi|yield)\b",
        q,
    ):
        return "finance"
    if re.search(r"\b(paper|arxiv|transformer|neural|theorem|study|journal|benchmark|dataset|algorithm|citation|doi|huggingface|llm model)\b", q):
        return "research"
    if re.search(r"\b(latest|today|2025|2026|news|announced|release|breaking|launched|berita|terbaru)\b", q):
        return "news"
    if re.search(r"\b(api|sdk|react|next\.?js|python|cpython|c\+\+|node|rust|golang|typescript|sql|duckdb|docker|kubernetes|github|error|npm|pip|fastapi|mcp|cli|framework|stream|http|css|html|crate)\b", q):
        return "tech"
    return "general"


_LOCALE_ENGINES = {"bing_web", "duckduckgo", "yahoo_web", "tiktok_search", "instagram_search"}
_TIME_RANGE_ENGINES = {"bing_web", "bing_news", "duckduckgo", "yahoo_web", "google_news", "google_news_id", "tiktok_search", "instagram_search"}


def select_engines(topic: str, requested_engines: list[str] | None = None, is_regional_id: bool = False) -> list[str]:
    if requested_engines:
        valid = [e for e in requested_engines if e in ENGINE_RUNNERS]
        if valid:
            return valid
    if topic == "social":
        return [
            "tiktok_search",
            "instagram_search",
            "youtube",
            "bing_web",
            "duckduckgo",
            "google_news_id" if is_regional_id else "google_news",
        ]
    if topic == "finance":
        return [
            "yahoo_finance",
            "google_news_id" if is_regional_id else "google_news",
            "bing_news",
            "bing_web",
            "duckduckgo",
            "yahoo_web",
            "google_news" if is_regional_id else "google_news_id",
            "wikipedia",
        ]
    if topic == "deep":
        return [
            "bing_web", "duckduckgo", "yahoo_web", "youtube", "tiktok_search", "instagram_search",
            "wikipedia_id" if is_regional_id else "wikipedia",
            "wikipedia" if is_regional_id else "wikipedia_id",
            "google_news_id" if is_regional_id else "google_news",
            "google_news" if is_regional_id else "google_news_id",
            "bing_news", "mdn", "github", "stackoverflow", "hackernews", "arxiv", "semantic_scholar",
        ]
    if topic == "tech":
        return [
            "bing_web", "duckduckgo", "yahoo_web", "mdn", "github", "stackoverflow",
            "softwareengineering_se", "hackernews", "npm", "pypi", "crates_io", "dockerhub",
        ]
    if topic == "research":
        return [
            "arxiv", "semantic_scholar", "huggingface_papers", "huggingface_models",
            "crossref", "europepmc", "wikipedia", "bing_web", "duckduckgo",
        ]
    if topic == "news":
        if is_regional_id:
            return ["google_news_id", "bing_news", "bing_web", "duckduckgo", "yahoo_web", "youtube", "google_news", "hackernews"]
        return ["google_news", "google_news_id", "bing_news", "bing_web", "duckduckgo", "yahoo_web", "hackernews", "youtube"]
    if is_regional_id:
        return ["bing_web", "duckduckgo", "yahoo_web", "youtube", "wikipedia_id", "google_news_id", "wikipedia", "google_news"]
    return ["bing_web", "duckduckgo", "yahoo_web", "youtube", "wikipedia", "wikipedia_id", "google_news", "google_news_id"]


async def _call_engine(name: str, query: str, limit: int, timeout_s: float, lang: str, time_range: str = "any") -> dict:
    runner = ENGINE_RUNNERS[name]
    kwargs = {}
    if name in _LOCALE_ENGINES:
        kwargs["lang"] = lang
    if name in _TIME_RANGE_ENGINES:
        kwargs["time_range"] = time_range
    return await runner(query, limit, timeout_s, **kwargs)


# =============================================================================
# v7.0 Google-Style Search Operator Parser & Contextual Follow-Up Engine
# =============================================================================
_OP_SITE_EXCL_RE = re.compile(r"(?:^|\s)-site:([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})(?=\s|$)", re.IGNORECASE)
_OP_SITE_INCL_RE = re.compile(r"(?:^|\s)site:([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})(?=\s|$)", re.IGNORECASE)
_OP_FILETYPE_RE = re.compile(r"(?:^|\s)(?:filetype|ext):([a-zA-Z0-9]{2,6})(?=\s|$)", re.IGNORECASE)
_OP_EXACT_RE = re.compile(r'"([^"]{2,100})"')
_OP_EXCL_TERM_RE = re.compile(r"(?:^|\s)-([a-zA-Z0-9_]{2,32})(?=\s|$)")
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"(?:\b(?:it|its|they|their|them|this|that|these|those|how\s+about|what\s+about|and\s+what|"
    r"itu|ini|nya|harganya|kelebihannya|kekurangannya|alternatifnya|bagaimana\s+dengan)\b|"
    r"^(?:compare|pricing|price|cost|vs|versus|alternative|alternatives|pros|cons|features|bandingkan|kelebihan|kekurangan)\b)",
    re.IGNORECASE,
)


def parse_search_operators(raw_query: str) -> dict:
    """Parse site:, -site:, filetype:/ext:, \"exact phrase\", and -exclude from query."""
    s = (raw_query or "").strip()
    include_sites: list[str] = []
    exclude_sites: list[str] = []
    exact_phrases: list[str] = []
    excluded_terms: list[str] = []
    required_ext = ""

    def _cap_excl_site(m):
        dom = m.group(1).lower().removeprefix("www.")
        if dom and dom not in exclude_sites:
            exclude_sites.append(dom)
        return " "

    def _cap_incl_site(m):
        dom = m.group(1).lower().removeprefix("www.")
        if dom and dom not in include_sites:
            include_sites.append(dom)
        return " "

    def _cap_ft(m):
        nonlocal required_ext
        required_ext = m.group(1).lower()
        return " "

    s = _OP_SITE_EXCL_RE.sub(_cap_excl_site, s)
    s = _OP_SITE_INCL_RE.sub(_cap_incl_site, s)
    s = _OP_FILETYPE_RE.sub(_cap_ft, s)

    for m in _OP_EXACT_RE.finditer(s):
        phrase = m.group(1).strip()
        if phrase and phrase not in exact_phrases:
            exact_phrases.append(phrase)
    # Keep quoted terms in clean_query (unquoted) so engines recall them, while C99 enforces exact match
    s_no_quotes = _OP_EXACT_RE.sub(lambda m: f" {m.group(1).strip()} ", s)

    def _cap_excl_term(m):
        term = m.group(1).strip().lower()
        if term and term not in excluded_terms:
            excluded_terms.append(term)
        return " "

    s_clean = _OP_EXCL_TERM_RE.sub(_cap_excl_term, s_no_quotes)
    s_clean = _WS_RE.sub(" ", s_clean).strip()
    if not s_clean and exact_phrases:
        s_clean = " ".join(exact_phrases)
    if not s_clean and include_sites:
        s_clean = include_sites[0]

    has_ops = bool(include_sites or exclude_sites or exact_phrases or excluded_terms or required_ext)
    return {
        "clean_query": s_clean or raw_query.strip(),
        "include_sites": include_sites,
        "exclude_sites": exclude_sites,
        "exact_phrases": exact_phrases,
        "excluded_terms": excluded_terms,
        "filetype": required_ext,
        "has_operators": has_ops,
    }


def _apply_followup_context(query: str, history: list | None) -> tuple[str, str | None]:
    """Rewrite pronoun/short follow-up queries using prior conversation topic context."""
    if not history or not isinstance(history, list):
        return query, None
    q = (query or "").strip()
    if not q or len(q.split()) > 12:
        return query, None

    prev_queries = [
        str(h.get("query") if isinstance(h, dict) else h).strip()
        for h in history[-3:]
        if (isinstance(h, dict) and h.get("query")) or isinstance(h, str)
    ]
    prev_queries = [pq for pq in prev_queries if pq]
    if not prev_queries:
        return query, None

    anchor = prev_queries[-1]
    q_toks = set(_scoutcore.tokenize(q, 12))
    a_toks = _scoutcore.tokenize(anchor, 8)
    # Only rewrite when query looks like a dependent follow-up (pronoun/short modifier & low overlap with anchor)
    if a_toks and (len(q.split()) <= 5 or _FOLLOWUP_PRONOUN_RE.search(q)) and not (q_toks & set(a_toks[:3])):
        ctx_prefix = " ".join(a_toks[:4])
        rewritten = f"{ctx_prefix} {q}".strip()
        return rewritten, ctx_prefix
    return query, None


def _build_suggested_followups(
    query: str,
    results: list[dict],
    lang_code: str = "en",
    instant_card: dict | None = None,
) -> list[str]:
    """Generate 3 fast, zero-cost, context-aware follow-up suggestions."""
    q = (query or "").strip()
    if not q:
        return []
    ctype = (instant_card or {}).get("type")
    if ctype == "weather":
        loc = (instant_card or {}).get("location", "").split(",")[0].strip() or q
        return (
            [f"Prakiraan cuaca {loc} minggu ini", f"Kualitas udara {loc} hari ini", f"Wisata populer di {loc}"]
            if lang_code == "id"
            else [f"{loc} air quality index today", f"Best time to visit {loc}", f"{loc} 14 day weather outlook"]
        )
    if ctype == "finance":
        sym = (instant_card or {}).get("symbol") or q
        return [
            f"{sym} latest earnings report 2026",
            f"{sym} analyst price target and valuation",
            f"{sym} competitors comparison",
        ]
    if ctype == "currency":
        fc = (instant_card or {}).get("from_currency", "USD")
        tc = (instant_card or {}).get("to_currency", "IDR")
        return [
            f"{fc} to {tc} exchange rate trend 2026",
            f"1000 {fc} to {tc}",
            f"Best way to transfer {fc} to {tc}",
        ]

    # Pull top entity keywords from results for rich, non-generic follow-ups
    has_product = any((r.get("rich_snippet") or {}).get("type") == "Product" for r in results[:5])
    if lang_code == "id":
        out = [
            f"{q} spesifikasi dan review lengkap" if has_product else f"{q} analisis dan perkembangan terbaru 2026",
            f"Perbandingan harga {q} terbaru" if has_product else f"Kelebihan dan kekurangan {q}",
            f"{q} filetype:pdf",
        ]
    else:
        out = [
            f"{q} specifications and reviews" if has_product else f"{q} latest 2026 developments",
            f"{q} pricing and alternatives comparison",
            f"{q} filetype:pdf",
        ]
    return out[:3]


async def _gather_with_soft_deadline(
    engine_names: list[str],
    upstream_query: str,
    raw_query: str,
    limit: int,
    hard_timeout_s: float,
    soft_deadline_s: float,
    min_engines_for_early_exit: int = 3,
    lang: str = "en",
    time_range: str = "any",
    on_engine_result=None,
) -> list[dict]:
    """Event-driven FIRST_COMPLETED hedged quorum fanout: exits the instant consensus lands (zero straggler barrier)."""
    q_toks = set(_scoutcore.tokenize(raw_query))
    primary_web = {"duckduckgo", "yahoo_web", "bing_web", "bing_rss", "youtube", "yahoo_finance", "tiktok_search", "instagram_search"}
    social_must_wait = {"tiktok_search", "instagram_search"}

    def _matched_count(resp: dict) -> int:
        if not resp.get("ok") or not resp.get("results"):
            return 0
        if not q_toks:
            return len(resp["results"])
        good = 0
        for item in resp["results"]:
            hay = f"{item.get('title', '')} {item.get('snippet', '')} {item.get('url', '')}".lower()
            if any((t in hay or (len(t) >= 4 and t[:4] in hay)) for t in q_toks):
                good += 1
        return good

    responses_by_name: dict[str, dict] = {}
    tasks: dict[asyncio.Task, str] = {}
    for name in engine_names:
        skip, skip_reason = should_skip_engine(name)
        if skip:
            responses_by_name[name] = {
                "engine": name,
                "ok": False,
                "count": 0,
                "latency_ms": 0,
                "error": skip_reason or "circuit-open",
                "results": [],
            }
            continue
        tasks[asyncio.create_task(_call_engine(name, upstream_query, limit, hard_timeout_s, lang, time_range))] = name

    if not tasks:
        return [responses_by_name[name] for name in engine_names]

    t_start = time.perf_counter()
    pending: set[asyncio.Task] = set(tasks.keys())
    good_engines = 0
    good_cands = 0
    primary_done = 0
    quorum_reached_at: float | None = None
    grace_after_quorum_s = 0.12  # Allow ultra-close peers (e.g. bing_web 10ms behind bing_rss) to land free

    while pending:
        elapsed = time.perf_counter() - t_start
        has_social_pending = any(tasks[t] in social_must_wait for t in pending)
        has_primary_pending = any(tasks[t] in primary_web for t in pending)
        quorum_ok = (
            not has_social_pending
            and (
                (good_engines >= min_engines_for_early_exit and good_cands >= 14 and primary_done >= 2)
                or (good_engines >= 2 and good_cands >= 14 and primary_done >= 2 and elapsed >= 0.45)
                or (good_engines >= 2 and good_cands >= 12 and not has_primary_pending)
            )
        )
        if quorum_ok and quorum_reached_at is None:
            quorum_reached_at = elapsed

        if quorum_reached_at is not None:
            rem_grace = grace_after_quorum_s - (elapsed - quorum_reached_at)
            if rem_grace <= 0.0:
                break
            wait_s = min(rem_grace, max(0.02, hard_timeout_s - elapsed))
        elif elapsed >= soft_deadline_s and not has_social_pending and (good_cands >= 10 or primary_done >= 2):
            break
        else:
            rem_hard = hard_timeout_s - elapsed
            if rem_hard <= 0.0:
                break
            # Wake up at soft_deadline_s (or 0.45s quorum check) so we never oversleep
            next_gate = soft_deadline_s if elapsed < soft_deadline_s else hard_timeout_s
            if good_engines >= 2 and good_cands >= 14 and primary_done >= 2 and elapsed < 0.45:
                next_gate = min(next_gate, 0.45)
            wait_s = max(0.02, min(rem_hard, next_gate - elapsed))

        newly_done, pending = await asyncio.wait(pending, timeout=wait_s, return_when=asyncio.FIRST_COMPLETED)
        if not newly_done:
            continue

        for t in newly_done:
            name = tasks[t]
            try:
                r = t.result()
                responses_by_name[name] = r
                record_engine_outcome(
                    name,
                    ok=bool(r.get("ok")),
                    latency_ms=int(r.get("latency_ms") or 0),
                    count=int(r.get("count") or 0),
                    error=r.get("error"),
                )
                mc = _matched_count(r)
                if mc > 0:
                    good_engines += 1
                    good_cands += mc
                    if name in primary_web:
                        primary_done += 1
                if on_engine_result is not None and r.get("ok") and r.get("results"):
                    try:
                        await on_engine_result(r)
                    except Exception:
                        pass
            except Exception as exc:
                err_msg = str(exc)[:60]
                responses_by_name[name] = {"engine": name, "ok": False, "count": 0, "latency_ms": round(elapsed * 1000), "error": err_msg, "results": []}
                record_engine_outcome(name, ok=False, latency_ms=round(elapsed * 1000), count=0, error=err_msg)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000)
    for t in pending:
        name = tasks[t]
        t.cancel()
        responses_by_name[name] = {"engine": name, "ok": False, "count": 0, "latency_ms": elapsed_ms, "error": "Tail-cut (fast consensus ready)", "results": []}

    return [responses_by_name[name] for name in engine_names]


async def _run_expanded_fanout(
    expanded_query: str, lang: str, limit: int, deadline_s: float, time_range: str = "any"
) -> list[dict]:
    """Run lightweight concurrent entity sub-query on complementary engines without double-hitting Bing/DDG."""
    wiki_fn = search_wikipedia_id if lang == "id" else search_wikipedia
    tasks = [
        asyncio.create_task(
            search_yahoo_web(expanded_query, limit=min(limit, 8), timeout_s=deadline_s, lang=lang, time_range=time_range)
        ),
        asyncio.create_task(wiki_fn(expanded_query, limit=min(limit, 5), timeout_s=deadline_s)),
    ]
    try:
        done, pending = await asyncio.wait(tasks, timeout=deadline_s)
        for p in pending:
            p.cancel()
        out = []
        for t in done:
            try:
                r = t.result()
                if isinstance(r, dict) and r.get("ok") and r.get("results"):
                    out.append(r)
            except Exception:
                pass
        return out
    except Exception:
        for t in tasks:
            t.cancel()
        return []


async def run_web_search(params: dict) -> dict:
    t0 = time.perf_counter()
    raw_input_query = str(params.get("query") or "").strip()
    if not raw_input_query:
        raise ValueError("Query is required")

    # Apply optional conversational follow-up context (history=[{query, summary}, ...])
    contextual_query, followup_context = _apply_followup_context(raw_input_query, params.get("history"))

    # Parse Google-style search operators (site:, -site:, filetype:pdf, "exact", -exclude)
    ops = parse_search_operators(contextual_query)
    query = ops["clean_query"]
    exact_phrases = ops["exact_phrases"]
    excluded_terms = ops["excluded_terms"]
    required_filetype = ops["filetype"]

    max_results = max(1, min(int(params.get("max_results") or params.get("maxResults") or 10), 25))
    search_depth = "advanced" if (params.get("search_depth") == "advanced" or params.get("searchDepth") == "advanced") else "basic"
    requested_topic = str(params.get("topic") or "auto").lower()
    if required_filetype == "pdf" and requested_topic == "auto":
        resolved_topic = "research"
    else:
        resolved_topic = detect_topic(query, requested_topic)
    time_range = _normalize_time_range(params.get("time_range") or params.get("timeRange"), params.get("days"))
    include_raw_content = bool(params.get("include_raw_content") or params.get("includeRawContent"))
    include_content = bool(
        params.get("include_content")
        or include_raw_content
        or params.get("text")
        or search_depth == "advanced"
        or resolved_topic == "deep"
    )
    rerank_passages = bool(params.get("rerank_passages") or params.get("rerankPassages") or include_content)
    include_images = bool(
        params.get("include_images")
        or params.get("includeImages")
        or params.get("include_image_descriptions")
    )
    scrape_mode = (
        "camoufox"
        if str(params.get("scrape_mode") or params.get("scrapeMode") or "fast").lower().strip()
        in ("camoufox", "browser", "render")
        else "fast"
    )
    include_answer = params.get("include_answer", True) is not False
    include_domains = list(dict.fromkeys(
        [d.lower().removeprefix("www.") for d in (params.get("include_domains") or []) if d] + ops["include_sites"]
    ))
    exclude_domains = list(dict.fromkeys(
        [d.lower().removeprefix("www.") for d in (params.get("exclude_domains") or []) if d] + ops["exclude_sites"]
    ))
    use_cache = params.get("use_cache", True) is not False
    bypass_memory = bool(params.get("bypass_memory", False))

    # Sync personal Mini-Navboost signals (instant in-memory hit after first warm load)
    await refresh_signals_if_needed()

    # Fast C language/region detection with explicit Tavily-compatible country override
    lang_info = _scoutcore.detect_language(query)
    req_country = str(params.get("country") or "auto").lower().strip()
    if req_country in ("id", "indonesia", "id-id"):
        is_regional_id = True
        resolved_country = "id"
    elif req_country in ("global", "us", "en", "world", "international", "gb", "uk"):
        is_regional_id = False
        resolved_country = "us" if req_country == "us" else "global"
    else:
        is_regional_id = bool(lang_info.get("is_regional_id"))
        resolved_country = "id" if is_regional_id else "global"
    lang_code = "id" if is_regional_id else "en"

    cache_payload = {
        "cacheVer": "7.1.6",
        "query": contextual_query.lower(),
        "maxResults": max_results,
        "searchDepth": search_depth,
        "includeContent": include_content,
        "includeRawContent": include_raw_content,
        "rerankPassages": rerank_passages,
        "includeImages": include_images,
        "scrapeMode": scrape_mode,
        "includeAnswer": include_answer,
        "topic": resolved_topic,
        "timeRange": time_range,
        "country": resolved_country,
        "lang": lang_code,
        "includeDomains": include_domains,
        "excludeDomains": exclude_domains,
        "exactPhrases": exact_phrases,
        "excludedTerms": excluded_terms,
        "filetype": required_filetype,
        "engines": params.get("engines"),
        "signalsVer": get_signals_version(),
    }

    hit, tier, cached_data = await get_cached(
        "search", cache_payload, use_cache=use_cache, bypass_memory=bypass_memory
    )
    if hit and cached_data:
        return {
            **cached_data,
            "cache_hit": True,
            "cache_tier": tier,
            "response_time_ms": round((time.perf_counter() - t0) * 1000),
        }

    upstream_parts = [query]
    if len(include_domains) == 1:
        upstream_parts.append(f"site:{include_domains[0]}")
    elif len(include_domains) == 2:
        upstream_parts.append(f"({' OR '.join(f'site:{d}' for d in include_domains)})")
    if required_filetype:
        upstream_parts.append(f"filetype:{required_filetype}")
    upstream_query = " ".join(upstream_parts).strip()

    selected_engines = select_engines(resolved_topic, params.get("engines"), is_regional_id=is_regional_id)
    if include_domains and all(("tiktok.com" in d or "instagram.com" in d) for d in include_domains):
        social_focused = []
        if any("tiktok.com" in d for d in include_domains):
            social_focused.append("tiktok_search")
        if any("instagram.com" in d for d in include_domains):
            social_focused.append("instagram_search")
        selected_engines = social_focused
    else:
        if any("tiktok.com" in d for d in include_domains) and "tiktok_search" not in selected_engines:
            selected_engines = ["tiktok_search"] + selected_engines
        if any("instagram.com" in d for d in include_domains) and "instagram_search" not in selected_engines:
            selected_engines = ["instagram_search"] + selected_engines
    if resolved_topic == "social" or (include_domains and all(("tiktok.com" in d or "instagram.com" in d) for d in include_domains)):
        hard_timeout_s = 3.6
        soft_deadline_s = 2.2
    else:
        hard_timeout_s = 2.6 if (search_depth == "advanced" or resolved_topic in ("deep", "research")) else 2.15
        soft_deadline_s = 1.55 if resolved_topic in ("deep", "research") else 1.15
    min_early = 4 if resolved_topic == "deep" else 3

    expanded_q = _maybe_build_expanded_query(query, include_domains) if not ops["has_operators"] else None

    speculative_tasks: dict[str, asyncio.Task] = {}
    want_speculative = bool(include_content or rerank_passages)
    spec_limit = min(int(params.get("content_limit") or (4 if rerank_passages else 3)), 3)
    spec_ext_timeout = 5.5 if scrape_mode == "camoufox" else 3.2

    async def _on_first_engine(resp: dict) -> None:
        if not want_speculative or len(speculative_tasks) >= spec_limit:
            return
        for item in (resp.get("results") or [])[:4]:
            if len(speculative_tasks) >= spec_limit:
                break
            u = normalize_url(item.get("url") or "")
            d = extract_domain(u)
            if not u or not d or u in speculative_tasks:
                continue
            if d in _LOGIN_SPAM_DOMAINS or (not include_domains and is_domain_blocked(d)):
                continue
            if include_domains and not any(d == inc or d.endswith(f".{inc}") for inc in include_domains):
                continue
            if exclude_domains and any(d == exc or d.endswith(f".{exc}") for exc in exclude_domains):
                continue
            speculative_tasks[u] = asyncio.create_task(
                extract_single_url(
                    u,
                    max_chars=9000,
                    timeout_s=spec_ext_timeout,
                    use_cache=use_cache,
                    mode=scrape_mode,
                )
            )

    # Run primary engines, optional expanded entity fanout, images, and Knowledge Cards strictly in parallel!
    main_task = asyncio.create_task(
        _gather_with_soft_deadline(
            selected_engines,
            upstream_query,
            query,
            max(max_results, 8),
            hard_timeout_s,
            soft_deadline_s,
            min_engines_for_early_exit=min_early,
            lang=lang_code,
            time_range=time_range,
            on_engine_result=_on_first_engine if want_speculative else None,
        )
    )
    exp_task = (
        asyncio.create_task(_run_expanded_fanout(expanded_q, lang_code, max(max_results, 8), soft_deadline_s, time_range=time_range))
        if expanded_q
        else None
    )
    img_task = (
        asyncio.create_task(_fetch_query_images(query, limit=6, timeout_s=min(1.1, soft_deadline_s)))
        if include_images
        else None
    )
    include_knowledge = params.get("include_knowledge", True) is not False and not ops["has_operators"]
    kp_task = (
        asyncio.create_task(build_knowledge_and_cards(query, topic=resolved_topic, lang_hint=lang_code))
        if include_knowledge
        else None
    )

    engine_responses = await main_task
    aux_tasks = [t for t in (exp_task, img_task, kp_task) if t is not None and not t.done()]
    if aux_tasks:
        await asyncio.wait(aux_tasks, timeout=0.22)
        for t in aux_tasks:
            if not t.done():
                t.cancel()

    def _safe_task_res(task: asyncio.Task | None, default):
        if task is None or not task.done() or task.cancelled():
            return default
        try:
            return task.result()
        except Exception:
            return default

    expanded_responses = _safe_task_res(exp_task, [])
    fetched_images = _safe_task_res(img_task, [])
    kp_bundle = _safe_task_res(kp_task, {"instant_card": None, "knowledge_panel": None})
    instant_card = kp_bundle.get("instant_card") if isinstance(kp_bundle, dict) else None
    knowledge_panel = kp_bundle.get("knowledge_panel") if isinstance(kp_bundle, dict) else None

    did_you_mean = next((e.get("corrected_query") for e in engine_responses if e.get("corrected_query")), None)
    rank_query = did_you_mean or query

    q_lower = query.lower()
    allow_login_domains = any(k in q_lower for k in ("drive", "login", "sign in", "account"))

    by_url: dict[str, dict] = {}

    def _merge_engine_response(resp: dict, weight_scale: float = 1.0, source_suffix: str = "") -> None:
        if not resp.get("ok") or not resp.get("results"):
            return
        weight = ENGINE_WEIGHTS.get(resp["engine"], 1.0) * weight_scale
        src_label = f"{resp['engine']}{source_suffix}"
        for item in resp["results"]:
            norm_url = normalize_url(item["url"])
            domain = extract_domain(norm_url)
            if not domain:
                continue
            if not allow_login_domains and domain in _LOGIN_SPAM_DOMAINS:
                continue
            if include_domains and not any(domain == d or domain.endswith(f".{d}") for d in include_domains):
                continue
            if exclude_domains and any(domain == d or domain.endswith(f".{d}") for d in exclude_domains):
                continue
            if not include_domains and is_domain_blocked(domain):
                continue

            rrf = weight / (18.0 + item.get("engineRank", 1))
            if norm_url in by_url:
                ex = by_url[norm_url]
                ex["rrf_score"] += rrf
                if src_label not in ex["sources"]:
                    ex["sources"].append(src_label)
                if len(item.get("snippet") or "") > len(ex["snippet"]):
                    ex["snippet"] = item.get("snippet") or ""
                if not ex.get("published_date") and item.get("published_date"):
                    ex["published_date"] = item.get("published_date")
                if not ex.get("image_url") and item.get("image_url"):
                    ex["image_url"] = item.get("image_url")
            else:
                by_url[norm_url] = {
                    "title": item["title"],
                    "url": norm_url,
                    "domain": domain,
                    "snippet": item.get("snippet") or "",
                    "published_date": item.get("published_date"),
                    "image_url": item.get("image_url"),
                    "sources": [src_label],
                    "rrf_score": rrf,
                    "content": "",
                }

    for resp in engine_responses:
        _merge_engine_response(resp, weight_scale=1.0)
    for exp_resp in expanded_responses:
        _merge_engine_response(exp_resp, weight_scale=0.88, source_suffix=":exp")

    candidates = list(by_url.values())

    # Native C99 strict operator filter ("exact phrase", -exclude, filetype:pdf)
    operators_filtered = 0
    if candidates and (exact_phrases or excluded_terms or required_filetype):
        op_res = _scoutcore.filter_operators(candidates, exact_phrases, excluded_terms, required_filetype)
        kept = op_res.get("kept_indices") or []
        ext_hits = set(op_res.get("ext_matched_indices") or [])
        operators_filtered = int(op_res.get("filtered_count") or 0)
        if kept:
            if required_filetype and ext_hits:
                # Prioritize matching filetype (e.g. .pdf), keep exact/neg-filtered set
                pdf_first = [candidates[i] for i in kept if i in ext_hits]
                rest = [candidates[i] for i in kept if i not in ext_hits]
                for c in pdf_first:
                    c["rrf_score"] = c.get("rrf_score", 0.04) + 0.09
                candidates = pdf_first + rest[: max(0, max_results - len(pdf_first))]
            else:
                candidates = [candidates[i] for i in kept]
        elif exact_phrases or excluded_terms:
            # Strict operator enforcement: if nothing matches -exclude/"exact", respect empty rather than leaking excluded terms
            if excluded_terms and not exact_phrases:
                candidates = []

    # Native C BM25F + Bigram Proximity + Fuzzy 3-gram + Phonetic + Cross-Lingual + MMR Diversity Ranker
    recency_mult = 1.8 if time_range != "any" else 1.0
    c_rank_t0 = time.perf_counter()
    c_input = [
        {
            "title": c["title"],
            "url": c["url"],
            "domain": c["domain"],
            "snippet": c["snippet"],
            "content": c["content"],
            "rrf_score": c["rrf_score"],
            "source_count": len(c["sources"]),
            "authority": get_domain_authority(c["domain"]),
            "recency": min(1.8, _compute_recency(c.get("published_date")) * recency_mult),
        }
        for c in candidates
    ]

    # Request extra slots so we can prune noise and collapse syndicated duplicates cleanly
    ranked_meta = _scoutcore.rank_results(rank_query, c_input, min(len(c_input), max_results + 14), 0.84) if c_input else []
    c_rank_ms = round((time.perf_counter() - c_rank_t0) * 1000, 3)

    matched_only = [
        rm
        for rm in ranked_meta
        if (
            rm["coverage"] > 0.0
            or rm.get("fuzzy", 0.0) >= 0.45
            or rm.get("phonetic", 0.0) >= 0.55
            or rm.get("cross_lingual", 0.0) >= 0.50
        )
    ]
    pool_meta = matched_only if matched_only else ranked_meta

    # Zero-cost C99 512-dim subword + bilingual semantic hash cosine rerank (<0.25 ms)
    c_sem_t0 = time.perf_counter()
    sem_scores_by_pos: dict[int, tuple[float, float]] = {}
    if pool_meta:
        sem_in = [
            {
                "title": candidates[rm["index"]]["title"],
                "snippet": candidates[rm["index"]]["snippet"],
                "score": rm["score"],
            }
            for rm in pool_meta
        ]
        sem_out = _scoutcore.semantic_hash_rerank(rank_query, sem_in, 0.22)
        for row in sem_out:
            sem_scores_by_pos[int(row["index"])] = (float(row["semantic_sim"]), float(row["blended_score"]))
    c_sem_ms = round((time.perf_counter() - c_sem_t0) * 1000, 3)

    # Native C99 64-bit SimHash near-duplicate story clustering (collapses syndicated news/wire copies)
    c_simhash_t0 = time.perf_counter()
    cluster_input = [
        {
            "title": candidates[rm["index"]]["title"],
            "snippet": candidates[rm["index"]]["snippet"],
            "domain": candidates[rm["index"]]["domain"],
        }
        for rm in pool_meta
    ]
    simhash_res = _scoutcore.cluster_near_duplicates(cluster_input, 10, 0.48) if cluster_input else {
        "canonical_indices": [],
        "clusters": {},
        "simhashes": [],
        "duplicates_collapsed": 0,
    }
    c_simhash_ms = round((time.perf_counter() - c_simhash_t0) * 1000, 3)
    canon_positions = simhash_res.get("canonical_indices") or list(range(len(pool_meta)))
    clusters_map = simhash_res.get("clusters") or {}
    duplicates_collapsed = int(simhash_res.get("duplicates_collapsed") or 0)

    top_results = []
    take_n = (max_results + 20) if resolved_topic == "social" else max_results
    for pos in canon_positions[:take_n]:
        rm = pool_meta[pos]
        cand = dict(candidates[rm["index"]])
        cand.pop("rrf_score", None)
        cand.pop("content", None)
        if not cand.get("image_url"):
            cand.pop("image_url", None)
        # Tavily SDK compatibility: every result exposes 'content' (snippet by default)
        cand["content"] = cand.get("snippet") or cand.get("title") or ""
        cand["raw_content"] = None
        sem_sim, sem_blended = sem_scores_by_pos.get(pos, (0.0, rm["score"]))
        cand["score"] = round(sem_blended, 3) if sem_sim > 0.0 else rm["score"]
        cand["signals"] = {
            "bm25": rm["bm25"],
            "phrase": rm["phrase"],
            "fuzzy": rm.get("fuzzy", 0.0),
            "phonetic": rm.get("phonetic", 0.0),
            "cross_lingual": rm.get("cross_lingual", 0.0),
            "semantic": round(sem_sim, 3),
            "coverage": rm["coverage"],
        }
        # Attach cross-domain near-duplicate wire/syndication coverage ("Also covered by...")
        dup_entries = clusters_map.get(pos) or []
        also_covered = []
        seen_cov_doms = {cand["domain"]}
        for de in dup_entries:
            if de.get("same_domain"):
                continue
            d_pos = int(de["index"])
            if 0 <= d_pos < len(pool_meta):
                d_cand = candidates[pool_meta[d_pos]["index"]]
                ddom = d_cand.get("domain") or ""
                if ddom and ddom not in seen_cov_doms:
                    seen_cov_doms.add(ddom)
                    also_covered.append({
                        "title": d_cand.get("title") or ddom,
                        "url": d_cand.get("url") or "",
                        "domain": ddom,
                        "published_date": d_cand.get("published_date"),
                        "sim_hamming": int(de.get("hamming", 0)),
                        "similarity": float(de.get("similarity", 0.0)),
                    })
        if also_covered:
            cand["also_covered_by"] = also_covered[:5]
        nav_delta = get_domain_authority(cand["domain"])
        if nav_delta != 0.0:
            cand["navboost"] = nav_delta
        top_results.append(cand)

    # Re-sort top_results gently by blended semantic+lexical score while preserving strong #1 authority
    if len(top_results) > 1 and not required_filetype:
        top_results.sort(key=lambda r: r["score"], reverse=True)

    # When Social (TT/IG) topic is active, float TikTok & Instagram posts + accounts above generic web/YouTube
    # and auto-enrich the top 5 with live public metrics, verified badges, captions, profile posts, and embeds!
    if resolved_topic == "social" and top_results:
        q_low = raw_input_query.lower()
        wants_tt = bool(re.search(r"\b(?:tiktok|fyp)\b", q_low))
        wants_ig = bool(re.search(r"\b(?:instagram|reels?|ig|selebgram)\b", q_low))
        tt_hits = _blend_social_posts_and_accounts(
            [r for r in top_results if "tiktok.com" in (r.get("domain") or "")],
            "tiktok",
        )
        ig_hits = _blend_social_posts_and_accounts(
            [r for r in top_results if "instagram.com" in (r.get("domain") or "")],
            "instagram",
        )
        other_hits = [r for r in top_results if r not in tt_hits and r not in ig_hits]
        if wants_tt and not wants_ig:
            ordered = tt_hits + ig_hits + other_hits
        elif wants_ig and not wants_tt:
            ordered = ig_hits + tt_hits + other_hits
        else:
            interleaved = []
            for idx_s in range(max(len(tt_hits), len(ig_hits))):
                if idx_s < len(tt_hits):
                    interleaved.append(tt_hits[idx_s])
                if idx_s < len(ig_hits):
                    interleaved.append(ig_hits[idx_s])
            ordered = interleaved + other_hits
        top_results = ordered[:max_results]

        social_idxs = [
            idx_r for idx_r, r in enumerate(top_results)
            if "tiktok.com" in (r.get("domain") or "") or "instagram.com" in (r.get("domain") or "")
        ][:5]
        if social_idxs:
            try:
                from .social import extract_social_url
                enriched_social = await asyncio.gather(
                    *(
                        extract_social_url(
                            top_results[idx_r]["url"],
                            max_chars=2500,
                            timeout_s=4.2,
                            fallback_title=top_results[idx_r].get("title") or "",
                            fallback_snippet=top_results[idx_r].get("snippet") or "",
                        )
                        for idx_r in social_idxs
                    ),
                    return_exceptions=True,
                )
                for idx_r, ext_s in zip(social_idxs, enriched_social):
                    if isinstance(ext_s, dict) and ext_s.get("ok"):
                        r_item = top_results[idx_r]
                        sd_s = ext_s.get("social_data")
                        if isinstance(sd_s, dict):
                            if not sd_s.get("thumbnail_url") and r_item.get("image_url"):
                                sd_s["thumbnail_url"] = r_item["image_url"]
                            if not sd_s.get("duration_s") and r_item.get("duration_s"):
                                sd_s["duration_s"] = r_item["duration_s"]
                        r_item["social_data"] = sd_s
                        r_item["rich_snippet"] = ext_s.get("rich_snippet")
                        if ext_s.get("og_image") and not r_item.get("image_url"):
                            r_item["image_url"] = ext_s["og_image"]
                        if ext_s.get("excerpt") and len(ext_s["excerpt"]) > len(r_item.get("snippet") or ""):
                            r_item["snippet"] = ext_s["excerpt"]
                            r_item["content"] = ext_s["excerpt"]
                        if ext_s.get("title") and len(r_item.get("title") or "") < 12:
                            r_item["title"] = ext_s["title"]
                # Demote deleted/suspended accounts (e.g. TikTok status 10221) below active social profiles & videos
                active_res = [r for r in top_results if not (r.get("social_data") or {}).get("account_unavailable")]
                unavail_res = [r for r in top_results if (r.get("social_data") or {}).get("account_unavailable")]
                if unavail_res:
                    top_results = active_res + unavail_res
            except Exception:
                pass
    else:
        top_results = top_results[:max_results]

    # If parallel knowledge panel lookup missed, check if an exact Wikipedia page is in top results
    if include_knowledge and not knowledge_panel and not (instant_card and instant_card.get("type") in ("calculator", "unit_converter", "weather", "dictionary", "translate")):
        if any("wikipedia.org/wiki/" in (r.get("url") or "") for r in top_results[:6]):
            try:
                knowledge_panel = await fetch_knowledge_panel(
                    query, lang_hint=lang_code, ranked_results=top_results
                )
            except Exception:
                pass

    # Full-page extraction + C sliding-window passage reranking when requested (deep / advanced / rerank_passages)
    passage_reranked = False
    c_passage_ms = 0.0
    if (include_content or rerank_passages) and top_results:
        default_limit = 4 if rerank_passages else 3
        enrich_n = min(int(params.get("content_limit") or default_limit), len(top_results), 5)
        ext_timeout = 5.5 if scrape_mode == "camoufox" else 3.5
        used_spec_urls: set[str] = set()
        ext_coros = []
        for r in top_results[:enrich_n]:
            u = normalize_url(r["url"])
            if u in speculative_tasks:
                used_spec_urls.add(u)
                ext_coros.append(speculative_tasks[u])
            else:
                ext_coros.append(
                    extract_single_url(
                        r["url"],
                        max_chars=9000,
                        timeout_s=ext_timeout,
                        use_cache=use_cache,
                        mode=scrape_mode,
                    )
                )
        for u, t in speculative_tasks.items():
            if u not in used_spec_urls and not t.done():
                t.cancel()
        raw_extracted = await asyncio.gather(*ext_coros, return_exceptions=True)
        extracted = [e if isinstance(e, dict) else {"ok": False} for e in raw_extracted]
    else:
        for t in speculative_tasks.values():
            if not t.done():
                t.cancel()
        extracted = []
    if (include_content or rerank_passages) and top_results and extracted:
        extracted_texts = []
        for i, ext in enumerate(extracted):
            if ext.get("ok") and ext.get("markdown"):
                if include_content:
                    top_results[i]["raw_content"] = ext["markdown"]
                    top_results[i]["content"] = ext["markdown"]
                elif include_raw_content:
                    top_results[i]["raw_content"] = ext["markdown"]
                if ext.get("og_image") and not top_results[i].get("image_url"):
                    top_results[i]["image_url"] = ext["og_image"]
                if ext.get("rich_snippet") and not top_results[i].get("rich_snippet"):
                    top_results[i]["rich_snippet"] = ext["rich_snippet"]
                if ext.get("document_type") == "pdf":
                    top_results[i]["document_type"] = "pdf"
                    top_results[i]["page_count"] = ext.get("page_count")
                top_results[i]["word_count"] = ext["word_count"]
                top_results[i]["extract_ms"] = ext["latency_ms"]
                top_results[i]["render_engine"] = ext.get("render_engine", "fast-http-c")
                extracted_texts.append(ext.get("text") or ext.get("markdown") or "")
            else:
                extracted_texts.append("")

        if rerank_passages and any(extracted_texts):
            p_t0 = time.perf_counter()
            passage_hits = _scoutcore.rerank_passages(rank_query, extracted_texts, 360)
            c_passage_ms = round((time.perf_counter() - p_t0) * 1000, 3)
            updated_any = False
            for i, ph in enumerate(passage_hits):
                p_score = float(ph.get("passage_score") or 0.0)
                best_p = (ph.get("best_passage") or "").strip()
                if p_score > 0.0 and best_p:
                    updated_any = True
                    top_results[i]["best_passage"] = best_p
                    top_results[i]["passage_score"] = p_score
                    top_results[i]["passages_scanned"] = int(ph.get("passages_scanned") or 0)
                    top_results[i]["signals"]["passage"] = p_score
                    if p_score >= 0.35 and len(best_p) >= 60:
                        top_results[i]["snippet"] = best_p
                        if not include_content:
                            top_results[i]["content"] = best_p
                    blended = round(min(0.995, max(0.15, top_results[i]["score"] * 0.58 + p_score * 0.42)), 3)
                    top_results[i]["score"] = blended
            if updated_any:
                passage_reranked = True
                top_head = sorted(top_results[:enrich_n], key=lambda item: item["score"], reverse=True)
                top_results = top_head + top_results[enrich_n:]

    # Build deduplicated, strictly on-topic image gallery (up to 12 for Images tab) + Schema.org rich snippets:
    # 1) Grounded thumbnails from top ranked results (YouTube IDs, engine image_url, fast <head> og:image + JSON-LD)
    # 2) Wikipedia Knowledge Panel image
    # 3) Relevance-verified external images (Wikimedia Commons / verified Bing)
    images_out: list[dict] = []
    if include_images:
        seen_keys: set[str] = set()

        def _add_img(img_url: str, thumb_url: str, desc: str, source: str, page_url: str = "") -> None:
            if len(images_out) >= 12:
                return
            if not _is_valid_image_url(img_url):
                return
            dk = _canonical_image_dedup_key(img_url)
            if dk in seen_keys:
                return
            seen_keys.add(dk)
            images_out.append({
                "url": img_url,
                "thumbnail": thumb_url if _is_valid_image_url(thumb_url) else img_url,
                "description": (desc or query)[:140],
                "source": source or "result",
                "page_url": page_url or "",
            })

        # 1a. Direct thumbnails already on top ranked results (YouTube & engine thumbnails: 0 ms)
        for r in top_results:
            u = r.get("image_url") or _extract_youtube_thumb(r.get("url") or "")
            if u:
                _add_img(u, u, r.get("title") or query, r.get("domain") or "result", r.get("url") or "")

        # 1b. Fast parallel <head>-only og:image + Schema.org rich_snippet fetch from top 5 ranked pages
        if top_results:
            og_imgs = await _fetch_head_og_images(top_results, limit=5, timeout_s=0.95)
            for oi in og_imgs:
                _add_img(oi["url"], oi["thumbnail"], oi["description"], oi["source"])

        # 2. Wikipedia Knowledge Panel image (already verified against query)
        if knowledge_panel and knowledge_panel.get("image"):
            _add_img(
                knowledge_panel["image"],
                knowledge_panel["image"],
                knowledge_panel.get("title") or query,
                knowledge_panel.get("source") or "wikipedia",
                knowledge_panel.get("source_url") or "",
            )

        # 3. Relevance-verified Wikimedia Commons / Bing images (decoy/Oreo/iPhone already rejected!)
        for img in fetched_images or []:
            _add_img(
                img.get("url") or "",
                img.get("thumbnail") or img.get("url") or "",
                img.get("description") or query,
                img.get("source") or "image_search",
            )
        images_out = images_out[:12]

    # Build dedicated Videos vertical tab list (YouTube, Vimeo, Dailymotion with embed URLs)
    videos_out = _extract_videos_from_pool(top_results, [candidates[rm["index"]] for rm in pool_meta[:24]], limit=12)

    answer = None
    if include_answer and top_results:
        passages = [
            (r.get("best_passage") or r.get("raw_content") or r.get("snippet") or r.get("title") or "")[:2400]
            for r in top_results[:6]
        ]
        raw_ans = _scoutcore.extractive_answer(rank_query, passages, 3)
        answer = raw_ans if raw_ans else None

    suggested_followups = _build_suggested_followups(query, top_results, lang_code=lang_code, instant_card=instant_card)

    unique_domains = len({r["domain"] for r in top_results})
    elapsed_s = time.perf_counter() - t0

    payload = {
        "query": raw_input_query,
        "resolved_query": contextual_query if contextual_query != raw_input_query else None,
        "followup_context": followup_context,
        "parsed_operators": ops if ops["has_operators"] else None,
        "operators_filtered": operators_filtered,
        "did_you_mean": did_you_mean,
        "topic": resolved_topic,
        "time_range": time_range,
        "country": resolved_country,
        "search_depth": search_depth,
        "detected_language": lang_info,
        "expanded_query": expanded_q,
        "passage_reranked": passage_reranked,
        "c_passage_ms": c_passage_ms,
        "scrape_mode": scrape_mode,
        "engine_runtime": "cpython-c-abi3",
        "c_rank_ms": c_rank_ms,
        "c_sem_ms": c_sem_ms,
        "c_simhash_ms": c_simhash_ms,
        "duplicates_collapsed": duplicates_collapsed,
        "candidates_merged": len(candidates),
        "instant_card": instant_card,
        "knowledge_panel": knowledge_panel,
        "answer": answer,
        "suggested_followups": suggested_followups,
        "images": images_out,
        "videos": videos_out,
        "results": top_results,
        "result_count": len(top_results),
        "unique_domains": unique_domains,
        "engines": [
            {
                "engine": e["engine"],
                "ok": e["ok"],
                "count": e["count"],
                "latency_ms": e["latency_ms"],
                "error": e["error"],
            }
            for e in engine_responses
        ],
        "cache_hit": False,
        "cache_tier": None,
        "response_time_ms": round(elapsed_s * 1000),
        "response_time": round(elapsed_s, 3),
    }

    # Only cache genuinely relevant high-confidence results (never cache spam/degraded runs)
    has_quality_hits = bool(
        top_results
        and (
            top_results[0].get("signals", {}).get("coverage", 0) > 0
            or top_results[0].get("signals", {}).get("fuzzy", 0) >= 0.45
            or top_results[0].get("signals", {}).get("phonetic", 0) >= 0.55
            or top_results[0].get("signals", {}).get("cross_lingual", 0) >= 0.50
        )
        and top_results[0].get("score", 0) >= 0.45
    )
    if resolved_topic == "social":
        has_quality_hits = has_quality_hits and any(
            ("tiktok.com" in (r.get("domain") or "") or "instagram.com" in (r.get("domain") or ""))
            for r in top_results[:4]
        )
    if use_cache and has_quality_hits:
        await set_cached("search", cache_payload, payload, ttl_ms=15 * 60 * 1000)
    return payload


async def run_find_similar(params: dict) -> dict:
    t0 = time.perf_counter()
    url = str(params.get("url") or "").strip()
    if not url:
        raise ValueError("Source URL is required")

    max_results = max(1, min(int(params.get("max_results") or 8), 15))
    exclude_same = params.get("exclude_source_domain", True) is not False
    include_content = bool(params.get("include_content", False))

    source = await extract_single_url(url, max_chars=8000, timeout_s=6.0)
    if not source.get("ok"):
        raise ValueError(f"Could not inspect source URL: {source.get('error')}")

    keywords = _scoutcore.extract_keywords(source.get("title", ""), source.get("text", ""), 8)
    derived_query = " ".join(keywords[:6]) or source.get("title", "")
    source_domain = extract_domain(source.get("final_url") or url)
    norm_source = normalize_url(source.get("final_url") or url)

    search_res = await run_web_search(
        {
            "query": derived_query,
            "max_results": max_results + 4,
            "topic": "auto",
            "include_content": include_content,
            "include_answer": False,
            "exclude_domains": [source_domain] if (exclude_same and source_domain) else [],
        }
    )

    src_tokens = set(_scoutcore.tokenize(f"{source.get('title', '')} {' '.join(keywords)}"))
    similar = []
    for r in search_res["results"]:
        if normalize_url(r["url"]) == norm_source:
            continue
        cand_tokens = set(_scoutcore.tokenize(f"{r['title']} {r.get('snippet', '')}"))
        overlap = len(src_tokens & cand_tokens)
        cos = overlap / ((len(src_tokens) * max(len(cand_tokens), 1)) ** 0.5) if src_tokens else 0.0
        sim = round(min(0.99, max(0.12, r["score"] * 0.55 + cos * 0.65)), 3)
        similar.append({**r, "similarity_score": sim})

    similar.sort(key=lambda x: x["similarity_score"], reverse=True)
    similar = similar[:max_results]

    return {
        "source": {
            "url": source["final_url"],
            "title": source["title"],
            "domain": source_domain,
            "excerpt": source["excerpt"],
            "keywords": keywords,
        },
        "derived_query": derived_query,
        "results": similar,
        "result_count": len(similar),
        "response_time_ms": round((time.perf_counter() - t0) * 1000),
    }
