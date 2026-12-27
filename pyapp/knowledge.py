"""Google-Style Knowledge Panel & Live Instant Cards (v5.0).

Runs concurrently alongside ScoutSearch web search with tight timeouts (<= 1.8s)
so live cards NEVER slow down search latency:
1. Instant Calculator & Unit Converter (safe AST evaluator, 0 ms local)
2. Real-Time Currency Converter (open.er-api.com / Frankfurter FX, cached 15 min)
3. Live Finance / Stock / IDX / Crypto Quote Card (Yahoo Finance v8 chart, cached 2 min)
4. Google-Style Wikipedia Knowledge Panel (EN + ID Wikipedia REST summary + thumbnail)
"""
import ast
import asyncio
import math
import operator
import re
import time
from urllib.parse import quote, urlparse

import _scoutcore
from .security import get_http_client, BROWSER_UA, BOT_UA
from .cache import get_cached, set_cached

# ---------- 1. Safe AST Calculator & Unit Converter ----------
_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log10,
    "ln": math.log,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}

_PCT_OF_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*%\s+(?:of|dari)\s+([0-9][0-9,\.]*)\s*$",
    re.IGNORECASE,
)
_CALC_CAND_RE = re.compile(r"^[0-9\s\+\-\*/\(\)\.\^%,a-zA-Z]+$")

_UNIT_RE = re.compile(
    r"^\s*([0-9]+(?:[,\.][0-9]+)?)\s*([a-zA-Z°]+)\s+(?:to|in|ke)\s+([a-zA-Z°]+)\s*$",
    re.IGNORECASE,
)

# Linear unit families -> factor to base unit
_UNIT_FAMILIES: dict[str, tuple[str, float, str]] = {
    # Length (base: meters)
    "m": ("length", 1.0, "m"), "meter": ("length", 1.0, "m"), "meters": ("length", 1.0, "m"),
    "km": ("length", 1000.0, "km"), "kilometer": ("length", 1000.0, "km"), "kilometers": ("length", 1000.0, "km"),
    "cm": ("length", 0.01, "cm"), "mm": ("length", 0.001, "mm"),
    "mi": ("length", 1609.344, "mi"), "mile": ("length", 1609.344, "mi"), "miles": ("length", 1609.344, "mi"),
    "ft": ("length", 0.3048, "ft"), "foot": ("length", 0.3048, "ft"), "feet": ("length", 0.3048, "ft"),
    "in": ("length", 0.0254, "in"), "inch": ("length", 0.0254, "in"), "inches": ("length", 0.0254, "in"),
    "yd": ("length", 0.9144, "yd"), "yard": ("length", 0.9144, "yd"),
    # Mass (base: grams)
    "g": ("mass", 1.0, "g"), "gram": ("mass", 1.0, "g"), "grams": ("mass", 1.0, "g"),
    "kg": ("mass", 1000.0, "kg"), "kilogram": ("mass", 1000.0, "kg"), "kilograms": ("mass", 1000.0, "kg"),
    "mg": ("mass", 0.001, "mg"),
    "lb": ("mass", 453.59237, "lbs"), "lbs": ("mass", 453.59237, "lbs"), "pound": ("mass", 453.59237, "lbs"), "pounds": ("mass", 453.59237, "lbs"),
    "oz": ("mass", 28.349523, "oz"), "ounce": ("mass", 28.349523, "oz"),
    # Data (base: bytes)
    "kb": ("data", 1024.0, "KB"), "mb": ("data", 1024.0**2, "MB"),
    "gb": ("data", 1024.0**3, "GB"), "tb": ("data", 1024.0**4, "TB"),
    # Volume (base: liters)
    "l": ("volume", 1.0, "L"), "liter": ("volume", 1.0, "L"), "liters": ("volume", 1.0, "L"),
    "ml": ("volume", 0.001, "mL"),
    "gal": ("volume", 3.785411784, "gal"), "gallon": ("volume", 3.785411784, "gal"), "gallons": ("volume", 3.785411784, "gal"),
}
_TEMP_MAP = {
    "c": "°C", "°c": "°C", "celsius": "°C", "celcius": "°C",
    "f": "°F", "°f": "°F", "fahrenheit": "°F",
    "k": "K", "kelvin": "K",
}


def _eval_ast_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id.lower() in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id.lower()]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
        return _SAFE_UNARY[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _SAFE_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id.lower())
        if fn and len(node.args) == 1 and not node.keywords:
            return float(fn(_eval_ast_node(node.args[0])))
    raise ValueError("Unsupported expression")


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9 and abs(val) < 1e15:
        return f"{int(round(val)):,}"
    if abs(val) >= 100:
        return f"{val:,.2f}"
    return f"{val:,.4f}".rstrip("0").rstrip(".")


def try_local_instant_card(query: str) -> dict | None:
    q = (query or "").strip()
    if not q or len(q) > 80:
        return None

    # 1. Percentage expression: "15% of 2500000" / "20% dari 500000"
    m_pct = _PCT_OF_RE.match(q)
    if m_pct:
        try:
            pct = float(m_pct.group(1))
            base = float(m_pct.group(2).replace(",", ""))
            res = (pct / 100.0) * base
            return {
                "type": "calculator",
                "title": "Calculator",
                "expression": f"{pct:g}% of {_fmt_num(base)}",
                "result": _fmt_num(res),
                "raw_value": round(res, 6),
            }
        except Exception:
            pass

    # 2. Unit conversion: "100 km to miles", "37 c to f"
    m_u = _UNIT_RE.match(q)
    if m_u:
        try:
            val = float(m_u.group(1).replace(",", ""))
            u1 = m_u.group(2).lower()
            u2 = m_u.group(3).lower()
            if u1 in _TEMP_MAP and u2 in _TEMP_MAP and _TEMP_MAP[u1] != _TEMP_MAP[u2]:
                t1, t2 = _TEMP_MAP[u1], _TEMP_MAP[u2]
                c_val = val if t1 == "°C" else ((val - 32.0) * 5.0 / 9.0 if t1 == "°F" else val - 273.15)
                out = c_val if t2 == "°C" else (c_val * 9.0 / 5.0 + 32.0 if t2 == "°F" else c_val + 273.15)
                return {
                    "type": "unit_converter",
                    "title": "Unit Converter",
                    "from_text": f"{_fmt_num(val)} {t1}",
                    "to_text": f"{_fmt_num(out)} {t2}",
                    "formula": f"{t1} → {t2}",
                }
            if u1 in _UNIT_FAMILIES and u2 in _UNIT_FAMILIES:
                f1, k1, lbl1 = _UNIT_FAMILIES[u1]
                f2, k2, lbl2 = _UNIT_FAMILIES[u2]
                if f1 == f2 and lbl1 != lbl2:
                    out = val * (k1 / k2)
                    return {
                        "type": "unit_converter",
                        "title": "Unit Converter",
                        "from_text": f"{_fmt_num(val)} {lbl1}",
                        "to_text": f"{_fmt_num(out)} {lbl2}",
                        "formula": f"1 {lbl1} = {_fmt_num(k1 / k2)} {lbl2}",
                    }
        except Exception:
            pass

    # 3. Direct arithmetic expression: "(1200 + 350) * 4", "sqrt(144) + 8"
    if _CALC_CAND_RE.match(q) and any(ch in q for ch in "+-*/^(") and any(ch.isdigit() for ch in q):
        expr = q.replace("^", "**").replace(",", "")
        # Avoid interpreting dates like "2026-12-26" or hyphenated names as math
        if re.match(r"^\d{4}-\d{1,2}-\d{1,2}$", q):
            return None
        if re.search(r"[a-zA-Z]{2,}", expr):
            words = [w.lower() for w in re.findall(r"[a-zA-Z]+", expr)]
            if not all(w in _SAFE_FUNCS or w in _SAFE_CONSTS for w in words):
                return None
        try:
            tree = ast.parse(expr, mode="eval")
            val = _eval_ast_node(tree.body)
            if math.isfinite(val):
                return {
                    "type": "calculator",
                    "title": "Calculator",
                    "expression": q,
                    "result": _fmt_num(val),
                    "raw_value": round(val, 6),
                }
        except Exception:
            pass

    return None


# ---------- 2. Real-Time Currency Converter Card ----------
_CURRENCIES = {
    "USD", "IDR", "EUR", "GBP", "JPY", "SGD", "MYR", "AUD", "CAD", "CHF",
    "CNY", "HKD", "KRW", "INR", "THB", "PHP", "VND", "TWD", "NZD", "AED",
    "SAR", "BRL", "MXN", "TRY", "RUB", "SEK", "NOK", "DKK", "PLN", "ZAR",
}
_CURRENCY_ALIASES = {
    "dollar": "USD", "dollars": "USD", "dolar": "USD", "usd": "USD",
    "rupiah": "IDR", "rp": "IDR", "idr": "IDR",
    "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "pound": "GBP", "pounds": "GBP", "gbp": "GBP",
    "yen": "JPY", "jpy": "JPY",
    "ringgit": "MYR", "myr": "MYR",
    "sgd": "SGD", "aud": "AUD", "cad": "CAD", "chf": "CHF",
    "yuan": "CNY", "rmb": "CNY", "cny": "CNY", "won": "KRW", "krw": "KRW",
    "baht": "THB", "thb": "THB", "rupee": "INR", "inr": "INR",
    "peso": "PHP", "php": "PHP", "hkd": "HKD", "twd": "TWD", "sar": "SAR", "aed": "AED",
}
_FX_RE = re.compile(
    r"^\s*(?:kurs\s+)?([0-9][0-9,\.]*)?\s*([a-zA-Z]{2,8})\s+(?:to|in|ke|->|=)\s+([a-zA-Z]{2,8})(?:\s+hari\s+ini|\s+today|\s+rate)?\s*$",
    re.IGNORECASE,
)
_FX_KURS_RE = re.compile(
    r"\bkurs\s+(dolar|dollar|usd|euro|eur|yen|jpy|sgd|ringgit|myr|aud|gbp|yuan|cny|sar)\b",
    re.IGNORECASE,
)


def _parse_currency_intent(query: str) -> tuple[float, str, str] | None:
    q = (query or "").strip()
    m = _FX_RE.match(q)
    if m:
        amt_s, c1_raw, c2_raw = m.group(1), m.group(2).lower(), m.group(3).lower()
        c1 = _CURRENCY_ALIASES.get(c1_raw, c1_raw.upper())
        c2 = _CURRENCY_ALIASES.get(c2_raw, c2_raw.upper())
        if c1 in _CURRENCIES and c2 in _CURRENCIES and c1 != c2:
            amt = float(amt_s.replace(",", "")) if amt_s else 1.0
            return (amt, c1, c2)
    m2 = _FX_KURS_RE.search(q)
    if m2:
        c1 = _CURRENCY_ALIASES.get(m2.group(1).lower(), "USD")
        if c1 != "IDR":
            return (1.0, c1, "IDR")
    return None


async def fetch_currency_card(query: str) -> dict | None:
    parsed = _parse_currency_intent(query)
    if not parsed:
        return None
    amount, base, target = parsed
    cache_key = {"base": base}
    hit, _, rates_data = await get_cached("fx", cache_key, use_cache=True)
    if not hit or not rates_data:
        client = get_http_client()
        try:
            r = await client.get(
                f"https://open.er-api.com/v6/latest/{base}",
                headers={"User-Agent": BOT_UA},
                timeout=1.6,
            )
            if r.status_code == 200:
                payload = r.json()
                if payload.get("result") == "success" and isinstance(payload.get("rates"), dict):
                    rates_data = {
                        "rates": payload["rates"],
                        "updated": payload.get("time_last_update_utc", ""),
                        "source": "ExchangeRate-API (open.er-api.com)",
                    }
                    await set_cached("fx", cache_key, rates_data, ttl_ms=15 * 60 * 1000)
        except Exception:
            return None

    if not rates_data or target not in rates_data.get("rates", {}):
        return None
    rate = float(rates_data["rates"][target])
    converted = amount * rate
    return {
        "type": "currency",
        "title": f"Currency Converter ({base} → {target})",
        "amount": amount,
        "from_currency": base,
        "to_currency": target,
        "rate": round(rate, 6),
        "converted": round(converted, 4),
        "formatted_from": f"{_fmt_num(amount)} {base}",
        "formatted_to": f"{_fmt_num(converted)} {target}",
        "rate_summary": f"1 {base} = {_fmt_num(rate)} {target}",
        "updated_at": rates_data.get("updated", ""),
        "source": rates_data.get("source", "open.er-api.com"),
    }


# ---------- 3. Live Finance / Stock / IDX / Crypto Quote Card ----------
_FINANCE_ALIASES: dict[str, str] = {
    # US Big Tech & Markets
    "nvidia": "NVDA", "nvda": "NVDA",
    "apple": "AAPL", "aapl": "AAPL",
    "microsoft": "MSFT", "msft": "MSFT",
    "google": "GOOGL", "alphabet": "GOOGL", "googl": "GOOGL", "goog": "GOOG",
    "amazon": "AMZN", "amzn": "AMZN",
    "tesla": "TSLA", "tsla": "TSLA",
    "meta": "META", "netflix": "NFLX", "nflx": "NFLX",
    "amd": "AMD", "intel": "INTC", "intc": "INTC", "tsmc": "TSM", "tsm": "TSM",
    "openai": "MSFT", "palantir": "PLTR", "pltr": "PLTR", "arm": "ARM",
    "s&p 500": "^GSPC", "sp500": "^GSPC", "s&p500": "^GSPC", "nasdaq": "^IXIC", "dow jones": "^DJI",
    # Indonesian IDX Blue Chips & Index
    "ihsg": "^JKSE", "idx": "^JKSE", "jkse": "^JKSE",
    "bbca": "BBCA.JK", "bca": "BBCA.JK",
    "bbri": "BBRI.JK", "bri": "BBRI.JK",
    "bmri": "BMRI.JK", "mandiri": "BMRI.JK",
    "bbni": "BBNI.JK", "bni": "BBNI.JK",
    "tlkm": "TLKM.JK", "telkom": "TLKM.JK",
    "asii": "ASII.JK", "astra": "ASII.JK",
    "goto": "GOTO.JK", "unvr": "UNVR.JK", "icbp": "ICBP.JK", "indf": "INDF.JK",
    "antm": "ANTM.JK", "adro": "ADRO.JK", "bren": "BREN.JK", "amman": "AMMN.JK", "ammn": "AMMN.JK",
    # Crypto & Commodities
    "bitcoin": "BTC-USD", "btc": "BTC-USD",
    "ethereum": "ETH-USD", "eth": "ETH-USD",
    "solana": "SOL-USD", "sol": "SOL-USD",
    "bnb": "BNB-USD", "xrp": "XRP-USD", "dogecoin": "DOGE-USD", "doge": "DOGE-USD",
    "gold": "GC=F", "emas": "GC=F", "silver": "SI=F", "oil": "CL=F", "crude oil": "CL=F",
}

_FINANCE_TRIGGER_RE = re.compile(
    r"\b(stock|share|price|ticker|quote|market\s*cap|saham|harga\s+saham|harga\s+emas|harga\s+bitcoin|"
    r"harga\s+btc|harga\s+eth|chart|nasdaq|nyse|ihsg|idx|crypto|earnings|valuation|usd)\b",
    re.IGNORECASE,
)
_EXPLICIT_TICKER_RE = re.compile(r"^\$?([A-Z]{2,5}(?:\.[A-Z]{2})?|[A-Z]{2,5}-USD|\^[A-Z]{3,5})$")


def _detect_finance_symbol(query: str, topic: str = "general") -> str | None:
    q = (query or "").strip()
    if not q or len(q) > 70:
        return None
    # Explicit ticker like "NVDA", "$AAPL", "BBCA.JK", "BTC-USD"
    m_t = _EXPLICIT_TICKER_RE.match(q)
    if m_t:
        sym = m_t.group(1)
        if sym.lower() in _FINANCE_ALIASES:
            return _FINANCE_ALIASES[sym.lower()]
        if "." in sym or "-" in sym or sym.startswith("^") or topic == "finance" or q.startswith("$"):
            return sym

    low = q.lower()
    has_fin_cue = bool(_FINANCE_TRIGGER_RE.search(low)) or topic == "finance"
    if not has_fin_cue:
        return None

    # Sort aliases by length descending so multi-word aliases ("s&p 500", "crude oil") match first
    for alias in sorted(_FINANCE_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low):
            return _FINANCE_ALIASES[alias]

    # Fallback: uppercase ticker token inside finance query like "PLTR stock price"
    for tok in re.findall(r"\b[A-Z]{2,5}(?:\.[A-Z]{2})?\b", q):
        if tok not in ("USD", "IDR", "EUR", "GBP", "JPY", "THE", "FOR", "AND", "HOW", "WHY", "WHAT"):
            return tok
    return None


async def fetch_finance_card(query: str, *, topic: str = "general") -> dict | None:
    symbol = _detect_finance_symbol(query, topic=topic)
    if not symbol:
        return None

    cache_key = {"symbol": symbol}
    hit, _, cached = await get_cached("quote", cache_key, use_cache=True)
    if hit and cached:
        return cached

    client = get_http_client()
    try:
        r = await client.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}",
            params={"interval": "1d", "range": "5d"},
            headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
            timeout=1.6,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        res_list = ((data.get("chart") or {}).get("result")) or []
        if not res_list:
            return None
        item = res_list[0]
        meta = item.get("meta") or {}
        price = meta.get("regularMarketPrice")
        if price is None:
            return None
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose") or price
        change = float(price) - float(prev_close)
        change_pct = (change / float(prev_close) * 100.0) if prev_close else 0.0

        closes_raw = ((((item.get("indicators") or {}).get("quote") or [{}])[0]).get("close")) or []
        sparkline = [round(float(v), 4) for v in closes_raw if v is not None][-10:]

        card = {
            "type": "finance",
            "symbol": meta.get("symbol") or symbol,
            "name": meta.get("longName") or meta.get("shortName") or symbol,
            "exchange": meta.get("fullExchangeName") or meta.get("exchangeName") or "",
            "currency": meta.get("currency") or "USD",
            "price": round(float(price), 4),
            "formatted_price": _fmt_num(float(price)),
            "previous_close": round(float(prev_close), 4),
            "change": round(change, 4),
            "change_percent": round(change_pct, 2),
            "day_high": round(float(meta["regularMarketDayHigh"]), 4) if meta.get("regularMarketDayHigh") is not None else None,
            "day_low": round(float(meta["regularMarketDayLow"]), 4) if meta.get("regularMarketDayLow") is not None else None,
            "fifty_two_week_high": round(float(meta["fiftyTwoWeekHigh"]), 4) if meta.get("fiftyTwoWeekHigh") is not None else None,
            "fifty_two_week_low": round(float(meta["fiftyTwoWeekLow"]), 4) if meta.get("fiftyTwoWeekLow") is not None else None,
            "market_state": meta.get("marketState") or "",
            "sparkline": sparkline,
            "source_url": f"https://finance.yahoo.com/quote/{quote(symbol, safe='')}",
        }
        await set_cached("quote", cache_key, card, ttl_ms=2 * 60 * 1000)
        return card
    except Exception:
        return None


# ---------- 4. Google-Style Wikipedia Knowledge Panel ----------
_WIKI_URL_RE = re.compile(r"^https?://([a-z]{2,3})\.wikipedia\.org/wiki/([^#?]+)", re.IGNORECASE)
_QUESTION_PREFIX_RE = re.compile(
    r"^(?:who\s+is|what\s+is|what\s+are|where\s+is|tell\s+me\s+about|define|siapa\s+itu|siapa|apa\s+itu|apa|profil|sejarah)\s+",
    re.IGNORECASE,
)


def _extract_wiki_from_results(results: list[dict] | None) -> tuple[str, str] | None:
    if not results:
        return None
    for item in results[:8]:
        url = str(item.get("url") or "")
        m = _WIKI_URL_RE.match(url)
        if m:
            lang = m.group(1).lower()
            slug = m.group(2)
            if ":" not in slug:  # skip Category:, Special:, File:
                return (lang, slug)
    return None


async def fetch_knowledge_panel(
    query: str,
    *,
    lang_hint: str = "en",
    ranked_results: list[dict] | None = None,
) -> dict | None:
    q = (query or "").strip()
    if not q or len(q) > 100 or len(q.split()) > 10:
        return None

    # Prefer exact Wikipedia page already discovered in ranked search results!
    wiki_match = _extract_wiki_from_results(ranked_results)
    wiki_lang = "id" if lang_hint == "id" else "en"
    page_slug = None

    if wiki_match:
        wiki_lang, page_slug = wiki_match
    else:
        clean_entity = _QUESTION_PREFIX_RE.sub("", q).strip(" ?!.,\"'")
        if not clean_entity or len(clean_entity) < 2:
            return None

        cache_key = {"lang": wiki_lang, "q": clean_entity.lower()}
        hit, _, cached_kp = await get_cached("kp", cache_key, use_cache=True)
        if hit and cached_kp:
            return cached_kp if cached_kp.get("found") else None

        client = get_http_client()
        try:
            sr = await client.get(
                f"https://{wiki_lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": clean_entity,
                    "srlimit": 2,
                    "format": "json",
                },
                headers={"User-Agent": BOT_UA},
                timeout=1.4,
            )
            if sr.status_code == 200:
                hits = ((sr.json().get("query") or {}).get("search")) or []
                if hits:
                    top_title = hits[0].get("title") or ""
                    # Verify reasonable token overlap with clean_entity so we don't show unrelated panels
                    q_toks = set(_scoutcore.tokenize(clean_entity, 12))
                    t_toks = set(_scoutcore.tokenize(top_title, 12))
                    if q_toks and (q_toks & t_toks or clean_entity.lower() in top_title.lower() or top_title.lower() in clean_entity.lower()):
                        page_slug = quote(top_title.replace(" ", "_"), safe="")
        except Exception:
            return None

        if not page_slug:
            await set_cached("kp", cache_key, {"found": False}, ttl_ms=10 * 60 * 1000)
            return None

    # Fetch official Wikipedia REST summary (title, description, extract, thumbnail, url)
    sum_cache_key = {"lang": wiki_lang, "slug": page_slug}
    hit, _, cached_sum = await get_cached("kp_sum", sum_cache_key, use_cache=True)
    if hit and cached_sum:
        return cached_sum

    client = get_http_client()
    try:
        r = await client.get(
            f"https://{wiki_lang}.wikipedia.org/api/rest_v1/page/summary/{page_slug}",
            headers={"User-Agent": BOT_UA, "Accept": "application/json"},
            timeout=1.5,
        )
        if r.status_code != 200:
            return None
        d = r.json()
        if d.get("type") == "disambiguation":
            return None
        extract = (d.get("extract") or "").strip()
        if len(extract) < 40:
            return None
        thumb = ((d.get("thumbnail") or {}).get("source")) or ""
        page_url = (((d.get("content_urls") or {}).get("desktop") or {}).get("page")) or f"https://{wiki_lang}.wikipedia.org/wiki/{page_slug}"

        facts = []
        if d.get("description"):
            facts.append({"label": "Category", "value": d["description"]})
        coords = d.get("coordinates")
        if isinstance(coords, dict) and coords.get("lat") is not None and coords.get("lon") is not None:
            facts.append({"label": "Coordinates", "value": f"{coords['lat']:.4f}, {coords['lon']:.4f}"})
        if d.get("timestamp"):
            facts.append({"label": "Updated", "value": str(d["timestamp"])[:10]})

        panel = {
            "found": True,
            "type": "knowledge_panel",
            "title": d.get("title") or "",
            "subtitle": d.get("description") or "",
            "summary": extract[:620],
            "image": thumb or None,
            "facts": facts,
            "wiki_lang": wiki_lang,
            "source": f"Wikipedia ({wiki_lang.upper()})",
            "source_url": page_url,
        }
        await set_cached("kp_sum", sum_cache_key, panel, ttl_ms=60 * 60 * 1000)
        return panel
    except Exception:
        return None


# ---------- 5. Live Weather Card (Open-Meteo, $0 Free, No API Key) ----------
_WEATHER_PREFIX_RE = re.compile(
    r"^(?:(?:prakiraan|ramalan|info)\s+)?(?:cuaca|suhu|weather|forecast|temperature)\s+(?:di\s+|in\s+|for\s+|at\s+)?(.+)$",
    re.IGNORECASE,
)
_WEATHER_SUFFIX_RE = re.compile(
    r"^(.+?)\s+(?:weather|forecast|temperature|cuaca|suhu)(?:\s+(?:today|tomorrow|now|forecast|hari\s+ini|besok|sekarang))?$",
    re.IGNORECASE,
)
_WEATHER_TAIL_NOISE_RE = re.compile(
    r"\s+(?:hari\s+ini|besok|sekarang|saat\s+ini|minggu\s+ini|today|tomorrow|now|this\s+week|7\s+day|5\s+day|forecast)\b.*$",
    re.IGNORECASE,
)

_WMO_WEATHER = {
    0: ("Clear sky", "☀️"),
    1: ("Mainly clear", "🌤️"),
    2: ("Partly cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Foggy", "🌫️"),
    48: ("Rime fog", "🌫️"),
    51: ("Light drizzle", "🌦️"),
    53: ("Moderate drizzle", "🌦️"),
    55: ("Dense drizzle", "🌧️"),
    61: ("Slight rain", "🌧️"),
    63: ("Moderate rain", "🌧️"),
    65: ("Heavy rain", "🌧️"),
    71: ("Slight snow", "❄️"),
    73: ("Moderate snow", "❄️"),
    75: ("Heavy snow", "❄️"),
    80: ("Rain showers", "🌦️"),
    81: ("Moderate showers", "🌧️"),
    82: ("Heavy showers", "⛈️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm with hail", "⛈️"),
    99: ("Severe thunderstorm", "⛈️"),
}


def _parse_weather_city(query: str) -> str | None:
    q = (query or "").strip(" ?!.,")
    if not q or len(q) > 70 or len(q.split()) > 7:
        return None
    city = None
    m1 = _WEATHER_PREFIX_RE.match(q)
    if m1:
        city = m1.group(1)
    else:
        m2 = _WEATHER_SUFFIX_RE.match(q)
        if m2:
            city = m2.group(1)
    if not city:
        return None
    city = _WEATHER_TAIL_NOISE_RE.sub("", city).strip(" ?!.,-")
    if not city or len(city) < 2 or len(city) > 45:
        return None
    if city.lower() in ("what", "how", "is", "the", "my", "today", "tomorrow", "hari ini", "apa", "bagaimana"):
        return None
    return city


async def fetch_weather_card(query: str) -> dict | None:
    city = _parse_weather_city(query)
    if not city:
        return None
    cache_key = {"city": city.lower()}
    hit, _, cached = await get_cached("weather", cache_key, use_cache=True)
    if hit and cached:
        return cached

    client = get_http_client()
    try:
        geo = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            headers={"User-Agent": BOT_UA},
            timeout=1.35,
        )
        if geo.status_code != 200:
            return None
        locs = geo.json().get("results") or []
        if not locs:
            return None
        loc = locs[0]
        lat, lon = loc.get("latitude"), loc.get("longitude")
        if lat is None or lon is None:
            return None

        fc = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": 5,
                "timezone": "auto",
            },
            headers={"User-Agent": BOT_UA},
            timeout=1.45,
        )
        if fc.status_code != 200:
            return None
        fd = fc.json()
        cur = fd.get("current") or {}
        daily = fd.get("daily") or {}
        if cur.get("temperature_2m") is None:
            return None

        wcode = int(cur.get("weather_code") or 0)
        cond_label, cond_icon = _WMO_WEATHER.get(wcode, ("Clear / Variable", "🌤️"))

        days_out = []
        dates = daily.get("time") or []
        maxs = daily.get("temperature_2m_max") or []
        mins = daily.get("temperature_2m_min") or []
        codes = daily.get("weather_code") or []
        pops = daily.get("precipitation_probability_max") or []
        for idx in range(min(5, len(dates))):
            dc = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else 0
            dlbl, dico = _WMO_WEATHER.get(dc, ("Clear", "🌤️"))
            days_out.append({
                "date": dates[idx],
                "condition": dlbl,
                "icon": dico,
                "temp_max": round(float(maxs[idx]), 1) if idx < len(maxs) and maxs[idx] is not None else None,
                "temp_min": round(float(mins[idx]), 1) if idx < len(mins) and mins[idx] is not None else None,
                "rain_prob": int(pops[idx]) if idx < len(pops) and pops[idx] is not None else None,
            })

        place_parts = [loc.get("name"), loc.get("admin1"), loc.get("country")]
        location_label = ", ".join(p for p in place_parts if p and p != loc.get("name"))
        full_loc = f"{loc.get('name')}, {location_label}" if location_label else str(loc.get("name") or city)

        card = {
            "type": "weather",
            "title": f"Weather — {full_loc}",
            "location": full_loc,
            "timezone": fd.get("timezone") or "",
            "temperature_c": round(float(cur["temperature_2m"]), 1),
            "feels_like_c": round(float(cur.get("apparent_temperature") or cur["temperature_2m"]), 1),
            "humidity": int(cur.get("relative_humidity_2m") or 0),
            "wind_kmh": round(float(cur.get("wind_speed_10m") or 0.0), 1),
            "condition": cond_label,
            "icon": cond_icon,
            "forecast": days_out,
            "source": "Open-Meteo",
        }
        await set_cached("weather", cache_key, card, ttl_ms=15 * 60 * 1000)
        return card
    except Exception:
        return None


# ---------- 6. Live Dictionary & Translate Instant Cards ($0 Free, No API Key) ----------
_LANG_CODES = {
    "english": ("en", "English"), "inggris": ("en", "English"), "bahasa inggris": ("en", "English"), "en": ("en", "English"),
    "indonesian": ("id", "Indonesian"), "indonesia": ("id", "Indonesian"), "bahasa indonesia": ("id", "Indonesian"), "id": ("id", "Indonesian"),
    "japanese": ("ja", "Japanese"), "jepang": ("ja", "Japanese"), "bahasa jepang": ("ja", "Japanese"), "ja": ("ja", "Japanese"),
    "korean": ("ko", "Korean"), "korea": ("ko", "Korean"), "bahasa korea": ("ko", "Korean"), "ko": ("ko", "Korean"),
    "chinese": ("zh-CN", "Chinese"), "mandarin": ("zh-CN", "Chinese"), "zh": ("zh-CN", "Chinese"),
    "spanish": ("es", "Spanish"), "spanyol": ("es", "Spanish"), "es": ("es", "Spanish"),
    "french": ("fr", "French"), "prancis": ("fr", "French"), "fr": ("fr", "French"),
    "german": ("de", "German"), "jerman": ("de", "German"), "de": ("de", "German"),
    "arabic": ("ar", "Arabic"), "arab": ("ar", "Arabic"), "ar": ("ar", "Arabic"),
    "malay": ("ms", "Malay"), "melayu": ("ms", "Malay"), "ms": ("ms", "Malay"),
    "dutch": ("nl", "Dutch"), "belanda": ("nl", "Dutch"), "nl": ("nl", "Dutch"),
    "italian": ("it", "Italian"), "italia": ("it", "Italian"), "it": ("it", "Italian"),
    "portuguese": ("pt", "Portuguese"), "pt": ("pt", "Portuguese"),
    "russian": ("ru", "Russian"), "rusia": ("ru", "Russian"), "ru": ("ru", "Russian"),
    "thai": ("th", "Thai"), "vietnamese": ("vi", "Vietnamese"), "hindi": ("hi", "Hindi"),
}

_TRANS_RE_1 = re.compile(
    r"^(?:translate|terjemahkan|terjemahan)\s+[\"']?(.+?)[\"']?\s+(?:to|into|in|ke(?:\s+bahasa)?)\s+([a-zA-Z\s]{2,20})$",
    re.IGNORECASE,
)
_TRANS_RE_2 = re.compile(
    r"^bahasa\s+(inggris|indonesia|jepang|korea|arab|prancis|spanyol|jerman|belanda|mandarin)nya\s+[\"']?(.+?)[\"']?$",
    re.IGNORECASE,
)
_TRANS_RE_3 = re.compile(
    r"^[\"']?(.+?)[\"']?\s+(?:in|ke\s+bahasa)\s+(english|indonesian|japanese|korean|spanish|french|german|arabic|chinese|mandarin|malay|inggris|indonesia|jepang|korea)$",
    re.IGNORECASE,
)
_DICT_EN_RE = re.compile(
    r"^(?:define|definition\s+of|meaning\s+of|what\s+does)\s+[\"']?([a-zA-Z-]{2,32})[\"']?(?:\s+mean)?$",
    re.IGNORECASE,
)
_DICT_ID_RE = re.compile(
    r"^(?:apa\s+)?(?:arti\s+kata|arti|definisi|makna\s+kata|makna)\s+[\"']?([a-zA-Z-]{2,32})[\"']?$",
    re.IGNORECASE,
)


def _parse_translate_intent(query: str) -> tuple[str, str, str, str] | None:
    q = (query or "").strip(" ?")
    if not q or len(q) > 140:
        return None
    m1 = _TRANS_RE_1.match(q)
    if m1:
        text = m1.group(1).strip(" \"'")
        lang_raw = m1.group(2).strip().lower()
        if text and lang_raw in _LANG_CODES:
            dst_code, dst_name = _LANG_CODES[lang_raw]
            src_code = "id" if dst_code == "en" and _scoutcore.detect_language(text).get("is_regional_id") else ("en" if dst_code != "en" else "id")
            return (text, src_code, dst_code, dst_name)
    m2 = _TRANS_RE_2.match(q)
    if m2:
        lang_raw = m2.group(1).strip().lower()
        text = m2.group(2).strip(" \"'")
        if text and lang_raw in _LANG_CODES:
            dst_code, dst_name = _LANG_CODES[lang_raw]
            src_code = "en" if dst_code == "id" else "id"
            return (text, src_code, dst_code, dst_name)
    m3 = _TRANS_RE_3.match(q)
    if m3:
        text = m3.group(1).strip(" \"'")
        lang_raw = m3.group(2).strip().lower()
        # Avoid false positives like "weather in english" or "news in indonesia"
        if text and len(text.split()) <= 8 and lang_raw in _LANG_CODES and text.lower() not in ("weather", "news", "time", "cuaca", "berita"):
            dst_code, dst_name = _LANG_CODES[lang_raw]
            src_code = "id" if dst_code == "en" else "en"
            return (text, src_code, dst_code, dst_name)
    return None


async def fetch_dictionary_or_translate_card(query: str) -> dict | None:
    q = (query or "").strip(" ?")
    if not q or len(q) > 140:
        return None

    # 1. Translate intent (Primary: fast auto-detect translate.googleapis.com GTX; Fallback: MyMemory)
    tr = _parse_translate_intent(q)
    if tr:
        text, src_code, dst_code, dst_name = tr
        cache_key = {"t": text.lower(), "pair": f"auto|{dst_code}"}
        hit, _, cached = await get_cached("translate", cache_key, use_cache=True)
        if hit and cached:
            return cached
        client = get_http_client()
        translated = ""
        detected_src = src_code.upper()
        alts: list[str] = []
        source_label = "Google Translate"
        try:
            r = await client.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": "auto", "tl": dst_code, "dt": "t", "q": text},
                headers={"User-Agent": BROWSER_UA},
                timeout=1.4,
            )
            if r.status_code == 200:
                d = r.json()
                if isinstance(d, list) and d and isinstance(d[0], list):
                    translated = "".join(str(seg[0]) for seg in d[0] if isinstance(seg, list) and seg and seg[0]).strip()
                if isinstance(d, list) and len(d) > 2 and isinstance(d[2], str) and d[2]:
                    detected_src = d[2].upper()
        except Exception:
            pass

        if not translated:
            try:
                r2 = await client.get(
                    "https://api.mymemory.translated.net/get",
                    params={"q": text, "langpair": f"{src_code}|{dst_code}"},
                    headers={"User-Agent": BOT_UA},
                    timeout=1.4,
                )
                if r2.status_code == 200:
                    d2 = r2.json()
                    cand_t = ((d2.get("responseData") or {}).get("translatedText") or "").strip()
                    if cand_t and "MYMEMORY WARNING" not in cand_t.upper():
                        translated = cand_t
                        source_label = "MyMemory Translation"
                        for m in (d2.get("matches") or [])[:5]:
                            cand = (m.get("translation") or "").strip()
                            if cand and cand.lower() != translated.lower() and cand not in alts:
                                alts.append(cand)
            except Exception:
                pass

        if translated:
            card = {
                "type": "translate",
                "title": f"Translate ({detected_src} → {dst_name})",
                "source_text": text,
                "translated_text": translated,
                "source_lang": detected_src,
                "target_lang": dst_name,
                "alternatives": alts[:3],
                "source": source_label,
            }
            await set_cached("translate", cache_key, card, ttl_ms=60 * 60 * 1000)
            return card
        return None

    # 2. Dictionary intent (EN or ID)
    m_en = _DICT_EN_RE.match(q)
    m_id = _DICT_ID_RE.match(q)
    if not m_en and not m_id:
        return None

    word = (m_en.group(1) if m_en else m_id.group(1)).strip().lower()
    lang_mode = "id" if m_id else "en"
    cache_key = {"word": word, "lang": lang_mode}
    hit, _, cached = await get_cached("dict", cache_key, use_cache=True)
    if hit and cached:
        return cached

    client = get_http_client()
    # English dictionaryapi.dev
    if lang_mode == "en":
        try:
            r = await client.get(
                f"https://api.dictionaryapi.dev/api/v2/entries/en/{quote(word, safe='')}",
                headers={"User-Agent": BOT_UA},
                timeout=1.5,
            )
            if r.status_code == 200:
                entries = r.json()
                if isinstance(entries, list) and entries:
                    e0 = entries[0]
                    phonetic = e0.get("phonetic") or ""
                    if not phonetic:
                        for p in e0.get("phonetics") or []:
                            if p.get("text"):
                                phonetic = p["text"]
                                break
                    meanings_out = []
                    for mn in (e0.get("meanings") or [])[:3]:
                        pos = mn.get("partOfSpeech") or ""
                        defs = []
                        for df in (mn.get("definitions") or [])[:2]:
                            if df.get("definition"):
                                defs.append({
                                    "definition": df["definition"][:240],
                                    "example": (df.get("example") or "")[:180],
                                })
                        syns = [s for s in (mn.get("synonyms") or [])[:5] if s]
                        if defs:
                            meanings_out.append({"part_of_speech": pos, "definitions": defs, "synonyms": syns})
                    if meanings_out:
                        card = {
                            "type": "dictionary",
                            "title": f"Dictionary — {e0.get('word') or word}",
                            "word": e0.get("word") or word,
                            "phonetic": phonetic,
                            "lang": "EN",
                            "meanings": meanings_out,
                            "source": "Free Dictionary API",
                            "source_url": f"https://en.wiktionary.org/wiki/{quote(word, safe='')}",
                        }
                        await set_cached("dict", cache_key, card, ttl_ms=60 * 60 * 1000)
                        return card
        except Exception:
            pass

    # Indonesian (or EN fallback) via Wiktionary MediaWiki API
    wiki_host = "id.wiktionary.org" if lang_mode == "id" else "en.wiktionary.org"
    try:
        r = await client.get(
            f"https://{wiki_host}/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exchars": 1100,
                "titles": word,
                "format": "json",
            },
            headers={"User-Agent": BOT_UA},
            timeout=1.5,
        )
        if r.status_code == 200:
            pages = ((r.json().get("query") or {}).get("pages")) or {}
            for pid, pdata in pages.items():
                if str(pid) == "-1":
                    continue
                ext = (pdata.get("extract") or "").strip()
                if len(ext) < 25:
                    continue
                lines = [ln.strip() for ln in ext.splitlines() if ln.strip() and not ln.strip().startswith("==")]
                defs = [{"definition": ln[:240], "example": ""} for ln in lines[:4] if len(ln) >= 12]
                if defs:
                    card = {
                        "type": "dictionary",
                        "title": f"Kamus — {pdata.get('title') or word}" if lang_mode == "id" else f"Dictionary — {pdata.get('title') or word}",
                        "word": pdata.get("title") or word,
                        "phonetic": "",
                        "lang": lang_mode.upper(),
                        "meanings": [{"part_of_speech": "Wiktionary", "definitions": defs, "synonyms": []}],
                        "source": f"Wiktionary ({lang_mode.upper()})",
                        "source_url": f"https://{wiki_host}/wiki/{quote(word, safe='')}",
                    }
                    await set_cached("dict", cache_key, card, ttl_ms=60 * 60 * 1000)
                    return card
    except Exception:
        pass
    return None


async def build_knowledge_and_cards(
    query: str,
    *,
    topic: str = "general",
    lang_hint: str = "en",
    ranked_results: list[dict] | None = None,
) -> dict:
    """Return {'instant_card': dict|None, 'knowledge_panel': dict|None} within <= 1.8s."""
    local_card = try_local_instant_card(query)
    if local_card:
        return {"instant_card": local_card, "knowledge_panel": None}

    weather_task = fetch_weather_card(query)
    dict_task = fetch_dictionary_or_translate_card(query)
    fx_task = fetch_currency_card(query)
    fin_task = fetch_finance_card(query, topic=topic)
    kp_task = fetch_knowledge_panel(query, lang_hint=lang_hint, ranked_results=ranked_results)

    w_card, d_card, fx_card, fin_card, kp = await asyncio.gather(
        weather_task, dict_task, fx_task, fin_task, kp_task, return_exceptions=True
    )
    instant_card = None
    for cand in (w_card, d_card, fx_card, fin_card):
        if isinstance(cand, dict):
            instant_card = cand
            break

    panel = kp if isinstance(kp, dict) and kp.get("title") else None
    # Suppress generic Wikipedia panel if a dedicated Weather/Dictionary/Translate card already answered cleanly
    if instant_card and instant_card.get("type") in ("weather", "translate", "dictionary"):
        panel = None
    return {"instant_card": instant_card, "knowledge_panel": panel}
