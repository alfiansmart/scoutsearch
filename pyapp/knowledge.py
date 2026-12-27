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

    fx_task = fetch_currency_card(query)
    fin_task = fetch_finance_card(query, topic=topic)
    kp_task = fetch_knowledge_panel(query, lang_hint=lang_hint, ranked_results=ranked_results)

    fx_card, fin_card, kp = await asyncio.gather(fx_task, fin_task, kp_task, return_exceptions=True)
    instant_card = None
    if isinstance(fx_card, dict):
        instant_card = fx_card
    elif isinstance(fin_card, dict):
        instant_card = fin_card

    panel = kp if isinstance(kp, dict) and kp.get("title") else None
    return {"instant_card": instant_card, "knowledge_panel": panel}
