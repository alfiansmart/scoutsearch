"""Schema.org / JSON-LD / OpenGraph & Schema-Driven JSON Extraction ($0 Native + Optional BYOK LLM).

Extracts typed rich metadata (Product, Article, FAQPage, Recipe, Event, Organization/LocalBusiness)
directly from raw HTML at zero cost, and supports Firecrawl/Exa-style JSON Schema extraction
on /api/extract (`schema` + optional `prompt` / BYOK `llm_api_key`).
"""
import html as html_lib
import json
import re
from urllib.parse import urljoin

from .security import get_http_client, validate_public_url

_JSON_LD_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)
_META_TAG_RE = re.compile(r"<meta\b([^>]+)>", re.IGNORECASE)
_ATTR_RE = re.compile(r'([a-zA-Z0-9_:-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'>]+))')
_PRICE_IDR_RE = re.compile(r"\bRp\.?\s*([0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]{4,9})\b", re.IGNORECASE)
_PRICE_USD_RE = re.compile(r"\$\s*([0-9]{1,4}(?:,[0-9]{3})*(?:\.[0-9]{1,2})?)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)\d{3,4}[\s-]?\d{3,5}")
_KV_LINE_RE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?([A-Za-z0-9 _/()-]{2,42})(?:\*\*)?\s*:\s*(.+)$")
_MD_TABLE_ROW_RE = re.compile(r"^\s*\|([^|]+)\|([^|]+)\|")


def _clean_text(val) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        return ", ".join(_clean_text(x) for x in val[:6] if x is not None).strip(", ")
    if isinstance(val, dict):
        return _clean_text(val.get("name") or val.get("text") or val.get("@value") or "")
    s = html_lib.unescape(str(val))
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _to_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    # Handle Indonesian dot-thousands like "131.000" or "1.250.000"
    if re.match(r"^\d{1,3}(\.\d{3})+$", s):
        s = s.replace(".", "")
    else:
        s = s.replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _format_price(price_val, currency: str = "") -> str:
    num = _to_float(price_val)
    cur = (currency or "").upper().strip()
    if num is None:
        return f"{cur} {price_val}".strip() if price_val else ""
    if cur == "IDR" or cur == "RP":
        return f"Rp {int(round(num)):,}".replace(",", ".")
    if cur == "USD":
        return f"${num:,.2f}" if (num % 1) else f"${int(num):,}"
    if cur == "EUR":
        return f"€{num:,.2f}"
    if cur == "GBP":
        return f"£{num:,.2f}"
    if cur == "JPY":
        return f"¥{int(round(num)):,}"
    if cur:
        return f"{cur} {num:,.2f}".rstrip("0").rstrip(".")
    return f"{num:,.2f}".rstrip("0").rstrip(".")


def _parse_meta_tags(html_text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    head_chunk = html_text[:48000]
    for m in _META_TAG_RE.finditer(head_chunk):
        attrs: dict[str, str] = {}
        for am in _ATTR_RE.finditer(m.group(1)):
            k = am.group(1).lower()
            v = am.group(2) if am.group(2) is not None else (am.group(3) if am.group(3) is not None else (am.group(4) or ""))
            attrs[k] = html_lib.unescape(v).strip()
        key = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
        val = attrs.get("content") or ""
        if key and val and key not in meta:
            meta[key] = val[:400]
    return meta


def _flatten_json_ld(node, out: list[dict], depth: int = 0) -> None:
    if depth > 6 or len(out) >= 40:
        return
    if isinstance(node, list):
        for item in node[:20]:
            _flatten_json_ld(item, out, depth + 1)
    elif isinstance(node, dict):
        if "@graph" in node and isinstance(node["@graph"], list):
            _flatten_json_ld(node["@graph"], out, depth + 1)
        if "@type" in node:
            out.append(node)


def _node_types(node: dict) -> list[str]:
    t = node.get("@type")
    if isinstance(t, list):
        return [str(x).split("/")[-1] for x in t if x]
    if isinstance(t, str):
        return [t.split("/")[-1]]
    return []


def _extract_image_url(val, page_url: str = "") -> str:
    raw = ""
    if isinstance(val, str):
        raw = val.strip()
    elif isinstance(val, list) and val:
        return _extract_image_url(val[0], page_url)
    elif isinstance(val, dict):
        raw = str(val.get("url") or val.get("contentUrl") or "").strip()
    if raw and page_url:
        raw = urljoin(page_url, raw)
    return raw if raw.startswith(("http://", "https://")) else ""


def extract_structured_metadata(html_text: str, page_url: str = "") -> dict:
    """Zero-cost Schema.org JSON-LD + OpenGraph + micro-signal metadata extractor."""
    if not html_text:
        return {
            "types": [],
            "products": [],
            "articles": [],
            "faqs": [],
            "recipes": [],
            "events": [],
            "organizations": [],
            "meta": {},
            "rich_snippet": None,
        }

    meta = _parse_meta_tags(html_text)
    nodes: list[dict] = []
    for m in _JSON_LD_RE.finditer(html_text[:300000]):
        raw = m.group(1).strip()
        if not raw:
            continue
        # Strip HTML comment wrappers sometimes left around JSON-LD
        raw = re.sub(r"^\s*<!--|--!?>\s*$", "", raw).strip()
        try:
            parsed = json.loads(raw)
            _flatten_json_ld(parsed, nodes)
        except Exception:
            # Retry after stripping trailing commas before } or ]
            try:
                fixed = re.sub(r",\s*([}\]])", r"\1", raw)
                parsed = json.loads(fixed)
                _flatten_json_ld(parsed, nodes)
            except Exception:
                continue

    types_found: list[str] = []
    products: list[dict] = []
    articles: list[dict] = []
    faqs: list[dict] = []
    recipes: list[dict] = []
    events: list[dict] = []
    organizations: list[dict] = []

    for node in nodes:
        ntypes = _node_types(node)
        for nt in ntypes:
            if nt and nt not in types_found:
                types_found.append(nt)

        low_types = {t.lower() for t in ntypes}

        # Product / Offer
        if "product" in low_types:
            offers = node.get("offers")
            if isinstance(offers, list) and offers:
                offers = offers[0]
            if not isinstance(offers, dict):
                offers = {}
            price_raw = offers.get("price") or offers.get("lowPrice") or offers.get("highPrice")
            currency = str(offers.get("priceCurrency") or "").upper().strip()
            avail_raw = str(offers.get("availability") or "")
            avail = avail_raw.rsplit("/", 1)[-1] if avail_raw else ""
            in_stock = None
            if avail:
                in_stock = "instock" in avail.lower() or "preorder" in avail.lower()

            agg = node.get("aggregateRating") if isinstance(node.get("aggregateRating"), dict) else {}
            rating_val = _to_float(agg.get("ratingValue"))
            review_cnt = _to_float(agg.get("reviewCount") or agg.get("ratingCount"))
            brand_obj = node.get("brand")
            brand = _clean_text(brand_obj.get("name") if isinstance(brand_obj, dict) else brand_obj)

            prod = {
                "name": _clean_text(node.get("name"))[:180],
                "brand": brand[:80],
                "sku": _clean_text(node.get("sku"))[:64],
                "price": _to_float(price_raw),
                "currency": currency,
                "formatted_price": _format_price(price_raw, currency) if price_raw is not None else "",
                "availability": avail,
                "in_stock": in_stock,
                "rating_value": round(rating_val, 2) if rating_val is not None else None,
                "review_count": int(review_cnt) if review_cnt is not None else None,
                "description": _clean_text(node.get("description"))[:320],
                "image": _extract_image_url(node.get("image"), page_url),
            }
            if prod["name"] or prod["price"] is not None:
                products.append(prod)

        # Article / NewsArticle / BlogPosting
        if low_types & {"article", "newsarticle", "blogposting", "techarticle", "reportagearticle"}:
            author_raw = node.get("author")
            if isinstance(author_raw, list) and author_raw:
                author = ", ".join(_clean_text(a) for a in author_raw[:3] if a)
            else:
                author = _clean_text(author_raw)
            pub = _clean_text(node.get("publisher"))
            art = {
                "headline": _clean_text(node.get("headline") or node.get("name"))[:200],
                "author": author[:120],
                "publisher": pub[:100],
                "date_published": str(node.get("datePublished") or "")[:32],
                "date_modified": str(node.get("dateModified") or "")[:32],
                "section": _clean_text(node.get("articleSection"))[:80],
                "description": _clean_text(node.get("description"))[:320],
                "image": _extract_image_url(node.get("image"), page_url),
            }
            if art["headline"] or art["author"] or art["date_published"]:
                articles.append(art)

        # FAQPage
        if "faqpage" in low_types:
            entities = node.get("mainEntity")
            if isinstance(entities, dict):
                entities = [entities]
            if isinstance(entities, list):
                for qa in entities[:15]:
                    if not isinstance(qa, dict):
                        continue
                    q_txt = _clean_text(qa.get("name"))
                    ans_obj = qa.get("acceptedAnswer")
                    a_txt = _clean_text(ans_obj.get("text") if isinstance(ans_obj, dict) else ans_obj)
                    if q_txt and a_txt:
                        faqs.append({"question": q_txt[:220], "answer": a_txt[:420]})

        # Recipe
        if "recipe" in low_types:
            agg = node.get("aggregateRating") if isinstance(node.get("aggregateRating"), dict) else {}
            nut = node.get("nutrition") if isinstance(node.get("nutrition"), dict) else {}
            ing = node.get("recipeIngredient") or []
            recipes.append({
                "name": _clean_text(node.get("name"))[:180],
                "prep_time": str(node.get("prepTime") or "")[:32],
                "cook_time": str(node.get("cookTime") or "")[:32],
                "total_time": str(node.get("totalTime") or "")[:32],
                "calories": _clean_text(nut.get("calories"))[:40],
                "ingredients": [_clean_text(x)[:120] for x in ing[:15] if _clean_text(x)],
                "rating_value": _to_float(agg.get("ratingValue")),
                "review_count": int(_to_float(agg.get("reviewCount") or agg.get("ratingCount")) or 0) or None,
            })

        # Event
        if "event" in low_types:
            loc = node.get("location")
            loc_name = _clean_text(loc.get("name") if isinstance(loc, dict) else loc)
            offers = node.get("offers")
            if isinstance(offers, list) and offers:
                offers = offers[0]
            if not isinstance(offers, dict):
                offers = {}
            events.append({
                "name": _clean_text(node.get("name"))[:180],
                "start_date": str(node.get("startDate") or "")[:32],
                "end_date": str(node.get("endDate") or "")[:32],
                "location": loc_name[:120],
                "price": _to_float(offers.get("price")),
                "currency": str(offers.get("priceCurrency") or "").upper().strip(),
            })

        # Organization / LocalBusiness
        if low_types & {"organization", "localbusiness", "store", "restaurant", "corporation"}:
            addr = node.get("address")
            if isinstance(addr, dict):
                addr_str = ", ".join(
                    str(addr.get(k) or "").strip()
                    for k in ("streetAddress", "addressLocality", "addressRegion", "addressCountry")
                    if addr.get(k)
                )
            else:
                addr_str = _clean_text(addr)
            agg = node.get("aggregateRating") if isinstance(node.get("aggregateRating"), dict) else {}
            org = {
                "name": _clean_text(node.get("name"))[:140],
                "url": str(node.get("url") or "")[:200],
                "telephone": _clean_text(node.get("telephone"))[:60],
                "address": addr_str[:180],
                "rating_value": _to_float(agg.get("ratingValue")),
                "review_count": int(_to_float(agg.get("reviewCount") or agg.get("ratingCount")) or 0) or None,
            }
            if org["name"]:
                organizations.append(org)

    # OpenGraph / product meta fallback when JSON-LD Product is missing
    if not products and (meta.get("product:price:amount") or meta.get("og:price:amount")):
        p_raw = meta.get("product:price:amount") or meta.get("og:price:amount")
        cur = (meta.get("product:price:currency") or meta.get("og:price:currency") or "").upper()
        avail = meta.get("product:availability") or meta.get("og:availability") or ""
        products.append({
            "name": meta.get("og:title") or "",
            "brand": meta.get("product:brand") or "",
            "sku": "",
            "price": _to_float(p_raw),
            "currency": cur,
            "formatted_price": _format_price(p_raw, cur),
            "availability": avail,
            "in_stock": ("in stock" in avail.lower() or "instock" in avail.lower()) if avail else None,
            "rating_value": None,
            "review_count": None,
            "description": meta.get("og:description") or meta.get("description") or "",
            "image": meta.get("og:image") or "",
        })
        if "Product" not in types_found:
            types_found.append("Product")

    # Build compact UI-ready rich_snippet badge object
    rich_snippet = None
    if products:
        p = products[0]
        if p.get("formatted_price") or p.get("rating_value") is not None or p.get("brand"):
            rich_snippet = {
                "type": "Product",
                "name": p.get("name") or "",
                "brand": p.get("brand") or "",
                "price": p.get("price"),
                "currency": p.get("currency") or "",
                "formatted_price": p.get("formatted_price") or "",
                "in_stock": p.get("in_stock"),
                "rating": p.get("rating_value"),
                "review_count": p.get("review_count"),
            }
    elif recipes:
        rc = recipes[0]
        rich_snippet = {
            "type": "Recipe",
            "name": rc.get("name") or "",
            "total_time": rc.get("total_time") or rc.get("cook_time") or "",
            "calories": rc.get("calories") or "",
            "rating": rc.get("rating_value"),
            "review_count": rc.get("review_count"),
        }
    elif events:
        ev = events[0]
        rich_snippet = {
            "type": "Event",
            "name": ev.get("name") or "",
            "start_date": ev.get("start_date") or "",
            "location": ev.get("location") or "",
            "formatted_price": _format_price(ev.get("price"), ev.get("currency") or "") if ev.get("price") is not None else "",
        }
    elif faqs:
        rich_snippet = {
            "type": "FAQPage",
            "faq_count": len(faqs),
            "top_question": faqs[0]["question"],
        }
    elif articles:
        a = articles[0]
        if a.get("author") or a.get("date_published") or a.get("publisher"):
            rich_snippet = {
                "type": "Article",
                "author": a.get("author") or "",
                "publisher": a.get("publisher") or "",
                "published_date": (a.get("date_published") or "")[:10],
                "section": a.get("section") or "",
            }
    elif meta.get("article:published_time") or meta.get("author"):
        rich_snippet = {
            "type": "Article",
            "author": meta.get("author") or meta.get("article:author") or "",
            "publisher": meta.get("og:site_name") or "",
            "published_date": (meta.get("article:published_time") or "")[:10],
            "section": meta.get("article:section") or "",
        }
    elif organizations and (organizations[0].get("rating_value") or organizations[0].get("telephone")):
        o = organizations[0]
        rich_snippet = {
            "type": "Organization",
            "name": o.get("name") or "",
            "rating": o.get("rating_value"),
            "review_count": o.get("review_count"),
            "telephone": o.get("telephone") or "",
        }

    # Lightweight IDR/USD price hint in title/meta description if still no rich_snippet
    if rich_snippet is None:
        probe_txt = f"{meta.get('og:title', '')} {meta.get('og:description', '')} {meta.get('description', '')}"
        m_idr = _PRICE_IDR_RE.search(probe_txt)
        if m_idr:
            num = _to_float(m_idr.group(1))
            if num and num >= 1000:
                rich_snippet = {
                    "type": "Product",
                    "price": num,
                    "currency": "IDR",
                    "formatted_price": _format_price(num, "IDR"),
                }
        else:
            m_usd = _PRICE_USD_RE.search(probe_txt)
            if m_usd:
                num = _to_float(m_usd.group(1))
                if num and num > 0:
                    rich_snippet = {
                        "type": "Product",
                        "price": num,
                        "currency": "USD",
                        "formatted_price": _format_price(num, "USD"),
                    }

    return {
        "types": types_found[:10],
        "products": products[:5],
        "articles": articles[:3],
        "faqs": faqs[:12],
        "recipes": recipes[:2],
        "events": events[:3],
        "organizations": organizations[:2],
        "meta": {k: v for k, v in meta.items() if k in (
            "og:title", "og:description", "og:site_name", "og:type", "og:image",
            "author", "article:published_time", "article:modified_time",
            "product:price:amount", "product:price:currency", "product:availability",
        )},
        "rich_snippet": rich_snippet,
    }


def _normalize_schema_properties(schema: dict) -> dict[str, dict]:
    """Accept full JSON Schema {'properties': {...}} OR shorthand {'price': 'number', 'tags': ['string']}."""
    if not isinstance(schema, dict):
        return {}
    raw_props = schema.get("properties") if isinstance(schema.get("properties"), dict) else schema
    props: dict[str, dict] = {}
    for k, v in list(raw_props.items())[:40]:
        if k in ("type", "required", "title", "description", "$schema", "additionalProperties"):
            continue
        if isinstance(v, dict):
            props[k] = {"type": str(v.get("type") or "string").lower(), "description": str(v.get("description") or "")}
        elif isinstance(v, list):
            props[k] = {"type": "array", "description": ""}
        elif isinstance(v, str):
            props[k] = {"type": v.lower().strip(), "description": ""}
        else:
            props[k] = {"type": "string", "description": ""}
    return props


def _coerce_value(val, field_type: str):
    if val is None:
        return None
    ft = (field_type or "string").lower()
    if ft in ("number", "float"):
        return _to_float(val)
    if ft in ("integer", "int"):
        f = _to_float(val)
        return int(round(f)) if f is not None else None
    if ft in ("boolean", "bool"):
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in ("true", "yes", "1", "in stock", "instock", "available", "tersedia"):
            return True
        if s in ("false", "no", "0", "out of stock", "outofstock", "unavailable", "habis"):
            return False
        return None
    if ft == "array":
        if isinstance(val, list):
            return val
        return [x.strip() for x in str(val).split(",") if x.strip()]
    if ft == "object":
        return val if isinstance(val, dict) else {"value": val}
    if isinstance(val, list):
        return ", ".join(str(x) for x in val[:8])
    return str(val).strip()


def _extract_kv_pairs(markdown_text: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for line in (markdown_text or "").splitlines()[:260]:
        m_tbl = _MD_TABLE_ROW_RE.match(line)
        if m_tbl:
            k = m_tbl.group(1).strip(" *`_").lower()
            v = m_tbl.group(2).strip(" *`_")
            if k and v and not set(k) <= {"-", ":"} and k not in pairs:
                pairs[k] = v[:260]
            continue
        m_kv = _KV_LINE_RE.match(line)
        if m_kv:
            k = m_kv.group(1).strip().lower()
            v = m_kv.group(2).strip()
            if k and v and k not in pairs:
                pairs[k] = v[:260]
    return pairs


def _deterministic_schema_extract(
    structured: dict,
    markdown_text: str,
    plain_text: str,
    page_url: str,
    title: str,
    props: dict[str, dict],
) -> dict:
    p0 = (structured.get("products") or [{}])[0]
    a0 = (structured.get("articles") or [{}])[0]
    r0 = (structured.get("recipes") or [{}])[0]
    e0 = (structured.get("events") or [{}])[0]
    o0 = (structured.get("organizations") or [{}])[0]
    meta = structured.get("meta") or {}
    kv_pairs = _extract_kv_pairs(markdown_text)

    # Fallback price scan from plain_text
    scan_price = p0.get("price")
    scan_currency = p0.get("currency") or ""
    if scan_price is None:
        m_idr = _PRICE_IDR_RE.search(plain_text[:6000])
        if m_idr:
            scan_price = _to_float(m_idr.group(1))
            scan_currency = "IDR"
        else:
            m_usd = _PRICE_USD_RE.search(plain_text[:6000])
            if m_usd:
                scan_price = _to_float(m_usd.group(1))
                scan_currency = "USD"

    out: dict = {}
    for field, spec in props.items():
        fk = field.lower().replace("-", "_")
        ft = spec.get("type", "string")
        val = None

        # 1. Exact/alias Schema.org & metadata mapping
        if fk in ("title", "name", "product_name", "headline", "judul"):
            val = p0.get("name") or a0.get("headline") or r0.get("name") or e0.get("name") or meta.get("og:title") or title
        elif fk in ("price", "harga", "cost", "price_idr", "price_usd", "amount"):
            val = p0.get("price") if p0.get("price") is not None else (e0.get("price") if e0.get("price") is not None else scan_price)
        elif fk in ("formatted_price", "price_text"):
            val = p0.get("formatted_price") or (_format_price(scan_price, scan_currency) if scan_price is not None else None)
        elif fk in ("currency", "mata_uang"):
            val = p0.get("currency") or e0.get("currency") or scan_currency or None
        elif fk in ("brand", "merk", "manufacturer"):
            val = p0.get("brand") or o0.get("name") or meta.get("og:site_name") or None
        elif fk in ("sku", "product_id", "code"):
            val = p0.get("sku") or None
        elif fk in ("availability", "stock", "stok"):
            val = p0.get("availability") or ("InStock" if p0.get("in_stock") is True else ("OutOfStock" if p0.get("in_stock") is False else None))
        elif fk in ("in_stock", "available", "tersedia"):
            val = p0.get("in_stock")
        elif fk in ("rating", "rating_value", "stars", "score"):
            val = p0.get("rating_value") or r0.get("rating_value") or o0.get("rating_value")
        elif fk in ("reviews", "review_count", "rating_count"):
            val = p0.get("review_count") or r0.get("review_count") or o0.get("review_count")
        elif fk in ("author", "penulis", "writer", "byline"):
            val = a0.get("author") or meta.get("author") or None
        elif fk in ("publisher", "site_name", "source"):
            val = a0.get("publisher") or meta.get("og:site_name") or o0.get("name") or None
        elif fk in ("published_date", "date_published", "date", "tanggal"):
            val = a0.get("date_published") or e0.get("start_date") or meta.get("article:published_time") or None
        elif fk in ("description", "summary", "excerpt", "ringkasan"):
            val = p0.get("description") or a0.get("description") or meta.get("og:description") or plain_text[:320].strip()
        elif fk in ("image", "image_url", "thumbnail", "og_image"):
            val = p0.get("image") or a0.get("image") or meta.get("og:image") or None
        elif fk in ("url", "page_url", "canonical_url"):
            val = page_url
        elif fk in ("faqs", "questions", "qa"):
            val = structured.get("faqs") or None
        elif fk in ("ingredients", "bahan"):
            val = r0.get("ingredients") or None
        elif fk in ("location", "address", "alamat"):
            val = e0.get("location") or o0.get("address") or None
        elif fk in ("emails", "email"):
            found = list(dict.fromkeys(_EMAIL_RE.findall(plain_text[:12000])))[:6]
            val = found if ft == "array" else (found[0] if found else None)
        elif fk in ("phones", "phone", "telephone", "telepon"):
            if o0.get("telephone"):
                val = [o0["telephone"]] if ft == "array" else o0["telephone"]
            else:
                found = list(dict.fromkeys(m.strip() for m in _PHONE_RE.findall(plain_text[:10000]) if len(re.sub(r"\D", "", m)) >= 8))[:4]
                val = found if ft == "array" else (found[0] if found else None)
        elif fk in ("specs", "specifications", "features", "highlights", "key_points", "spesifikasi"):
            bullets = [
                ln.lstrip("-*• ").strip()
                for ln in (markdown_text or "").splitlines()
                if re.match(r"^\s*[-*•]\s+\S", ln) and 12 <= len(ln.strip()) <= 200
            ][:12]
            if bullets:
                val = bullets
            elif kv_pairs:
                val = [f"{k}: {v}" for k, v in list(kv_pairs.items())[:10]]

        # 2. Markdown Key:Value / table row fallback for any custom field
        if val is None:
            norm_fk = fk.replace("_", " ")
            for k_raw, v_raw in kv_pairs.items():
                if k_raw == norm_fk or norm_fk in k_raw or k_raw in norm_fk:
                    val = v_raw
                    break

        out[field] = _coerce_value(val, ft) if val is not None else None
    return out


async def extract_with_schema(
    html_text: str,
    markdown_text: str,
    plain_text: str,
    page_url: str,
    title: str,
    schema: dict,
    *,
    prompt: str = "",
    llm_api_key: str = "",
    llm_provider: str = "openai",
    llm_model: str = "",
    llm_base_url: str = "",
    structured: dict | None = None,
) -> dict:
    """Extract schema-validated JSON via $0 deterministic Schema.org/KV + optional BYOK LLM."""
    structured = structured if structured is not None else extract_structured_metadata(html_text, page_url)
    props = _normalize_schema_properties(schema)
    if not props:
        return {
            "data": {},
            "mode": "schema-deterministic",
            "fields_filled": 0,
            "fields_total": 0,
            "schema_types_found": structured.get("types") or [],
        }

    det_data = _deterministic_schema_extract(structured, markdown_text, plain_text, page_url, title, props)
    mode = "schema-deterministic"
    llm_error = None

    # Optional BYOK LLM refinement if key provided (never logged/stored)
    if llm_api_key:
        missing = [k for k, v in det_data.items() if v is None]
        if missing or prompt:
            llm_out, llm_error = await _llm_schema_fill(
                props,
                det_data,
                markdown_text[:6500],
                structured,
                prompt=prompt,
                provider=llm_provider,
                api_key=llm_api_key,
                model=llm_model,
                base_url=llm_base_url,
            )
            if isinstance(llm_out, dict):
                for k, spec in props.items():
                    if k in llm_out and llm_out[k] is not None:
                        coerced = _coerce_value(llm_out[k], spec.get("type", "string"))
                        if coerced is not None:
                            det_data[k] = coerced
                mode = f"byok-{llm_provider.lower().strip() or 'openai'}"

    filled = sum(1 for v in det_data.values() if v is not None and v != "" and v != [])
    res = {
        "data": det_data,
        "mode": mode,
        "fields_filled": filled,
        "fields_total": len(props),
        "schema_types_found": structured.get("types") or [],
    }
    if llm_error:
        res["llm_fallback_reason"] = llm_error
    return res


async def _llm_schema_fill(
    props: dict[str, dict],
    seed: dict,
    markdown_slice: str,
    structured: dict,
    *,
    prompt: str,
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
) -> tuple[dict | None, str | None]:
    prov = (provider or "openai").lower().strip()
    sys_msg = (
        "Extract structured JSON strictly matching the requested fields from the provided web page content. "
        "Return ONLY valid JSON (no markdown fences, no commentary). Use null for fields not present in the content."
    )
    user_msg = (
        f"Target fields & types: {json.dumps(props)}\n"
        f"Additional instruction: {prompt or 'None'}\n"
        f"Pre-extracted Schema.org hints: {json.dumps(seed)}\n"
        f"Schema.org rich snippet: {json.dumps(structured.get('rich_snippet'))}\n\n"
        f"Page Markdown:\n{markdown_slice}"
    )
    client = get_http_client()
    try:
        raw_text = ""
        if prov == "gemini":
            m_name = model or "gemini-2.5-flash"
            resp = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": sys_msg}]},
                    "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                    "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
                },
                timeout=16.0,
            )
            if resp.status_code != 200:
                return None, f"Gemini HTTP {resp.status_code}"
            cands = resp.json().get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts")) if cands else []
            raw_text = "".join(p.get("text", "") for p in parts)
        elif prov == "anthropic":
            m_name = model or "claude-3-5-haiku-latest"
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"},
                json={
                    "model": m_name,
                    "max_tokens": 1200,
                    "temperature": 0.0,
                    "system": sys_msg,
                    "messages": [{"role": "user", "content": user_msg}],
                },
                timeout=16.0,
            )
            if resp.status_code != 200:
                return None, f"Anthropic HTTP {resp.status_code}"
            blocks = resp.json().get("content") or []
            raw_text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        else:
            m_name = model or "gpt-4o-mini"
            endpoint = "https://api.openai.com/v1/chat/completions"
            if base_url:
                clean_base = base_url.strip().rstrip("/")
                await validate_public_url(clean_base)
                endpoint = clean_base if clean_base.endswith("/chat/completions") else f"{clean_base}/chat/completions"
            resp = await client.post(
                endpoint,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                json={
                    "model": m_name,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                },
                timeout=16.0,
            )
            if resp.status_code != 200:
                return None, f"LLM HTTP {resp.status_code}"
            choices = resp.json().get("choices") or []
            raw_text = (((choices[0].get("message") or {}).get("content")) if choices else "") or ""

        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
        parsed = json.loads(raw_text)
        return (parsed if isinstance(parsed, dict) else None), None
    except Exception as exc:
        return None, f"BYOK schema fill failed: {type(exc).__name__}"
