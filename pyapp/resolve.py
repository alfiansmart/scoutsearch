"""Universal Single-Primitive Streaming Evidence Engine (ScoutSearch v8.0 / Resolve).

Unifies search, URL extraction, PDF table parsing, TikTok/Instagram social rehydration,
GitHub/library docs, and multi-URL batching behind ONE zero-click input (`resolve` / `resolve_stream`):
  1. Zero-click input classifier (< 0.1 ms) — no tabs, no mode flags, no tool guessing.
  2. In-RAM rolling Semantic Evidence Memory powered by C99 `_scoutcore.semantic_hash_rerank` (< 1 ms recall).
  3. Event-driven FIRST_COMPLETED engine fan-out with immediate first-paint streaming (~115-300 ms).
  4. Speculative overlapped page/PDF/social extraction started on the FIRST engine arrival.
  5. Silent JS-shell auto-escalation + C99 sliding-window passage grounding + cited synthesis.
"""
from __future__ import annotations

import asyncio
from collections import deque
import json
import re
import time
from typing import AsyncGenerator
from urllib.parse import urlparse

import _scoutcore
from .security import normalize_url, extract_domain
from .extractor import extract_single_url
from .pdf_extractor import is_pdf_url_or_response
from .social import detect_social_platform
from .docs import LIBRARY_REGISTRY, run_docs_lookup
from .knowledge import build_knowledge_and_cards, fetch_knowledge_panel
from .navboost import refresh_signals_if_needed, get_domain_authority, is_domain_blocked
from .search import (
    ENGINE_WEIGHTS,
    _LOGIN_SPAM_DOMAINS,
    _gather_with_soft_deadline,
    parse_search_operators,
    _maybe_build_expanded_query,
    _run_expanded_fanout,
    _fetch_query_images,
    _is_valid_image_url,
    _canonical_image_dedup_key,
    select_engines,
    detect_topic,
)

_URL_RE = re.compile(r"^https?://[^\s<>\"']+$", re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(
    r"^(?:www\.)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z]{2,})+(?:/[^\s<>\"']*)?$",
    re.IGNORECASE,
)
_GH_REPO_URL_RE = re.compile(r"^https?://(?:www\.)?github\.com/([a-z0-9_.-]+)/([a-z0-9_.-]+)/?$", re.IGNORECASE)
_GH_SHORTHAND_RE = re.compile(r"^([a-z0-9_.-]+/[a-z0-9_.-]+)(?:\s+(.+))?$", re.IGNORECASE)
_DOCS_PREFIX_RE = re.compile(r"^(?:docs?[:/]\s*)([a-z0-9_./-]+)(?:\s+(.+))?$", re.IGNORECASE)
_SOCIAL_QUERY_RE = re.compile(r"\b(tiktok|instagram|ig\s+reels?|reels?|tt\s+video)\b", re.IGNORECASE)
_DOCS_HINT_RE = re.compile(r"\b(docs?|documentation|api\s+reference|example|snippet|usage|tutorial|sdk)\b", re.IGNORECASE)

# Domains that return tiny JS/video shells (< 20 words) over plain HTTP and waste grounding slots
_SKIP_GROUND_DOMAINS = {
    "youtube.com",
    "youtu.be",
    "m.youtube.com",
    "music.youtube.com",
    "hub.docker.com",
    "crates.io",
    "npmjs.com",
    "x.com",
    "twitter.com",
    "vimeo.com",
    "dailymotion.com",
}


def _is_readable_grounding_url(url: str) -> bool:
    dom = extract_domain(url).lower()
    if dom in _SKIP_GROUND_DOMAINS:
        return False
    for skip in _SKIP_GROUND_DOMAINS:
        if dom.endswith("." + skip):
            return False
    return True



# ---------------------------------------------------------------------------
# In-RAM Rolling Semantic Evidence Memory (< 4 MB RAM, < 1 ms C99 SIMD recall)
# ---------------------------------------------------------------------------
class EvidenceMemory:
    """Zero-cost rolling ring buffer of extracted evidence chunks queried via C99 semantic_hash_rerank."""

    def __init__(self, max_chunks: int = 1200, ttl_s: float = 1800.0) -> None:
        self._chunks: deque[dict] = deque(maxlen=max_chunks)
        self._by_key: set[str] = set()
        self._ttl_s = ttl_s

    def stats(self) -> dict:
        return {"chunks_indexed": len(self._chunks), "max_chunks": self._chunks.maxlen}

    def clear(self) -> None:
        self._chunks.clear()
        self._by_key.clear()

    def remember(
        self,
        *,
        url: str,
        title: str,
        text: str,
        domain: str = "",
        document_type: str = "html",
        tables_count: int = 0,
    ) -> int:
        if not url or not text or len(text.strip()) < 60:
            return 0
        norm = normalize_url(url)
        dom = domain or extract_domain(norm)
        clean = re.sub(r"\s+", " ", text).strip()
        # Split into up to 4 ~480-char overlapping semantic chunks per document
        added = 0
        now = time.time()
        step = 420
        win = 520
        for idx, start in enumerate(range(0, min(len(clean), step * 4), step)):
            seg = clean[start : start + win].strip()
            if len(seg) < 60:
                continue
            key = f"{norm}#{idx}"
            if key in self._by_key:
                continue
            if len(self._chunks) == self._chunks.maxlen:
                evicted = self._chunks[0]
                self._by_key.discard(evicted.get("_key", ""))
            self._chunks.append(
                {
                    "_key": key,
                    "url": norm,
                    "domain": dom,
                    "title": (title or dom)[:180],
                    "snippet": seg,
                    "document_type": document_type,
                    "tables_count": int(tables_count or 0),
                    "score": 0.5,
                    "ts": now,
                }
            )
            self._by_key.add(key)
            added += 1
        return added

    def recall(self, query: str, *, top_k: int = 3, min_sim: float = 0.40) -> list[dict]:
        if not query or not self._chunks:
            return []
        now = time.time()
        live = [c for c in self._chunks if (now - c["ts"]) <= self._ttl_s]
        if not live:
            return []
        # Fast C99 512-dim subword + bilingual semantic hash cosine rerank (< 0.5 ms for 400 chunks)
        t0 = time.perf_counter()
        scored = _scoutcore.semantic_hash_rerank(query, live, 1.0)
        recall_ms = round((time.perf_counter() - t0) * 1000, 3)

        # Deduplicate by URL, keeping best chunk per URL above min_sim
        best_by_url: dict[str, dict] = {}
        for row in scored:
            sim = float(row.get("semantic_sim") or 0.0)
            if sim < min_sim:
                continue
            c = live[row["index"]]
            u = c["url"]
            prev = best_by_url.get(u)
            if prev is None or sim > prev["memory_similarity"]:
                best_by_url[u] = {
                    "url": u,
                    "domain": c["domain"],
                    "title": c["title"],
                    "best_passage": c["snippet"],
                    "snippet": c["snippet"],
                    "document_type": c["document_type"],
                    "tables_count": c["tables_count"],
                    "memory_similarity": round(sim, 3),
                    "memory_recall_ms": recall_ms,
                    "from_memory": True,
                }
        ranked = sorted(best_by_url.values(), key=lambda x: x["memory_similarity"], reverse=True)
        return ranked[:top_k]


EVIDENCE_MEMORY = EvidenceMemory()


# ---------------------------------------------------------------------------
# Zero-Click Input Classifier (< 0.1 ms)
# ---------------------------------------------------------------------------
def _looks_like_url(line: str) -> str | None:
    s = line.strip().strip("<>\"'")
    if not s or " " in s:
        return None
    if _URL_RE.match(s):
        return s
    if _BARE_DOMAIN_RE.match(s):
        return f"https://{s}"
    return None


def classify_input(raw_input: str) -> dict:
    """Inspect any freeform input (question, URL, PDF, social link, GitHub repo, or multi-URL list) in < 0.1 ms."""
    text = (raw_input or "").strip()
    if not text:
        raise ValueError("Input is required")

    # 1. Multi-line URL batch?
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        urls = [u for u in (_looks_like_url(ln) for ln in lines) if u]
        if len(urls) >= 2 and len(urls) >= len(lines) - 1:
            return {
                "kind": "batch_urls",
                "urls": urls[:20],
                "query": text,
                "reason": f"Detected {len(urls)} URLs — parallel extraction",
            }

    # 2. Single URL (PDF / Social / GitHub repo / Web page)
    single_url = _looks_like_url(text)
    if single_url:
        if is_pdf_url_or_response(single_url):
            return {
                "kind": "pdf_url",
                "url": single_url,
                "query": single_url,
                "reason": "Direct PDF URL — native C99 PDFium FFI + table extraction",
            }
        plat = detect_social_platform(single_url)
        if plat:
            return {
                "kind": "social_url",
                "platform": plat,
                "url": single_url,
                "query": single_url,
                "reason": f"Direct {plat.title()} URL — public rehydration + structured stats",
            }
        gh_m = _GH_REPO_URL_RE.match(single_url)
        if gh_m:
            repo = f"{gh_m.group(1)}/{gh_m.group(2)}"
            return {
                "kind": "github_docs",
                "library": repo,
                "topic": "",
                "url": single_url,
                "query": single_url,
                "reason": f"GitHub repository ({repo}) — llms.txt + MDX/code extraction",
            }
        return {
            "kind": "web_url",
            "url": single_url,
            "query": single_url,
            "reason": "Direct URL — C99 readability + silent SPA escalation",
        }

    # 3. Explicit docs prefix (`docs: fastapi websocket` or `owner/repo topic`)
    dm = _DOCS_PREFIX_RE.match(text)
    if dm:
        return {
            "kind": "github_docs",
            "library": dm.group(1).strip(),
            "topic": (dm.group(2) or "").strip(),
            "query": text,
            "reason": f"Library docs query ({dm.group(1).strip()})",
        }
    gh_sh = _GH_SHORTHAND_RE.match(text)
    if gh_sh and "/" in gh_sh.group(1) and not text.startswith(("http://", "https://")):
        owner_repo = gh_sh.group(1)
        if not any(owner_repo.lower().endswith(ext) for ext in (".com", ".org", ".io", ".net", ".id")):
            return {
                "kind": "github_docs",
                "library": owner_repo,
                "topic": (gh_sh.group(2) or "").strip(),
                "query": text,
                "reason": f"GitHub shorthand ({owner_repo}) — docs & code extraction",
            }

    # 4. Known library + explicit docs/reference/example intent (e.g. "fastapi websocket docs")
    toks = [t.lower().strip(",.?!:;()[]{}") for t in text.split() if t.strip()]
    if toks and _DOCS_HINT_RE.search(text):
        for tok in toks[:3]:
            if tok in LIBRARY_REGISTRY:
                rest = " ".join(t for t in toks if t != tok and t not in ("docs", "doc", "documentation")).strip()
                return {
                    "kind": "github_docs",
                    "library": tok,
                    "topic": rest,
                    "query": text,
                    "reason": f"Detected {LIBRARY_REGISTRY[tok]['name']} documentation query",
                }

    # 5. Social-focused natural query (TikTok / Instagram)
    if _SOCIAL_QUERY_RE.search(text):
        return {
            "kind": "social_query",
            "query": text,
            "reason": "Social search query — TikTok/Instagram post & profile discovery",
        }

    # 6. General evidence query (web + news + PDFs + knowledge + overlapped full-page passage grounding)
    return {
        "kind": "evidence_query",
        "query": text,
        "reason": "Universal evidence search — hedged engines + overlapped full-page grounding",
    }


def _compact_evidence_card(ext: dict, *, best_passage: str = "", passage_score: float = 0.0, rank_score: float = 0.0) -> dict:
    """Normalize any extracted URL/PDF/social result into a uniform evidence card."""
    doc_type = ext.get("document_type") or ("social" if ext.get("social_data") else "html")
    excerpt = best_passage or ext.get("excerpt") or (ext.get("text") or "")[:360]
    card = {
        "url": ext.get("final_url") or ext.get("url") or "",
        "domain": ext.get("domain") or extract_domain(ext.get("url") or ""),
        "title": ext.get("title") or ext.get("domain") or "Untitled",
        "document_type": doc_type,
        "render_engine": ext.get("render_engine") or "fast-http-c",
        "escalated_from": ext.get("escalated_from"),
        "excerpt": excerpt[:420],
        "best_passage": best_passage or excerpt[:420],
        "passage_score": round(float(passage_score), 3) if passage_score else None,
        "score": round(float(rank_score), 3) if rank_score else None,
        "markdown": ext.get("markdown") or "",
        "word_count": int(ext.get("word_count") or 0),
        "headings": (ext.get("headings") or [])[:10],
        "og_image": ext.get("og_image"),
        "rich_snippet": ext.get("rich_snippet"),
        "social_data": ext.get("social_data"),
        "tables": ext.get("tables") or [],
        "table_count": int(ext.get("table_count") or len(ext.get("tables") or [])),
        "page_count": ext.get("page_count"),
        "pages_extracted": ext.get("pages_extracted"),
        "pdf_parse_ms": ext.get("pdf_parse_ms"),
        "extracted_json": ext.get("extracted_json"),
        "latency_ms": int(ext.get("latency_ms") or 0),
        "ok": bool(ext.get("ok")),
        "error": ext.get("error"),
    }
    return card


def _rank_candidates_fast(
    query: str,
    by_url: dict[str, dict],
    max_results: int,
    *,
    exact_phrases: list[str],
    excluded_terms: list[str],
    required_filetype: str,
) -> list[dict]:
    candidates = list(by_url.values())
    if not candidates:
        return []
    if exact_phrases or excluded_terms or required_filetype:
        op_res = _scoutcore.filter_operators(candidates, exact_phrases, excluded_terms, required_filetype)
        kept = op_res.get("kept_indices") or []
        if kept:
            candidates = [candidates[i] for i in kept]

    c_input = []
    for c in candidates:
        dom = c.get("domain") or ""
        c_input.append(
            {
                "title": c.get("title") or "",
                "url": c.get("url") or "",
                "domain": dom,
                "snippet": c.get("snippet") or "",
                "content": c.get("content") or "",
                "rrf_score": float(c.get("rrf_score") or 0.04),
                "source_count": len(c.get("sources") or []) or 1,
                "authority": get_domain_authority(dom),
                "recency": 0.0,
            }
        )
    ranked_rows = _scoutcore.rank_results(query, c_input, min(max_results, len(c_input)), 0.82)
    out = []
    for r in ranked_rows:
        orig = candidates[r["index"]]
        out.append(
            {
                "title": orig["title"],
                "url": orig["url"],
                "domain": orig["domain"],
                "snippet": orig.get("snippet") or "",
                "content": orig.get("content") or orig.get("snippet") or "",
                "sources": list(orig.get("sources") or []),
                "image_url": orig.get("image_url"),
                "published_date": orig.get("published_date"),
                "score": r["score"],
                "signals": {
                    "bm25": r["bm25"],
                    "phrase": r["phrase"],
                    "fuzzy": r["fuzzy"],
                    "coverage": r["coverage"],
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# Universal Streaming Resolver (SSE / AsyncGenerator)
# ---------------------------------------------------------------------------
async def resolve_stream(params: dict) -> AsyncGenerator[dict, None]:
    """Stream progressive, grounded evidence events for ANY input (zero clicks, zero mode flags)."""
    t0 = time.perf_counter()
    raw_input = str(params.get("input") or params.get("query") or params.get("url") or "").strip()
    if not raw_input:
        raise ValueError("input (query, URL, PDF, social link, or batch) is required")

    max_results = max(1, min(int(params.get("max_results") or 8), 15))
    ground_top = max(0, min(int(params.get("ground_top") if params.get("ground_top") is not None else 3), 5))
    max_chars = max(1000, min(int(params.get("max_chars") or 18000), 120000))
    use_cache = params.get("use_cache", True) is not False
    schema = params.get("schema") if isinstance(params.get("schema"), dict) else None
    prompt = str(params.get("prompt") or "").strip()
    worker_url = str(params.get("worker_url") or "").strip()
    worker_key = str(params.get("worker_key") or "").strip()

    def _ms() -> int:
        return round((time.perf_counter() - t0) * 1000)

    intent = classify_input(raw_input)
    kind = intent["kind"]
    yield {"event": "intent", "data": {**intent, "elapsed_ms": _ms()}}

    # ---- CASE 1: Direct URL (Web / PDF / Social) ----
    if kind in ("pdf_url", "social_url", "web_url"):
        url = intent["url"]
        ext = await extract_single_url(
            url,
            max_chars=max_chars if kind != "pdf_url" else max(max_chars, 60000),
            timeout_s=12.0 if kind == "pdf_url" else 8.0,
            use_cache=use_cache,
            mode="fast",
            include_links=True,
            schema=schema,
            prompt=prompt,
            worker_url=worker_url,
            worker_key=worker_key,
        )
        if ext.get("ok") and (ext.get("text") or ext.get("markdown")):
            EVIDENCE_MEMORY.remember(
                url=ext.get("final_url") or url,
                title=ext.get("title") or "",
                text=ext.get("text") or ext.get("markdown") or "",
                domain=ext.get("domain") or "",
                document_type=ext.get("document_type") or "html",
                tables_count=int(ext.get("table_count") or 0),
            )
        card = _compact_evidence_card(ext, rank_score=1.0 if ext.get("ok") else 0.0)
        yield {"event": "evidence", "data": {"index": 0, "item": card, "elapsed_ms": _ms()}}
        answer_text = card["excerpt"] if card["ok"] else f"Extraction failed: {card.get('error') or 'unknown error'}"
        yield {
            "event": "done",
            "data": {
                "kind": kind,
                "query": raw_input,
                "answer": answer_text,
                "evidence": [card],
                "results": [card],
                "first_evidence_ms": _ms(),
                "total_ms": _ms(),
                "memory_stats": EVIDENCE_MEMORY.stats(),
            },
        }
        return

    # ---- CASE 2: Multi-URL Batch ----
    if kind == "batch_urls":
        urls = intent["urls"]
        sem = asyncio.Semaphore(5)

        async def _ext_one(idx: int, u: str) -> tuple[int, dict]:
            async with sem:
                res = await extract_single_url(
                    u,
                    max_chars=min(max_chars, 24000),
                    timeout_s=10.0 if is_pdf_url_or_response(u) else 7.0,
                    use_cache=use_cache,
                    mode="fast",
                    schema=schema,
                    prompt=prompt,
                    worker_url=worker_url,
                    worker_key=worker_key,
                )
                return idx, res

        tasks = [asyncio.create_task(_ext_one(i, u)) for i, u in enumerate(urls)]
        cards_by_idx: dict[int, dict] = {}
        first_ms: int | None = None
        for fut in asyncio.as_completed(tasks):
            idx, ext = await fut
            if ext.get("ok") and (ext.get("text") or ext.get("markdown")):
                EVIDENCE_MEMORY.remember(
                    url=ext.get("final_url") or urls[idx],
                    title=ext.get("title") or "",
                    text=ext.get("text") or ext.get("markdown") or "",
                    domain=ext.get("domain") or "",
                    document_type=ext.get("document_type") or "html",
                    tables_count=int(ext.get("table_count") or 0),
                )
            card = _compact_evidence_card(ext, rank_score=1.0 if ext.get("ok") else 0.0)
            cards_by_idx[idx] = card
            if first_ms is None:
                first_ms = _ms()
            yield {"event": "evidence", "data": {"index": idx, "item": card, "elapsed_ms": _ms()}}

        ordered = [cards_by_idx[i] for i in range(len(urls)) if i in cards_by_idx]
        ok_cnt = sum(1 for c in ordered if c.get("ok"))
        yield {
            "event": "done",
            "data": {
                "kind": kind,
                "query": raw_input,
                "answer": f"Extracted {ok_cnt}/{len(ordered)} URLs in {_ms()} ms.",
                "evidence": ordered,
                "results": ordered,
                "first_evidence_ms": first_ms or _ms(),
                "total_ms": _ms(),
                "memory_stats": EVIDENCE_MEMORY.stats(),
            },
        }
        return

    # ---- CASE 3: GitHub / Library Documentation ----
    if kind == "github_docs":
        doc_res = await run_docs_lookup(
            {
                "library": intent["library"],
                "topic": intent.get("topic") or "",
                "tokens": max(1500, min(max_chars // 4, 8000)),
                "mode": "code" if intent.get("topic") else "info",
                "use_cache": use_cache,
            }
        )
        chunks = doc_res.get("snippets") or doc_res.get("chunks") or []
        cards = []
        for idx, ch in enumerate(chunks[:6]):
            txt = ch.get("code") or ch.get("content") or ch.get("markdown") or ""
            explanation = ch.get("explanation") or ch.get("summary") or ""
            md = f"### {ch.get('title') or ch.get('heading') or 'Snippet'}\n\n{explanation}\n\n```{ch.get('language') or ''}\n{ch['code']}\n```" if ch.get("code") else (ch.get("content") or "")
            u = ch.get("source_url") or ch.get("url") or doc_res.get("docs_url") or ""
            if u and txt:
                EVIDENCE_MEMORY.remember(url=u, title=ch.get("title") or doc_res.get("library") or "", text=f"{explanation} {txt}", document_type="docs")
            card = {
                "url": u,
                "domain": extract_domain(u) or "github.com",
                "title": ch.get("title") or ch.get("heading") or doc_res.get("library") or intent["library"],
                "document_type": "docs",
                "render_engine": "scoutcore-mdx-c99",
                "excerpt": (explanation or txt)[:360],
                "best_passage": (explanation or txt)[:420],
                "markdown": md,
                "word_count": len((explanation + " " + txt).split()),
                "language": ch.get("language"),
                "code": ch.get("code"),
                "score": ch.get("score") or 0.9,
                "ok": True,
            }
            cards.append(card)
            yield {"event": "evidence", "data": {"index": idx, "item": card, "elapsed_ms": _ms()}}

        yield {
            "event": "done",
            "data": {
                "kind": kind,
                "query": raw_input,
                "library": doc_res.get("library"),
                "docs_url": doc_res.get("docs_url"),
                "answer": doc_res.get("markdown", "")[:1200] if doc_res.get("markdown") else f"Resolved {len(cards)} documentation blocks for {intent['library']}.",
                "markdown": doc_res.get("markdown") or "",
                "evidence": cards,
                "results": cards,
                "first_evidence_ms": _ms(),
                "total_ms": _ms(),
                "memory_stats": EVIDENCE_MEMORY.stats(),
            },
        }
        return

    # ---- CASE 4 & 5: Streaming Evidence Query & Social Query (Zero-Wait Hedged Fan-out + Speculative Overlap!) ----
    await refresh_signals_if_needed()
    ops = parse_search_operators(raw_input)
    query = ops["clean_query"] or raw_input
    exact_phrases = ops["exact_phrases"]
    excluded_terms = ops["excluded_terms"]
    required_filetype = ops["filetype"] or ""
    include_domains = list(ops.get("include_sites") or [])
    exclude_domains = list(ops.get("exclude_sites") or [])

    # Phase 0 (t < 5 ms): Instant Semantic Evidence Memory Recall (even on reworded queries!)
    mem_hits = EVIDENCE_MEMORY.recall(query, top_k=3, min_sim=0.42)
    first_evidence_ms: float | int | None = None
    if mem_hits:
        first_evidence_ms = round((time.perf_counter() - t0) * 1000, 2)
        yield {"event": "memory", "data": {"items": mem_hits, "elapsed_ms": first_evidence_ms}}

    lang_info = _scoutcore.detect_language(query)
    lang_code = lang_info.get("lang") or "en"
    is_regional_id = bool(lang_info.get("is_regional_id"))
    resolved_topic = "social" if kind == "social_query" else detect_topic(query)

    upstream_parts = [query]
    if len(include_domains) == 1:
        upstream_parts.append(f"site:{include_domains[0]}")
    if required_filetype:
        upstream_parts.append(f"filetype:{required_filetype}")
    upstream_query = " ".join(upstream_parts).strip()

    selected_engines = select_engines(resolved_topic, None, is_regional_id=is_regional_id)
    hard_timeout_s = 3.2 if resolved_topic == "social" else 2.0
    soft_deadline_s = 1.9 if resolved_topic == "social" else 0.95
    min_early = 3

    by_url: dict[str, dict] = {}
    q_lower = query.lower()
    allow_login_domains = any(k in q_lower for k in ("drive", "login", "sign in", "account"))

    def _merge_resp(resp: dict, weight_scale: float = 1.0) -> int:
        if not resp.get("ok") or not resp.get("results"):
            return 0
        weight = ENGINE_WEIGHTS.get(resp["engine"], 1.0) * weight_scale
        src_label = resp["engine"]
        added_or_upd = 0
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
            added_or_upd += 1
        return added_or_upd

    # Streaming queue so we yield the instant the FIRST engine arrives while engines + speculative extraction overlap!
    event_q: asyncio.Queue[dict | None] = asyncio.Queue()
    speculative_tasks: dict[str, asyncio.Task] = {}
    emitted_initial = False
    engines_seen: list[str] = []

    async def _on_engine_arrival(resp: dict) -> None:
        nonlocal emitted_initial, first_evidence_ms
        cnt = _merge_resp(resp, weight_scale=1.0)
        if cnt <= 0:
            return
        engines_seen.append(resp["engine"])
        # Immediately rank current candidates in < 0.5 ms C99 and stream first paint!
        prelim = _rank_candidates_fast(
            query,
            by_url,
            max_results,
            exact_phrases=exact_phrases,
            excluded_terms=excluded_terms,
            required_filetype=required_filetype,
        )
        if not emitted_initial and prelim:
            emitted_initial = True
            now_ms = _ms()
            if first_evidence_ms is None:
                first_evidence_ms = now_ms
            await event_q.put(
                {
                    "event": "results",
                    "data": {
                        "phase": "initial",
                        "engine": resp["engine"],
                        "results": prelim,
                        "elapsed_ms": now_ms,
                    },
                }
            )
        # Speculative overlapped extraction: start extracting top readable URLs on the VERY FIRST engine arrival!
        if ground_top > 0 and len(speculative_tasks) < ground_top:
            for item in prelim:
                if len(speculative_tasks) >= ground_top:
                    break
                u = item["url"]
                if u in speculative_tasks or not _is_readable_grounding_url(u):
                    continue
                speculative_tasks[u] = asyncio.create_task(
                    extract_single_url(
                        u,
                        max_chars=12000,
                        timeout_s=4.5 if is_pdf_url_or_response(u) else 3.2,
                        use_cache=use_cache,
                        mode="fast",
                        worker_url=worker_url,
                        worker_key=worker_key,
                    )
                )

    expanded_q = _maybe_build_expanded_query(query, include_domains) if not ops["has_operators"] else None
    kp_task = asyncio.create_task(build_knowledge_and_cards(query, topic=resolved_topic, lang_hint=lang_code))
    img_task = asyncio.create_task(_fetch_query_images(query, limit=6, timeout_s=1.0))
    exp_task = (
        asyncio.create_task(_run_expanded_fanout(expanded_q, lang_code, max(max_results, 8), soft_deadline_s))
        if expanded_q
        else None
    )

    async def _run_fanout() -> list[dict]:
        try:
            return await _gather_with_soft_deadline(
                selected_engines,
                upstream_query,
                query,
                max(max_results, 8),
                hard_timeout_s,
                soft_deadline_s,
                min_engines_for_early_exit=min_early,
                lang=lang_code,
                on_engine_result=_on_engine_arrival,
            )
        finally:
            await event_q.put(None)

    fanout_task = asyncio.create_task(_run_fanout())

    # Drain initial fast-paint SSE events AS THEY ARRIVE (at t ≈ 110–300 ms!)
    while True:
        ev = await event_q.get()
        if ev is None:
            break
        yield ev

    engine_responses = await fanout_task

    # Give aux tasks at most 180 ms grace so they never stall evidence delivery
    aux = [t for t in (exp_task, img_task, kp_task) if t is not None and not t.done()]
    if aux:
        await asyncio.wait(aux, timeout=0.18)
        for t in aux:
            if not t.done():
                t.cancel()

    def _safe_res(t: asyncio.Task | None, default):
        if t is None or not t.done() or t.cancelled():
            return default
        try:
            return t.result()
        except Exception:
            return default

    for resp in engine_responses:
        _merge_resp(resp, weight_scale=1.0)
    for exp_r in _safe_res(exp_task, []):
        _merge_resp(exp_r, weight_scale=0.88)

    ranked = _rank_candidates_fast(
        query,
        by_url,
        max_results,
        exact_phrases=exact_phrases,
        excluded_terms=excluded_terms,
        required_filetype=required_filetype,
    )

    # Near-duplicate collapse via our AVX2 SimHash64 + L1d SoA C99 clusterer (< 0.3 ms)
    if len(ranked) >= 3:
        cl = _scoutcore.cluster_near_duplicates(ranked, 8, 0.56)
        canon_idxs = cl.get("canonical_indices") or []
        if canon_idxs:
            ranked = [ranked[i] for i in canon_idxs][:max_results]

    kp_bundle = _safe_res(kp_task, {"instant_card": None, "knowledge_panel": None})
    instant_card = kp_bundle.get("instant_card") if isinstance(kp_bundle, dict) else None
    knowledge_panel = kp_bundle.get("knowledge_panel") if isinstance(kp_bundle, dict) else None
    fetched_images = _safe_res(img_task, [])

    # Deduplicated on-topic images
    images_out: list[dict] = []
    seen_img: set[str] = set()
    for img in fetched_images:
        u = img.get("url") or ""
        if not _is_valid_image_url(u):
            continue
        dk = _canonical_image_dedup_key(u)
        if dk in seen_img:
            continue
        seen_img.add(dk)
        images_out.append(img)
        if len(images_out) >= 8:
            break

    if first_evidence_ms is None and ranked:
        first_evidence_ms = _ms()

    yield {
        "event": "results",
        "data": {
            "phase": "ranked",
            "engines_used": [r["engine"] for r in engine_responses if r.get("ok") and r.get("results")],
            "results": ranked,
            "instant_card": instant_card,
            "knowledge_panel": knowledge_panel,
            "images": images_out,
            "elapsed_ms": _ms(),
        },
    }

    # Phase 2: Harvest overlapped speculative extractions (skip low-value shells + keep 1 backup slot)
    grounded_cards: list[dict] = []
    if ground_top > 0 and ranked:
        readable_pairs = [(idx, r["url"]) for idx, r in enumerate(ranked) if _is_readable_grounding_url(r["url"])]
        if not readable_pairs:
            readable_pairs = [(idx, r["url"]) for idx, r in enumerate(ranked)]
        candidate_pairs = readable_pairs[: min(ground_top + 1, len(readable_pairs))]
        target_urls = [u for _, u in candidate_pairs]
        used_urls = set(target_urls)
        url_to_rank_idx = {u: idx for idx, u in candidate_pairs}

        for u, t in list(speculative_tasks.items()):
            if u not in used_urls and not t.done():
                t.cancel()

        ground_tasks: list[asyncio.Task] = []
        for u in target_urls:
            if u in speculative_tasks:
                t = speculative_tasks[u]
            else:
                t = asyncio.create_task(
                    extract_single_url(
                        u,
                        max_chars=12000,
                        timeout_s=4.5 if is_pdf_url_or_response(u) else 3.2,
                        use_cache=use_cache,
                        mode="fast",
                        worker_url=worker_url,
                        worker_key=worker_key,
                    )
                )
            ground_tasks.append(t)

        # Stream each grounded source as soon as it finishes (often 0 ms extra wait thanks to overlap!)
        task_to_url = dict(zip(ground_tasks, target_urls))
        pending_g = set(ground_tasks)
        raw_texts: list[tuple[int, dict, str]] = []

        while pending_g and len(grounded_cards) < ground_top:
            done_g, pending_g = await asyncio.wait(pending_g, timeout=3.5, return_when=asyncio.FIRST_COMPLETED)
            if not done_g:
                for p in pending_g:
                    p.cancel()
                break
            for dt in done_g:
                if len(grounded_cards) >= ground_top:
                    break
                u = task_to_url[dt]
                ridx = url_to_rank_idx[u]
                try:
                    ext = dt.result()
                except Exception:
                    ext = {"ok": False, "url": u, "error": "Extraction failed"}
                if not isinstance(ext, dict) or not ext.get("ok"):
                    continue
                full_txt = ext.get("text") or ext.get("markdown") or ""
                wc = int(ext.get("word_count") or len(full_txt.split()))
                has_rich = bool(ext.get("tables") or ext.get("social_data"))
                if not full_txt or (wc < 20 and not has_rich):
                    continue
                # Pinpoint exact atomic passage in < 0.1 ms with C99 O(N) sliding window!
                ph_list = _scoutcore.rerank_passages(query, [full_txt], 420)
                ph = ph_list[0] if ph_list else {}
                best_p = (ph.get("best_passage") or "").strip()
                p_sc = float(ph.get("passage_score") or 0.0)

                # Index into rolling In-RAM Semantic Evidence Memory for < 1 ms future follow-ups!
                EVIDENCE_MEMORY.remember(
                    url=ext.get("final_url") or u,
                    title=ext.get("title") or ranked[ridx]["title"],
                    text=full_txt,
                    domain=ext.get("domain") or ranked[ridx]["domain"],
                    document_type=ext.get("document_type") or "html",
                    tables_count=int(ext.get("table_count") or 0),
                )

                card = _compact_evidence_card(
                    ext,
                    best_passage=best_p,
                    passage_score=p_sc,
                    rank_score=ranked[ridx]["score"],
                )
                grounded_cards.append(card)
                raw_texts.append((ridx, card, best_p or full_txt[:1800]))

                # Upgrade the ranked list entry in-place too
                if best_p and len(best_p) >= 50:
                    ranked[ridx]["best_passage"] = best_p
                    ranked[ridx]["snippet"] = best_p
                ranked[ridx]["document_type"] = card["document_type"]
                ranked[ridx]["render_engine"] = card["render_engine"]
                ranked[ridx]["escalated_from"] = card["escalated_from"]
                if card["tables"]:
                    ranked[ridx]["tables"] = card["tables"]
                    ranked[ridx]["table_count"] = card["table_count"]
                if card["social_data"]:
                    ranked[ridx]["social_data"] = card["social_data"]
                if card["og_image"] and not ranked[ridx].get("image_url"):
                    ranked[ridx]["image_url"] = card["og_image"]

                yield {"event": "evidence", "data": {"index": ridx, "item": card, "elapsed_ms": _ms()}}

        for p in pending_g:
            if not p.done():
                p.cancel()

        # Phase 3: Synthesize cited answer grounded on FULL extracted passages (not thin snippets!)
        synth_sources = [txt for _, _, txt in sorted(raw_texts, key=lambda x: x[0])]
        if not synth_sources:
            synth_sources = [f"{r['title']}. {r['snippet']}" for r in ranked[:5]]
        answer = _scoutcore.extractive_answer(query, synth_sources, 3)
    else:
        for t in speculative_tasks.values():
            if not t.done():
                t.cancel()
        synth_sources = [f"{r['title']}. {r['snippet']}" for r in ranked[:5]]
        answer = _scoutcore.extractive_answer(query, synth_sources, 3) if synth_sources else ""

    yield {
        "event": "answer",
        "data": {"answer": answer, "grounded_count": len(grounded_cards), "elapsed_ms": _ms()},
    }
    yield {
        "event": "done",
        "data": {
            "kind": kind,
            "query": raw_input,
            "answer": answer,
            "instant_card": instant_card,
            "knowledge_panel": knowledge_panel,
            "images": images_out,
            "memory_hits": mem_hits,
            "results": ranked,
            "evidence": grounded_cards,
            "engines_used": [r["engine"] for r in engine_responses if r.get("ok") and r.get("results")],
            "first_evidence_ms": first_evidence_ms if first_evidence_ms is not None else _ms(),
            "total_ms": _ms(),
            "memory_stats": EVIDENCE_MEMORY.stats(),
        },
    }


async def resolve_once(params: dict) -> dict:
    """Non-streaming universal resolver returning the final grounded evidence payload (for REST & MCP)."""
    final_payload: dict = {}
    async for ev in resolve_stream(params):
        if ev.get("event") == "done":
            final_payload = ev["data"]
    return final_payload


def format_sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
