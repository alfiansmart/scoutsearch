import asyncio
import json
import re
import time
from urllib.parse import quote_plus, urljoin, urlparse

import _scoutcore
from .security import safe_fetch
from .cache import get_cached, set_cached
from .extractor import extract_single_url

LIBRARY_REGISTRY = {
    "nextjs": {"name": "Next.js", "llmsUrl": "https://nextjs.org/docs/llms.txt", "docsUrl": "https://nextjs.org/docs", "repo": "vercel/next.js"},
    "next.js": {"name": "Next.js", "llmsUrl": "https://nextjs.org/docs/llms.txt", "docsUrl": "https://nextjs.org/docs", "repo": "vercel/next.js"},
    "react": {"name": "React", "docsUrl": "https://react.dev/learn", "repo": "facebook/react"},
    "vue": {"name": "Vue.js", "docsUrl": "https://vuejs.org/guide/introduction.html", "repo": "vuejs/core"},
    "svelte": {"name": "Svelte", "llmsUrl": "https://svelte.dev/llms.txt", "docsUrl": "https://svelte.dev/docs", "repo": "sveltejs/svelte"},
    "astro": {"name": "Astro", "llmsUrl": "https://docs.astro.build/llms.txt", "docsUrl": "https://docs.astro.build", "repo": "withastro/astro"},
    "hono": {"name": "Hono", "llmsUrl": "https://hono.dev/llms.txt", "docsUrl": "https://hono.dev/docs/", "repo": "honojs/hono"},
    "fastapi": {"name": "FastAPI", "llmsUrl": "https://fastapi.tiangolo.com/llms.txt", "docsUrl": "https://fastapi.tiangolo.com", "repo": "fastapi/fastapi"},
    "tailwindcss": {"name": "Tailwind CSS", "docsUrl": "https://tailwindcss.com/docs", "repo": "tailwindlabs/tailwindcss"},
    "tailwind": {"name": "Tailwind CSS", "docsUrl": "https://tailwindcss.com/docs", "repo": "tailwindlabs/tailwindcss"},
    "vite": {"name": "Vite", "llmsUrl": "https://vite.dev/llms.txt", "docsUrl": "https://vite.dev/guide/", "repo": "vitejs/vite"},
    "zod": {"name": "Zod", "llmsUrl": "https://zod.dev/llms.txt", "docsUrl": "https://zod.dev", "repo": "colinhacks/zod"},
    "prisma": {"name": "Prisma", "llmsUrl": "https://www.prisma.io/docs/llms.txt", "docsUrl": "https://www.prisma.io/docs", "repo": "prisma/prisma"},
    "drizzle": {"name": "Drizzle ORM", "llmsUrl": "https://orm.drizzle.team/llms.txt", "docsUrl": "https://orm.drizzle.team/docs/overview", "repo": "drizzle-team/drizzle-orm"},
    "express": {"name": "Express", "docsUrl": "https://expressjs.com/en/starter/installing.html", "repo": "expressjs/express"},
    "supabase": {"name": "Supabase", "llmsUrl": "https://supabase.com/llms.txt", "docsUrl": "https://supabase.com/docs", "repo": "supabase/supabase"},
    "stripe": {"name": "Stripe", "llmsUrl": "https://docs.stripe.com/llms.txt", "docsUrl": "https://docs.stripe.com", "repo": "stripe/stripe-node"},
    "cloudflare": {"name": "Cloudflare Docs", "llmsUrl": "https://developers.cloudflare.com/llms.txt", "docsUrl": "https://developers.cloudflare.com", "repo": "cloudflare/workers-sdk"},
    "bun": {"name": "Bun", "llmsUrl": "https://bun.sh/llms.txt", "docsUrl": "https://bun.sh/docs", "repo": "oven-sh/bun"},
    "langchain": {"name": "LangChain", "llmsUrl": "https://python.langchain.com/llms.txt", "docsUrl": "https://python.langchain.com/docs/", "repo": "langchain-ai/langchain"},
    "mcp": {"name": "Model Context Protocol", "llmsUrl": "https://modelcontextprotocol.io/llms.txt", "docsUrl": "https://modelcontextprotocol.io", "repo": "modelcontextprotocol/specification"},
    "vitest": {"name": "Vitest", "llmsUrl": "https://vitest.dev/llms.txt", "docsUrl": "https://vitest.dev/guide/", "repo": "vitest-dev/vitest"},
    "pydantic": {"name": "Pydantic", "llmsUrl": "https://docs.pydantic.dev/latest/llms.txt", "docsUrl": "https://docs.pydantic.dev/latest/", "repo": "pydantic/pydantic"},
    "httpx": {"name": "HTTPX", "docsUrl": "https://www.python-httpx.org/", "repo": "encode/httpx"},
    "anthropic": {"name": "Anthropic API", "llmsUrl": "https://docs.anthropic.com/llms.txt", "docsUrl": "https://docs.anthropic.com", "repo": "anthropics/anthropic-sdk-python"},
    "docker": {"name": "Docker", "llmsUrl": "https://docs.docker.com/llms.txt", "docsUrl": "https://docs.docker.com", "repo": "docker/docs"},
    "duckdb": {"name": "DuckDB", "llmsUrl": "https://duckdb.org/llms.txt", "docsUrl": "https://duckdb.org/docs/", "repo": "duckdb/duckdb"},
}

_GH_REPO_RE = re.compile(r"github\.com/([^/\s#?]+)/([^/\s#?.]+)", re.IGNORECASE)
_LLMS_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+|/[^)\s]+)\)(?:\s*:\s*([^\n]+))?")


def _parse_github_repo(url: str | None) -> str | None:
    if not url:
        return None
    m = _GH_REPO_RE.search(str(url))
    if not m:
        return None
    return f"{m.group(1)}/{re.sub(r'\.git$', '', m.group(2), flags=re.I)}"


async def _resolve_library(raw_lib: str) -> dict:
    key = raw_lib.lower().strip().lstrip("@")
    if key in LIBRARY_REGISTRY:
        return {**LIBRARY_REGISTRY[key], "source": "registry"}

    if re.match(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", raw_lib.strip(), re.I):
        repo = raw_lib.strip()
        return {"name": repo, "repo": repo, "docsUrl": f"https://github.com/{repo}", "source": "github-direct"}

    npm_task = safe_fetch(f"https://registry.npmjs.org/{quote_plus(raw_lib.strip())}", timeout_s=2.5, skip_dns_check=True, use_bot_ua=True)
    pypi_task = safe_fetch(f"https://pypi.org/pypi/{quote_plus(raw_lib.strip())}/json", timeout_s=2.5, skip_dns_check=True, use_bot_ua=True)
    gh_task = safe_fetch(
        f"https://api.github.com/search/repositories?q={quote_plus(raw_lib.strip())}&sort=stars&per_page=1",
        timeout_s=2.8,
        skip_dns_check=True,
        use_bot_ua=True,
        headers={"Accept": "application/vnd.github+json"},
    )
    npm_res, pypi_res, gh_res = await asyncio.gather(npm_task, pypi_task, gh_task, return_exceptions=True)

    if isinstance(npm_res, dict) and npm_res.get("ok"):
        try:
            pkg = json.loads(npm_res["text"])
            repo_raw = pkg.get("repository")
            repo_url = repo_raw if isinstance(repo_raw, str) else (repo_raw or {}).get("url")
            homepage = pkg.get("homepage") or ""
            return {
                "name": pkg.get("name") or raw_lib,
                "version": (pkg.get("dist-tags") or {}).get("latest"),
                "docsUrl": homepage if (homepage and "github.com" not in homepage) else None,
                "repo": _parse_github_repo(repo_url) or _parse_github_repo(homepage),
                "readme": pkg.get("readme") if isinstance(pkg.get("readme"), str) and len(pkg["readme"]) > 200 else None,
                "source": "npm",
            }
        except Exception:
            pass

    if isinstance(pypi_res, dict) and pypi_res.get("ok"):
        try:
            info = json.loads(pypi_res["text"]).get("info", {})
            urls = info.get("project_urls") or {}
            docs_url = urls.get("Documentation") or urls.get("Docs") or info.get("docs_url") or info.get("home_page")
            repo = _parse_github_repo(
                urls.get("Source") or urls.get("Repository") or urls.get("GitHub") or urls.get("Homepage") or info.get("home_page")
            )
            return {
                "name": info.get("name") or raw_lib,
                "version": info.get("version"),
                "docsUrl": docs_url if (docs_url and "github.com" not in docs_url) else None,
                "repo": repo,
                "readme": info.get("description") if isinstance(info.get("description"), str) and len(info["description"]) > 200 else None,
                "source": "pypi",
            }
        except Exception:
            pass

    if isinstance(gh_res, dict) and gh_res.get("ok"):
        try:
            items = json.loads(gh_res["text"]).get("items") or []
            if items:
                top = items[0]
                hp = top.get("homepage") or ""
                return {
                    "name": top.get("name") or raw_lib,
                    "docsUrl": hp if hp.startswith("http") else None,
                    "repo": top.get("full_name"),
                    "source": "github",
                }
        except Exception:
            pass

    return {"name": raw_lib, "docsUrl": None, "repo": None, "source": "fallback"}


async def _fetch_github_readme(repo: str | None) -> dict | None:
    if not repo:
        return None
    for branch in ("main", "master", "HEAD"):
        for fname in ("README.md", "readme.md"):
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/{fname}"
            try:
                res = await safe_fetch(url, timeout_s=3.0, skip_dns_check=True, use_bot_ua=True, max_bytes=1_500_000)
                if res["ok"] and len(res["text"]) > 150:
                    return {"url": f"https://github.com/{repo}#readme", "content": res["text"]}
            except Exception:
                continue
    return None


async def run_docs_lookup(params: dict) -> dict:
    t0 = time.perf_counter()
    library = str(params.get("library") or "").strip()
    if not library:
        raise ValueError("Library name is required (e.g. nextjs, fastapi, hono, zod)")

    query = str(params.get("query") or "getting started quickstart examples api").strip()
    max_tokens = max(400, min(int(params.get("max_tokens") or params.get("tokens") or 3500), 12000))
    mode = "code" if str(params.get("mode") or "info").lower().strip() == "code" else "info"
    lang_filter = str(params.get("lang") or params.get("language") or "").strip().lower()[:24]
    use_cache = params.get("use_cache", True) is not False
    bypass_memory = bool(params.get("bypass_memory", False))

    cache_payload = {
        "library": library.lower(),
        "query": query.lower(),
        "maxTokens": max_tokens,
        "mode": mode,
        "lang": lang_filter,
    }
    hit, tier, cached_data = await get_cached(
        "docs", cache_payload, use_cache=use_cache, bypass_memory=bypass_memory
    )
    if hit and cached_data:
        return {
            **cached_data,
            "cache_hit": True,
            "cache_tier": tier,
            "response_time_ms": round((time.perf_counter() - t0) * 1000),
        }

    meta = await _resolve_library(library)
    fetched_sources = []
    doc_blobs: list[tuple[str, str]] = []

    llms_candidates = []
    if meta.get("llmsUrl"):
        llms_candidates.append(meta["llmsUrl"])
    if meta.get("docsUrl"):
        try:
            p = urlparse(meta["docsUrl"])
            cand = f"{p.scheme}://{p.netloc}/llms.txt"
            if cand not in llms_candidates:
                llms_candidates.append(cand)
        except Exception:
            pass

    llms_used = False
    for llms_url in llms_candidates[:2]:
        try:
            res = await safe_fetch(llms_url, timeout_s=3.2, max_bytes=2_000_000, use_bot_ua=True)
            txt = res["text"].strip()
            if res["ok"] and len(txt) > 200 and not txt.startswith(("<!DOCTYPE", "<html")):
                llms_used = True
                fetched_sources.append({"type": "llms.txt", "url": res["url"]})
                links = [
                    {"title": m.group(1).strip(), "url": urljoin(res["url"], m.group(2)), "desc": (m.group(3) or "").strip()}
                    for m in _LLMS_LINK_RE.finditer(txt)
                ]
                if len(links) >= 4:
                    q_terms = _scoutcore.tokenize(query)
                    scored_links = []
                    for l in links:
                        hay = f"{l['title']} {l['desc']} {l['url']}".lower()
                        score = sum(1 for t in q_terms if t in hay) + (0.3 if l["url"].endswith((".md", ".mdx", ".txt")) else 0.0)
                        scored_links.append((score, l))
                    scored_links.sort(key=lambda x: x[0], reverse=True)
                    top_links = [l for _, l in scored_links[:3]]
                    pages = await asyncio.gather(
                        *(extract_single_url(l["url"], max_chars=14000, timeout_s=4.0, use_cache=use_cache) for l in top_links)
                    )
                    for p, l in zip(pages, top_links):
                        if p.get("ok") and p.get("markdown") and p.get("word_count", 0) > 30:
                            fetched_sources.append({"type": "llms-doc", "url": p["final_url"], "title": l["title"]})
                            doc_blobs.append((p["final_url"], p["markdown"]))
                if not doc_blobs:
                    doc_blobs.append((res["url"], txt[:30000]))
                break
        except Exception:
            continue

    if len(doc_blobs) < 2:
        if meta.get("readme"):
            src_url = meta.get("docsUrl") or f"https://github.com/{meta.get('repo', '')}"
            fetched_sources.append({"type": f"{meta['source']}-readme", "url": src_url})
            doc_blobs.append((src_url, meta["readme"]))
        elif meta.get("repo"):
            gh = await _fetch_github_readme(meta["repo"])
            if gh:
                fetched_sources.append({"type": "github-readme", "url": gh["url"]})
                doc_blobs.append((gh["url"], gh["content"]))

    if not doc_blobs and meta.get("docsUrl"):
        ext = await extract_single_url(meta["docsUrl"], max_chars=14000, timeout_s=4.5, use_cache=use_cache)
        if ext.get("ok") and ext.get("markdown"):
            fetched_sources.append({"type": "official-docs", "url": ext["final_url"]})
            doc_blobs.append((ext["final_url"], ext["markdown"]))

    # Native C99 MDX/JSX cleaner + Context7-style atomic code snippet extractor (mode="code") or chunker (mode="info")
    t_chunk = time.perf_counter()
    selected_chunks: list[dict] = []
    snippets: list[dict] = []

    if mode == "code":
        raw_snips: list[dict] = []
        seen_codes: set[str] = set()
        for src_url, blob in doc_blobs:
            extracted_snips = _scoutcore.extract_code_snippets(blob, query, max_tokens, 10, lang_filter)
            for sp in extracted_snips:
                sig = sp["code"].strip()
                if sig in seen_codes:
                    continue
                seen_codes.add(sig)
                sp["source_url"] = src_url
                raw_snips.append(sp)
        raw_snips.sort(key=lambda item: item["score"], reverse=True)
        used_tok = 0
        for sp in raw_snips:
            if len(snippets) >= 10:
                break
            if used_tok + sp["est_tokens"] > max_tokens and snippets:
                continue
            snippets.append(sp)
            used_tok += sp["est_tokens"]
            selected_chunks.append(
                {
                    "heading": sp["heading"],
                    "description": sp["description"],
                    "language": sp["language"],
                    "code": sp["code"],
                    "content": sp["markdown"],
                    "code_blocks": 1,
                    "est_tokens": sp["est_tokens"],
                    "relevance_score": sp["score"],
                    "source_url": sp["source_url"],
                }
            )
        # Graceful fallback to cleaned info chunks if a page had zero fenced code blocks
        if not selected_chunks and doc_blobs:
            cleaned_all = "\n\n".join(_scoutcore.clean_mdx(blob) for _, blob in doc_blobs)
            default_src = doc_blobs[0][0]
            selected_chunks = _scoutcore.chunk_and_rank_docs(cleaned_all, query, max_tokens, 10)
            for ch in selected_chunks:
                ch["source_url"] = default_src
    else:
        all_chunks: list[dict] = []
        for src_url, blob in doc_blobs:
            cleaned_md = _scoutcore.clean_mdx(blob)
            if not cleaned_md:
                continue
            for ch in _scoutcore.chunk_and_rank_docs(cleaned_md, query, max_tokens, 8):
                ch["source_url"] = src_url
                all_chunks.append(ch)
        all_chunks.sort(key=lambda item: item["relevance_score"], reverse=True)
        used_tok = 0
        for ch in all_chunks:
            if len(selected_chunks) >= 10:
                break
            if used_tok + ch["est_tokens"] > max_tokens and selected_chunks:
                continue
            selected_chunks.append(ch)
            used_tok += ch["est_tokens"]

    c_chunk_ms = round((time.perf_counter() - t_chunk) * 1000, 3)

    used_tokens = sum(c["est_tokens"] for c in selected_chunks)
    total_code = sum(c["code_blocks"] for c in selected_chunks)
    if mode == "code" and snippets:
        context_md = "\n\n---\n\n".join(
            f"{sp['markdown']}\n\n_Source: {sp['source_url'] or meta.get('docsUrl') or 'official docs'}_"
            for sp in snippets
        )
    else:
        context_md = "\n\n---\n\n".join(
            f"### {c['heading']}\n_Source: {c['source_url'] or meta.get('docsUrl') or 'official docs'}_\n\n{c['content']}"
            for c in selected_chunks
        )

    payload = {
        "library": meta.get("name") or library,
        "requested_library": library,
        "version": meta.get("version"),
        "query": query,
        "mode": mode,
        "lang": lang_filter or None,
        "mdx_cleaned": True,
        "resolved_via": meta.get("source"),
        "llms_txt_used": llms_used,
        "repo": meta.get("repo"),
        "docs_url": meta.get("docsUrl") or (f"https://github.com/{meta['repo']}" if meta.get("repo") else None),
        "sources": fetched_sources,
        "snippets": snippets if mode == "code" else [],
        "chunks": selected_chunks,
        "chunk_count": len(selected_chunks),
        "total_code_blocks": total_code,
        "estimated_tokens": used_tokens,
        "max_tokens": max_tokens,
        "context_markdown": context_md,
        "c_chunk_ms": c_chunk_ms,
        "cache_hit": False,
        "cache_tier": None,
        "response_time_ms": round((time.perf_counter() - t0) * 1000),
    }

    if use_cache and selected_chunks:
        await set_cached("docs", cache_payload, payload, ttl_ms=30 * 60 * 1000)
    return payload


def get_supported_libraries() -> list[str]:
    return [
        "duckdb", "hono", "fastapi", "nextjs", "zod", "pydantic", "svelte", "astro",
        "vite", "mcp", "prisma", "drizzle", "supabase", "stripe", "bun", "vitest",
    ]
