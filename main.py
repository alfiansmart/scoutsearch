import asyncio
import hashlib
import os
from pathlib import Path
import secrets
import sys
import time
from datetime import datetime, timezone

# Ensure local ./vendor and workspace root (for _scoutcore.abi3.so) are always on sys.path
_BASE_DIR = Path(__file__).resolve().parent
_VENDOR_DIR = _BASE_DIR / "vendor"
if _VENDOR_DIR.exists() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
try:
    from google.cloud.firestore import Increment
except Exception:
    Increment = None

import _scoutcore
from pyapp.firebase_admin_client import init_firebase_admin, get_firestore_db, verify_id_token
from pyapp.security import close_http_client
from pyapp.cache import get_cache_stats
from pyapp.search import ENGINE_RUNNERS, run_web_search, run_find_similar
from pyapp.extractor import extract_urls
from pyapp.pdf_extractor import pdf_runtime_status
from pyapp.crawler import map_site, crawl_site
from pyapp.research import run_deep_research, stream_deep_research
from pyapp.camoufox_scraper import camoufox_runtime_status, probe_camoufox_worker
from pyapp.navboost import record_domain_feedback, list_domain_signals
from pyapp.docs import run_docs_lookup, get_supported_libraries
from pyapp.benchmark import run_live_benchmark, list_benchmark_runs, run_c_vs_python_benchmark, REFERENCE_COMPARISONS
from pyapp.mcp import handle_mcp_request
from pyapp.circuit import (
    check_rate_limit,
    record_request_telemetry,
    get_telemetry_snapshot,
    reset_engine_circuits,
)
from pyapp.suggest import get_autocomplete_suggestions
from pyapp.batch import run_batch_workflow
from pyapp.social import run_social_workflow
from pyapp.resolve import resolve_once, resolve_stream, format_sse_event, EVIDENCE_MEMORY

_START_TIME = time.time()
_DIST_DIR = _BASE_DIR / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_firebase_admin()
    yield
    await close_http_client()


app = FastAPI(title="ScoutSearch CPython + C Core", version="8.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _rate_limit_and_telemetry(request: Request, call_next):
    path = request.url.path
    is_api = path.startswith("/api/") or path in ("/resolve", "/resolve/stream", "/search", "/research", "/research/stream", "/extract", "/map", "/crawl", "/batch", "/social", "/findSimilar", "/docs")
    if not is_api:
        return await call_next(request)

    # Exempt lightweight read-only status/suggest endpoints from strict rate limit
    exempt = path in ("/api/health", "/api/telemetry", "/api/suggest", "/api/camoufox/status", "/api/benchmarks", "/api/domain-signals")
    remaining = 120
    limit = 120
    if not exempt and request.method != "OPTIONS":
        auth_h = request.headers.get("authorization", "")
        api_key = request.headers.get("x-api-key", "").strip()
        has_key = auth_h.startswith("Bearer sk_scout_") or api_key.startswith("sk_scout_")
        if has_key:
            raw_k = auth_h[7:].strip() if auth_h.startswith("Bearer sk_scout_") else api_key
            cid = "k:" + hashlib.sha256(raw_k.encode("utf-8")).hexdigest()[:16]
        else:
            xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
            cid = "ip:" + (xff or (request.client.host if request.client else "unknown"))
        allowed, remaining, limit = check_rate_limit(cid, has_api_key=has_key)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded ({limit} requests/min). Create a free API key for 300 req/min."},
                headers={"X-RateLimit-Limit": str(limit), "X-RateLimit-Remaining": "0", "Retry-After": "15"},
            )

    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    if path not in ("/api/health", "/api/telemetry"):
        record_request_telemetry(path, elapsed_ms, status=response.status_code)
    response.headers["X-ScoutSearch-Version"] = "8.0.0"
    response.headers["X-ScoutSearch-Time-Ms"] = str(elapsed_ms)
    if not exempt:
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
    return response


async def _track_optional_api_key(request: Request, body: dict | None = None) -> None:
    try:
        auth_h = request.headers.get("authorization", "")
        bearer = auth_h[7:].strip() if auth_h.startswith("Bearer sk_scout_") else ""
        body_key = str((body or {}).get("api_key") or "").strip() if isinstance(body, dict) else ""
        raw_key = bearer or request.headers.get("x-api-key", "").strip() or (body_key if body_key.startswith("sk_scout_") else "")
        if not raw_key.startswith("sk_scout_") or Increment is None:
            return
        key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

        def _bump():
            db = get_firestore_db()
            if db is None:
                return
            snaps = list(db.collection("apiKeys").where("keyHash", "==", key_hash).limit(1).stream())
            if snaps:
                snaps[0].reference.update(
                    {
                        "requestCount": Increment(1),
                        "lastUsedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    }
                )

        await asyncio.to_thread(_bump)
    except Exception:
        pass


@app.get("/api/health")
async def api_health():
    return {
        "ok": True,
        "service": "scoutsearch",
        "version": "8.0.0",
        "python_version": sys.version.split()[0],
        "c_core": _scoutcore.info(),
        "pdf_engine": pdf_runtime_status(),
        "camoufox": camoufox_runtime_status(),
        "evidence_memory": EVIDENCE_MEMORY.stats(),
        "uptime_s": round(time.time() - _START_TIME),
        "cache": get_cache_stats(),
        "engines": list(ENGINE_RUNNERS.keys()),
        "featured_libraries": get_supported_libraries(),
    }


@app.get("/api/suggest")
async def api_suggest(q: str = "", country: str = "auto", limit: int = 8):
    return await get_autocomplete_suggestions(q, country=country, limit=limit)


@app.get("/api/telemetry")
async def api_telemetry():
    return {
        "ok": True,
        "version": "8.0.0",
        "c_core": _scoutcore.info(),
        "evidence_memory": EVIDENCE_MEMORY.stats(),
        "cache": get_cache_stats(),
        **get_telemetry_snapshot(),
    }


@app.post("/api/telemetry/reset-circuits")
async def api_reset_circuits():
    reset_engine_circuits()
    return {"ok": True, "message": "All engine circuit breakers reset"}


@app.get("/api/camoufox/status")
async def api_camoufox_status():
    return camoufox_runtime_status()


@app.post("/api/camoufox/test")
async def api_camoufox_test(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body or {}
    return await probe_camoufox_worker(
        worker_url=str(body.get("worker_url") or ""),
        worker_key=str(body.get("worker_key") or ""),
    )


@app.post("/api/batch")
@app.post("/batch")
async def api_batch(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        return await run_batch_workflow(body or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/social")
@app.post("/social")
async def api_social(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        return await run_social_workflow(body or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/resolve")
@app.post("/resolve")
async def api_resolve(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        return await resolve_once(body or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/resolve/stream")
@app.post("/resolve/stream")
async def api_resolve_stream(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
    except Exception:
        body = {}

    async def _sse_gen():
        try:
            async for ev in resolve_stream(body or {}):
                yield format_sse_event(ev["event"], ev["data"])
        except ValueError as exc:
            yield format_sse_event("error", {"detail": str(exc)})
        except Exception as exc:
            yield format_sse_event("error", {"detail": str(exc)})

    return StreamingResponse(
        _sse_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/search")
@app.post("/search")
async def api_search(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        res = await run_web_search(body or {})
        if res.get("cache_hit"):
            record_request_telemetry("/api/search:cache", int(res.get("response_time_ms") or 0), cache_hit=True)
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/research")
@app.post("/research")
async def api_research(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        return await run_deep_research(body or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/research/stream")
@app.post("/research/stream")
async def api_research_stream(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
    except Exception:
        body = {}
    return StreamingResponse(
        stream_deep_research(body or {}),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/extract")
@app.post("/extract")
async def api_extract(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        body = body or {}
        urls = body.get("urls") or ([body["url"]] if body.get("url") else [])
        return await extract_urls(
            urls,
            max_chars=body.get("max_chars") or body.get("maxChars") or 18000,
            use_cache=body.get("use_cache", True) is not False,
            mode=body.get("mode") or "fast",
            extract_depth=body.get("extract_depth") or "basic",
            schema=body.get("schema") if isinstance(body.get("schema"), dict) else None,
            prompt=str(body.get("prompt") or ""),
            llm_api_key=str(body.get("llm_api_key") or ""),
            llm_provider=str(body.get("llm_provider") or "openai"),
            llm_model=str(body.get("llm_model") or ""),
            llm_base_url=str(body.get("llm_base_url") or ""),
            worker_url=str(body.get("worker_url") or body.get("camoufox_worker_url") or ""),
            worker_key=str(body.get("worker_key") or body.get("camoufox_worker_key") or ""),
            wait_selector=str(body.get("wait_selector") or ""),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/map")
@app.post("/map")
async def api_map(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        body = body or {}
        return await map_site(
            body.get("url") or "",
            instructions=body.get("instructions") or body.get("query") or "",
            max_depth=body.get("max_depth") or body.get("maxDepth") or 2,
            limit=body.get("limit") or 30,
            include_paths=body.get("include_paths") or body.get("select_paths"),
            exclude_paths=body.get("exclude_paths"),
            allow_external=bool(body.get("allow_external", False)),
            include_pdfs=bool(body.get("include_pdfs", False)),
            use_cache=body.get("use_cache", True) is not False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/crawl")
@app.post("/crawl")
async def api_crawl(request: Request):
    try:
        body = await request.json()
        await _track_optional_api_key(request, body)
        return await crawl_site(body or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/similar")
@app.post("/findSimilar")
async def api_similar(request: Request):
    await _track_optional_api_key(request)
    try:
        body = await request.json()
        return await run_find_similar(body or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/docs")
@app.post("/docs")
async def api_docs(request: Request):
    await _track_optional_api_key(request)
    try:
        body = await request.json()
        return await run_docs_lookup(body or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/mcp")
async def api_mcp(request: Request):
    await _track_optional_api_key(request)
    try:
        body = await request.json()
        return await handle_mcp_request(body or {})
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": str(exc)}},
        )


@app.post("/api/benchmark")
async def api_run_benchmark(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    return await run_live_benchmark(body or {})


@app.get("/api/benchmark/c-vs-py")
async def api_c_vs_py_benchmark():
    return await asyncio.to_thread(run_c_vs_python_benchmark)


@app.get("/api/benchmarks")
async def api_list_benchmarks():
    runs = await list_benchmark_runs(15)
    return {"runs": runs, "comparisons": REFERENCE_COMPARISONS}


@app.get("/api/keys")
async def api_list_keys(request: Request):
    decoded = await asyncio.to_thread(verify_id_token, request.headers.get("authorization"))
    if not decoded:
        raise HTTPException(status_code=401, detail="Sign in with Google to view your API keys")
    uid = decoded["uid"]

    def _fetch():
        db = get_firestore_db()
        if db is None:
            return None
        snaps = db.collection("apiKeys").where("ownerId", "==", uid).limit(20).stream()
        items = []
        for s in snaps:
            d = s.to_dict()
            items.append(
                {
                    "id": s.id,
                    "name": d.get("name"),
                    "keyPrefix": d.get("keyPrefix"),
                    "requestCount": d.get("requestCount", 0),
                    "lastUsedAt": d.get("lastUsedAt") or None,
                    "createdAt": d.get("createdAt"),
                }
            )
        items.sort(key=lambda x: x.get("createdAt") or "", reverse=True)
        return items

    keys = await asyncio.to_thread(_fetch)
    if keys is None:
        raise HTTPException(status_code=503, detail="Key store unavailable")
    return {"keys": keys}


@app.post("/api/keys", status_code=201)
async def api_create_key(request: Request):
    decoded = await asyncio.to_thread(verify_id_token, request.headers.get("authorization"))
    if not decoded:
        raise HTTPException(status_code=401, detail="Sign in with Google to create an API key")
    body = await request.json()
    name = str((body or {}).get("name") or "").strip()[:80]
    if not name:
        raise HTTPException(status_code=400, detail="Key name is required")
    uid = decoded["uid"]

    def _create():
        db = get_firestore_db()
        if db is None:
            return None, "Key store unavailable"
        existing = list(db.collection("apiKeys").where("ownerId", "==", uid).stream())
        if len(existing) >= 10:
            return None, "Maximum 10 active API keys per account"
        raw_key = f"sk_scout_{secrets.token_hex(24)}"
        key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        key_prefix = f"{raw_key[:15]}...{raw_key[-4:]}"
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        _, ref = db.collection("apiKeys").add(
            {
                "ownerId": uid,
                "name": name,
                "keyPrefix": key_prefix,
                "keyHash": key_hash,
                "requestCount": 0,
                "lastUsedAt": "",
                "createdAt": created_at,
            }
        )
        return {
            "id": ref.id,
            "name": name,
            "keyPrefix": key_prefix,
            "rawKey": raw_key,
            "requestCount": 0,
            "createdAt": created_at,
        }, None

    created, err = await asyncio.to_thread(_create)
    if err:
        code = 503 if "unavailable" in err else 400
        raise HTTPException(status_code=code, detail=err)
    return created


@app.delete("/api/keys/{key_id}")
async def api_delete_key(key_id: str, request: Request):
    decoded = await asyncio.to_thread(verify_id_token, request.headers.get("authorization"))
    if not decoded:
        raise HTTPException(status_code=401, detail="Sign in with Google to revoke an API key")
    uid = decoded["uid"]

    def _delete():
        db = get_firestore_db()
        if db is None:
            return 503, "Key store unavailable"
        ref = db.collection("apiKeys").document(key_id)
        snap = ref.get()
        if not snap.exists:
            return 404, "API key not found"
        if (snap.to_dict() or {}).get("ownerId") != uid:
            return 403, "Forbidden"
        ref.delete()
        return 200, None

    status, err = await asyncio.to_thread(_delete)
    if err:
        raise HTTPException(status_code=status, detail=err)
    return {"ok": True}


@app.post("/api/feedback")
async def api_feedback(request: Request):
    try:
        body = await request.json()
        domain = (body or {}).get("domain") or ""
        action = (body or {}).get("action") or ""
        sig = await record_domain_feedback(domain, action)
        return {"ok": True, "signal": sig}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/domain-signals")
async def api_domain_signals():
    signals = await list_domain_signals()
    return {"signals": signals}


# Serve built frontend SPA
if (_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="assets")


@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    index_file = _DIST_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file), headers={"Cache-Control": "no-cache, must-revalidate"})
    return {"service": "scoutsearch", "version": "4.0.0", "c_core": _scoutcore.info()}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8080"))
    host = "0.0.0.0" if os.environ.get("K_SERVICE") else "127.0.0.1"
    print(f"ScoutSearch CPython+C listening at http://localhost:{port}")
    uvicorn.run(app, host=host, port=port, http="httptools", loop="uvloop")
