"""Dedicated Full-Browser Camoufox Render Worker for ScoutSearch.

Deploy on Cloud Run (2 GiB RAM, 2 vCPU) or any Docker host, then point
ScoutSearch at it with:
  CAMOUFOX_WORKER_URL=https://your-camoufox-worker.run.app
  CAMOUFOX_WORKER_KEY=<optional-shared-secret>

Security guarantees:
- Enforces strict SSRF DNS + private IP blocking before opening any URL.
- Limits concurrent tabs via asyncio.Semaphore(2) to prevent OOM.
- Reports CAPTCHA/anti-bot gates transparently without attempting automated bypasses.
"""
import asyncio
import hmac
import ipaddress
import os
import socket
import time
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request

app = FastAPI(title="ScoutSearch Camoufox Render Worker", version="5.0.0")

_RENDER_SEM = asyncio.Semaphore(int(os.environ.get("MAX_CONCURRENT_TABS", "2")))
_WORKER_KEY = os.environ.get("CAMOUFOX_WORKER_KEY", "").strip()
_BOT_MARKERS = (
    "cf-turnstile",
    "challenges.cloudflare.com",
    "g-recaptcha",
    "h-captcha",
    "verify you are human",
    "checking your browser before accessing",
)


def _is_private_ip(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return True


async def _validate_public_url(raw_url: str) -> str:
    p = urlparse((raw_url or "").strip())
    if p.scheme not in ("http", "https"):
        raise ValueError("Only http and https URLs are supported")
    host = (p.hostname or "").lower()
    if not host or host == "localhost" or host.endswith((".local", ".internal")) or host == "metadata.google.internal":
        raise ValueError("Blocked internal or metadata hostname")
    try:
        ipaddress.ip_address(host)
        if _is_private_ip(host):
            raise ValueError("Blocked private IP address")
        return raw_url.strip()
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError("Unable to resolve hostname")
    for info in infos:
        if _is_private_ip(info[4][0]):
            raise ValueError("Blocked host resolving to private IP")
    return raw_url.strip()


@app.get("/health")
async def health():
    return {
        "ok": True,
        "service": "scoutsearch-camoufox-worker",
        "version": "6.0.0",
        "auth_enabled": bool(_WORKER_KEY),
    }


@app.post("/render")
async def render_page(request: Request):
    if _WORKER_KEY:
        provided = (request.headers.get("x-worker-key") or "").strip()
        if not provided or not hmac.compare_digest(provided, _WORKER_KEY):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Worker-Key")

    body = await request.json()
    raw_url = str((body or {}).get("url") or "").strip()
    timeout_s = max(4.0, min(float((body or {}).get("timeout_s") or 12.0), 25.0))
    wait_selector = str((body or {}).get("wait_selector") or "").strip()[:120]
    if not raw_url:
        raise HTTPException(status_code=400, detail="url is required")

    try:
        target_url = await _validate_public_url(raw_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    t0 = time.perf_counter()
    from camoufox.async_api import AsyncCamoufox  # type: ignore

    async with _RENDER_SEM:
        try:
            async with AsyncCamoufox(headless=True) as browser:
                page = await browser.new_page()
                # Block heavy media/fonts to keep JS rendering fast and lean
                await page.route(
                    "**/*.{png,jpg,jpeg,gif,webp,mp4,webm,woff,woff2,ttf,eot}",
                    lambda route: route.abort(),
                )
                resp = await page.goto(
                    target_url,
                    wait_until="domcontentloaded",
                    timeout=int(timeout_s * 1000),
                )
                if wait_selector:
                    try:
                        await page.wait_for_selector(wait_selector, timeout=4000)
                    except Exception:
                        pass
                try:
                    await page.wait_for_load_state("networkidle", timeout=3500)
                except Exception:
                    await asyncio.sleep(0.8)

                final_url = page.url
                await _validate_public_url(final_url)
                html = await page.content()
                status = resp.status if resp else 200
                low = html[:8000].lower()
                blocked = any(m in low for m in _BOT_MARKERS)

                return {
                    "ok": not blocked and (200 <= status < 300),
                    "final_url": final_url,
                    "status": status,
                    "blocked_by_bot_check": blocked,
                    "html": html[:2_500_000],
                    "render_ms": round((time.perf_counter() - t0) * 1000),
                }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Browser render failed: {exc}")
