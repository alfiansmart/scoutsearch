import asyncio
import http.cookiejar
import ipaddress
import socket
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode, urljoin
import httpx

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

BOT_UA = (
    "ScoutSearch/3.0 (https://scoutsearch-738759235527.asia-southeast1.run.app; "
    "open-ai-search-engine) python-httpx/0.28"
)

DROP_QUERY_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "ref", "fbclid", "gclid", "mc_cid", "mc_eid", "yclid", "spm",
}


class _NoCookiePolicy(http.cookiejar.DefaultCookiePolicy):
    """Stateless cookie policy: prevents cross-query cookie/locale leakage on shared HTTP pools."""

    def set_ok(self, cookie, request) -> bool:
        return False

    def return_ok(self, cookie, request) -> bool:
        return False


_shared_client: httpx.AsyncClient | None = None
_shared_http1_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    global _shared_client
    if _shared_client is None or _shared_client.is_closed:
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=40, keepalive_expiry=30.0)
        stateless_jar = http.cookiejar.CookieJar(policy=_NoCookiePolicy())
        _shared_client = httpx.AsyncClient(
            http2=True,
            cookies=stateless_jar,
            limits=limits,
            follow_redirects=False,
            timeout=httpx.Timeout(8.0, connect=3.5),
            headers={"Accept-Language": "en-US,en;q=0.9,id;q=0.8"},
        )
    return _shared_client


def get_http1_client() -> httpx.AsyncClient:
    """HTTP/1.1 pooled client for hosts (such as Yahoo Search) that drop httpx HTTP/2 streams."""
    global _shared_http1_client
    if _shared_http1_client is None or _shared_http1_client.is_closed:
        limits = httpx.Limits(max_connections=60, max_keepalive_connections=20, keepalive_expiry=20.0)
        stateless_jar = http.cookiejar.CookieJar(policy=_NoCookiePolicy())
        _shared_http1_client = httpx.AsyncClient(
            http2=False,
            cookies=stateless_jar,
            limits=limits,
            follow_redirects=False,
            timeout=httpx.Timeout(8.0, connect=3.5),
            headers={"Accept-Language": "en-US,en;q=0.9,id;q=0.8"},
        )
    return _shared_http1_client


async def close_http_client() -> None:
    global _shared_client, _shared_http1_client
    if _shared_client is not None and not _shared_client.is_closed:
        await _shared_client.aclose()
        _shared_client = None
    if _shared_http1_client is not None and not _shared_http1_client.is_closed:
        await _shared_http1_client.aclose()
        _shared_http1_client = None


def is_private_ip(addr: str) -> bool:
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


async def validate_public_url(raw_url: str) -> str:
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http and https URLs are supported")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("URL missing hostname")
    if (
        host == "localhost"
        or host.endswith(".local")
        or host.endswith(".internal")
        or host == "metadata.google.internal"
    ):
        raise ValueError("Blocked internal or metadata hostname")

    # Direct IP check
    try:
        ipaddress.ip_address(host)
        if is_private_ip(host):
            raise ValueError("Blocked private or reserved IP address")
        return raw_url
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve hostname: {exc}") from exc

    if not infos:
        raise ValueError("Unable to resolve hostname")
    for info in infos:
        ip_str = info[4][0]
        if is_private_ip(ip_str):
            raise ValueError("Blocked host resolving to private or reserved IP")
    return raw_url


async def safe_fetch(
    raw_url: str,
    *,
    timeout_s: float = 6.0,
    max_bytes: int = 2_500_000,
    max_redirects: int = 5,
    headers: dict | None = None,
    skip_dns_check: bool = False,
    use_bot_ua: bool = False,
    return_bytes: bool = False,
    http1: bool = False,
) -> dict:
    client = get_http1_client() if http1 else get_http_client()
    current_url = raw_url
    req_headers = {
        "User-Agent": BOT_UA if use_bot_ua else BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf;q=0.9,application/json;q=0.8,*/*;q=0.7",
    }
    if headers:
        req_headers.update(headers)

    for _ in range(max_redirects + 1):
        if not skip_dns_check:
            await validate_public_url(current_url)
        else:
            p = urlparse(current_url)
            if p.scheme not in ("http", "https"):
                raise ValueError("Invalid protocol")

        async with client.stream("GET", current_url, headers=req_headers, timeout=timeout_s) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    break
                current_url = urljoin(current_url, loc)
                continue

            ct_lower = (resp.headers.get("content-type") or "").lower()
            is_pdf_ct = "application/pdf" in ct_lower or "application/x-pdf" in ct_lower
            eff_max = max(max_bytes, 12_000_000) if (return_bytes and is_pdf_ct) else max_bytes

            cl = resp.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > eff_max:
                raise ValueError(f"Response exceeds size limit ({eff_max // 1024} KB)")

            chunks = []
            received = 0
            async for chunk in resp.aiter_bytes():
                received += len(chunk)
                if received > eff_max:
                    chunks.append(chunk[: max(0, eff_max - (received - len(chunk)))])
                    break
                chunks.append(chunk)

            raw_bytes = b"".join(chunks)
            is_pdf_magic = raw_bytes[:5] == b"%PDF-"
            if return_bytes and (is_pdf_ct or is_pdf_magic):
                return {
                    "ok": 200 <= resp.status_code < 300,
                    "status": resp.status_code,
                    "url": str(resp.url),
                    "content_type": resp.headers.get("content-type", ""),
                    "text": "",
                    "bytes": raw_bytes,
                    "is_pdf": True,
                }

            encoding = resp.encoding or "utf-8"
            try:
                text = raw_bytes.decode(encoding, errors="replace")
            except LookupError:
                text = raw_bytes.decode("utf-8", errors="replace")

            out = {
                "ok": 200 <= resp.status_code < 300,
                "status": resp.status_code,
                "url": str(resp.url),
                "content_type": resp.headers.get("content-type", ""),
                "text": text,
                "is_pdf": False,
            }
            if return_bytes:
                out["bytes"] = raw_bytes
            return out

    raise ValueError("Too many redirects")


def normalize_url(raw_url: str) -> str:
    try:
        p = urlparse(raw_url.strip())
        if p.scheme not in ("http", "https") or not p.netloc:
            return raw_url.strip()
        q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k.lower() not in DROP_QUERY_PARAMS]
        path = p.path[:-1] if len(p.path) > 1 and p.path.endswith("/") else p.path
        return urlunparse((p.scheme.lower(), p.netloc.lower(), path, "", urlencode(q), ""))
    except Exception:
        return raw_url.strip()


def extract_domain(raw_url: str) -> str:
    try:
        host = (urlparse(raw_url).hostname or "").lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""
