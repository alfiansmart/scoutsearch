"""Adaptive Engine Circuit Breaker, API Telemetry Tracker & Token-Bucket Rate Limiter (v7.0).

Keeps ScoutSearch cold latency fast by automatically backing off rate-limited (429) or
repeatedly failing upstream engines for a short cooldown, while surfacing live p50/p95
latency, cache hit ratio, and per-engine uptime via /api/telemetry.
"""
from collections import deque
import threading
import time

_LOCK = threading.Lock()
_START_MONO = time.monotonic()

# Per-engine rolling health state
_ENGINES: dict[str, dict] = {}

# Global endpoint request telemetry (last 200 requests)
_REQ_LATENCIES: deque[int] = deque(maxlen=200)
_ENDPOINT_STATS: dict[str, dict] = {}
_TOTAL_REQUESTS = 0
_TOTAL_CACHE_HITS = 0

# Token-bucket rate limiter (in-memory per IP / key hash)
_BUCKETS: dict[str, tuple[float, float]] = {}  # client_id -> (tokens, last_ts)


def _pct(vals: list[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return int(s[idx])


def _get_eng(name: str) -> dict:
    st = _ENGINES.get(name)
    if st is None:
        st = {
            "calls": 0,
            "ok_calls": 0,
            "empty_calls": 0,
            "rate_limited": 0,
            "consecutive_failures": 0,
            "consecutive_429": 0,
            "open_until": 0.0,
            "last_error": None,
            "latencies": deque(maxlen=40),
            "last_called": 0.0,
        }
        _ENGINES[name] = st
    return st


def should_skip_engine(engine: str) -> tuple[bool, str | None]:
    """Return (True, reason) if engine's circuit breaker is open; auto-recovers after cooldown."""
    now = time.monotonic()
    with _LOCK:
        st = _ENGINES.get(engine)
        if not st:
            return (False, None)
        if st["open_until"] > now:
            rem = int(round(st["open_until"] - now))
            return (True, f"circuit-open ({rem}s cooldown)")
        # Cooldown expired -> allow half-open probe
        return (False, None)


def record_engine_outcome(
    engine: str,
    *,
    ok: bool,
    latency_ms: int,
    count: int = 0,
    error: str | None = None,
) -> None:
    now = time.monotonic()
    err_low = (error or "").lower()
    is_rate_limit = ("429" in err_low) or ("rate" in err_low) or ("captcha" in err_low) or ("403" in err_low)
    is_benign_empty = (not is_rate_limit) and count == 0 and any(
        k in err_low for k in ("no results", "no videos", "no public", "no match")
    )

    with _LOCK:
        st = _get_eng(engine)
        st["calls"] += 1
        st["last_called"] = now
        if latency_ms > 0:
            st["latencies"].append(int(latency_ms))

        if ok and count > 0:
            st["ok_calls"] += 1
            st["consecutive_failures"] = 0
            st["consecutive_429"] = 0
            st["open_until"] = 0.0
            st["last_error"] = None
        elif (ok and count == 0) or is_benign_empty:
            st["ok_calls"] += 1
            st["empty_calls"] += 1
            st["consecutive_failures"] = 0
            st["consecutive_429"] = 0
        else:
            st["consecutive_failures"] += 1
            st["last_error"] = (error or "failed")[:120]
            if is_rate_limit:
                st["rate_limited"] += 1
                st["consecutive_429"] += 1
            else:
                st["consecutive_429"] = 0

            # Open circuit after 2 consecutive rate-limits OR 3 consecutive hard failures
            if st["consecutive_429"] >= 2:
                st["open_until"] = now + 120.0
            elif st["consecutive_failures"] >= 3:
                st["open_until"] = now + 75.0


def reset_engine_circuits() -> None:
    with _LOCK:
        for st in _ENGINES.values():
            st["open_until"] = 0.0
            st["consecutive_failures"] = 0
            st["consecutive_429"] = 0


def record_request_telemetry(
    endpoint: str,
    latency_ms: int,
    *,
    cache_hit: bool = False,
    status: int = 200,
) -> None:
    global _TOTAL_REQUESTS, _TOTAL_CACHE_HITS
    with _LOCK:
        _TOTAL_REQUESTS += 1
        if cache_hit:
            _TOTAL_CACHE_HITS += 1
        _REQ_LATENCIES.append(max(0, int(latency_ms)))
        ep = _ENDPOINT_STATS.get(endpoint)
        if ep is None:
            ep = {"calls": 0, "errors": 0, "cache_hits": 0, "latencies": deque(maxlen=80)}
            _ENDPOINT_STATS[endpoint] = ep
        ep["calls"] += 1
        if status >= 400:
            ep["errors"] += 1
        if cache_hit:
            ep["cache_hits"] += 1
        ep["latencies"].append(max(0, int(latency_ms)))


def check_rate_limit(client_id: str, *, has_api_key: bool = False) -> tuple[bool, int, int]:
    """Token-bucket rate limiter: 120 req/min public IP, 300 req/min with API key."""
    limit = 300 if has_api_key else 120
    refill_per_sec = limit / 60.0
    now = time.monotonic()

    with _LOCK:
        # Periodic light cleanup so bucket map stays bounded
        if len(_BUCKETS) > 1500:
            stale = [k for k, (_, ts) in _BUCKETS.items() if now - ts > 180.0]
            for k in stale[:800]:
                _BUCKETS.pop(k, None)

        tokens, last_ts = _BUCKETS.get(client_id, (float(limit), now))
        elapsed = max(0.0, now - last_ts)
        tokens = min(float(limit), tokens + elapsed * refill_per_sec)
        if tokens >= 1.0:
            tokens -= 1.0
            _BUCKETS[client_id] = (tokens, now)
            return (True, int(tokens), limit)
        _BUCKETS[client_id] = (tokens, now)
        return (False, 0, limit)


def get_telemetry_snapshot() -> dict:
    now = time.monotonic()
    with _LOCK:
        lat_list = list(_REQ_LATENCIES)
        eng_rows = []
        open_circuits = 0
        for name, st in _ENGINES.items():
            calls = st["calls"]
            l_list = list(st["latencies"])
            is_open = st["open_until"] > now
            if is_open:
                open_circuits += 1
            eng_rows.append({
                "engine": name,
                "calls": calls,
                "success_rate": round((st["ok_calls"] / calls) * 100.0, 1) if calls else 100.0,
                "p50_ms": _pct(l_list, 50),
                "p95_ms": _pct(l_list, 95),
                "rate_limited": st["rate_limited"],
                "circuit_state": "open" if is_open else "closed",
                "cooldown_s": max(0, int(round(st["open_until"] - now))) if is_open else 0,
                "last_error": st["last_error"],
            })
        eng_rows.sort(key=lambda r: (-r["calls"], r["p50_ms"]))

        ep_rows = []
        for ep_name, ep in _ENDPOINT_STATS.items():
            el = list(ep["latencies"])
            ep_rows.append({
                "endpoint": ep_name,
                "calls": ep["calls"],
                "errors": ep["errors"],
                "cache_hit_rate": round((ep["cache_hits"] / ep["calls"]) * 100.0, 1) if ep["calls"] else 0.0,
                "p50_ms": _pct(el, 50),
                "p95_ms": _pct(el, 95),
            })
        ep_rows.sort(key=lambda r: -r["calls"])

        return {
            "uptime_s": round(now - _START_MONO),
            "total_requests": _TOTAL_REQUESTS,
            "cache_hit_rate": round((_TOTAL_CACHE_HITS / _TOTAL_REQUESTS) * 100.0, 1) if _TOTAL_REQUESTS else 0.0,
            "p50_ms": _pct(lat_list, 50),
            "p95_ms": _pct(lat_list, 95),
            "open_circuits": open_circuits,
            "engines_tracked": len(eng_rows),
            "engines": eng_rows,
            "endpoints": ep_rows,
        }
