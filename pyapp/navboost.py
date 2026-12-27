"""Personal Mini-Navboost: lightweight domain trust/click/block learning backed by Firestore."""
import asyncio
from datetime import datetime, timezone
import re
import time
from .firebase_admin_client import get_firestore_db

_DOMAIN_KEY_RE = re.compile(r"[^a-z0-9.-]+")

# In-memory mirror synced from Firestore /domainSignals on cold start + updated live
_signals: dict[str, dict] = {}
_loaded_at: float = 0.0
_signals_version: int = 0
_CACHE_TTL_S = 120.0


def get_signals_version() -> str:
    """Return a compact fingerprint of active domain reputation signals for cache keying."""
    return f"{_signals_version}:{len(_signals)}"


def _sanitize_domain(domain: str) -> str:
    d = str(domain or "").strip().lower()
    if d.startswith("www."):
        d = d[4:]
    d = _DOMAIN_KEY_RE.sub("", d)[:120]
    return d


def _compute_authority_delta(rec: dict) -> float:
    if rec.get("blocked"):
        return -1.5
    clicks = int(rec.get("clicks") or 0)
    boosts = int(rec.get("boosts") or 0)
    # Bounded logarithmic click boost + explicit user boost, capped cleanly at +0.35
    click_bonus = min(0.14, clicks * 0.025)
    explicit_bonus = min(0.24, boosts * 0.12)
    return round(min(0.35, click_bonus + explicit_bonus), 3)


def _sync_load_all() -> dict[str, dict]:
    db = get_firestore_db()
    if db is None:
        return {}
    out = {}
    for snap in db.collection("domainSignals").limit(200).stream():
        d = snap.to_dict() or {}
        dom = _sanitize_domain(d.get("domain") or snap.id)
        if dom:
            out[dom] = d
    return out


async def refresh_signals_if_needed() -> None:
    global _loaded_at
    now = time.time()
    if _loaded_at > 0 and (now - _loaded_at) < _CACHE_TTL_S:
        return
    try:
        loaded = await asyncio.to_thread(_sync_load_all)
        _signals.update(loaded)
        _loaded_at = now
    except Exception:
        _loaded_at = now


def get_domain_authority(domain: str) -> float:
    dom = _sanitize_domain(domain)
    if not dom:
        return 0.0
    rec = _signals.get(dom)
    if not rec:
        return 0.0
    return _compute_authority_delta(rec)


def is_domain_blocked(domain: str) -> bool:
    dom = _sanitize_domain(domain)
    rec = _signals.get(dom)
    return bool(rec and rec.get("blocked"))


async def record_domain_feedback(domain: str, action: str) -> dict:
    global _signals_version
    dom = _sanitize_domain(domain)
    if not dom or "." not in dom:
        raise ValueError("Valid domain is required")
    act = str(action or "").strip().lower()
    if act not in ("click", "boost", "block", "reset"):
        raise ValueError("action must be one of: click, boost, block, reset")

    await refresh_signals_if_needed()
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    cur = dict(_signals.get(dom) or {"domain": dom, "clicks": 0, "boosts": 0, "blocked": False})

    if act == "click":
        cur["clicks"] = min(500, int(cur.get("clicks") or 0) + 1)
    elif act == "boost":
        cur["boosts"] = min(20, int(cur.get("boosts") or 0) + 1)
        cur["blocked"] = False
    elif act == "block":
        cur["blocked"] = True
        cur["boosts"] = 0
    elif act == "reset":
        cur = {"domain": dom, "clicks": 0, "boosts": 0, "blocked": False}

    cur["domain"] = dom
    cur["authorityDelta"] = _compute_authority_delta(cur)
    cur["updatedAt"] = now_iso
    if act == "reset":
        _signals.pop(dom, None)
    else:
        _signals[dom] = cur
    _signals_version += 1

    def _persist():
        db = get_firestore_db()
        if db is None:
            return
        ref = db.collection("domainSignals").document(dom)
        if act == "reset":
            ref.delete()
        else:
            ref.set(cur)

    try:
        await asyncio.to_thread(_persist)
    except Exception:
        pass

    return cur


async def list_domain_signals() -> list[dict]:
    await refresh_signals_if_needed()
    items = [v for v in _signals.values() if v.get("blocked") or (v.get("clicks") or 0) > 0 or (v.get("boosts") or 0) > 0]
    items.sort(key=lambda x: (bool(x.get("blocked")), x.get("authorityDelta", 0)), reverse=True)
    return items[:100]
