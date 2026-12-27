import asyncio
from collections import OrderedDict
import hashlib
import json
import time
from .firebase_admin_client import get_firestore_db

MAX_MEMORY_ITEMS = 400
_memory_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()

_stats = {
    "memoryHits": 0,
    "persistentHits": 0,
    "misses": 0,
    "writes": 0,
}


def make_cache_key(tool: str, payload: dict) -> str:
    stable = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(f"v10:{tool}:{stable}".encode("utf-8")).hexdigest()
    return f"{tool}_{digest[:48]}"


def _set_memory(key: str, data: dict, expires_at_ms: float) -> None:
    if key in _memory_cache:
        _memory_cache.move_to_end(key)
    _memory_cache[key] = (expires_at_ms, data)
    while len(_memory_cache) > MAX_MEMORY_ITEMS:
        _memory_cache.popitem(last=False)


def _fs_get(key: str) -> dict | None:
    db = get_firestore_db()
    if db is None:
        return None
    snap = db.collection("searchCache").document(key).get()
    if snap.exists:
        return snap.to_dict()
    return None


def _fs_set(key: str, tool: str, serialized: str, expires_at_ms: float, updated_at: str) -> None:
    db = get_firestore_db()
    if db is None:
        return
    db.collection("searchCache").document(key).set(
        {
            "cacheKey": key,
            "tool": tool,
            "payloadJson": serialized,
            "expiresAtMs": int(expires_at_ms),
            "updatedAt": updated_at,
        }
    )


async def get_cached(tool: str, payload: dict, *, use_cache: bool = True, bypass_memory: bool = False) -> tuple[bool, str | None, dict | None]:
    if not use_cache:
        _stats["misses"] += 1
        return False, None, None

    key = make_cache_key(tool, payload)
    now_ms = time.time() * 1000.0

    if not bypass_memory:
        entry = _memory_cache.get(key)
        if entry is not None:
            exp_ms, data = entry
            if exp_ms > now_ms:
                _memory_cache.move_to_end(key)
                _stats["memoryHits"] += 1
                return True, "memory", data
            _memory_cache.pop(key, None)

    try:
        doc = await asyncio.to_thread(_fs_get, key)
        if doc and isinstance(doc.get("expiresAtMs"), (int, float)) and doc["expiresAtMs"] > now_ms and doc.get("payloadJson"):
            parsed = json.loads(doc["payloadJson"])
            _set_memory(key, parsed, float(doc["expiresAtMs"]))
            _stats["persistentHits"] += 1
            return True, "persistent", parsed
    except Exception:
        pass

    _stats["misses"] += 1
    return False, None, None


async def set_cached(tool: str, payload: dict, data: dict, ttl_ms: int = 15 * 60 * 1000) -> None:
    key = make_cache_key(tool, payload)
    expires_at_ms = time.time() * 1000.0 + ttl_ms
    _set_memory(key, data, expires_at_ms)
    _stats["writes"] += 1

    try:
        serialized = json.dumps(data, separators=(",", ":"))
        if len(serialized.encode("utf-8")) < 700_000:
            updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            await asyncio.to_thread(_fs_set, key, tool, serialized, expires_at_ms, updated_at)
    except Exception:
        pass


def get_cache_stats() -> dict:
    total = _stats["memoryHits"] + _stats["persistentHits"] + _stats["misses"]
    hit_rate = round(((_stats["memoryHits"] + _stats["persistentHits"]) / total) * 100.0, 1) if total > 0 else 0.0
    return {
        **_stats,
        "memoryEntries": len(_memory_cache),
        "hitRate": hit_rate,
    }
