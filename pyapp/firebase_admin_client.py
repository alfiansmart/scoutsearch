import json
import os
from pathlib import Path
try:
    import firebase_admin
    from firebase_admin import auth as fb_auth, firestore as fb_firestore
except Exception:
    firebase_admin = None
    fb_auth = None
    fb_firestore = None

_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _ROOT / "firebase-applet-config.json"

_config = {
    "projectId": os.environ.get("GOOGLE_CLOUD_PROJECT", "nifty-phosphene-6vg3r"),
    "firestoreDatabaseId": "scoutsearch-db",
}

if _CONFIG_PATH.exists():
    try:
        _config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass

_initialized = False
_db = None


def init_firebase_admin() -> None:
    global _initialized, _db
    if _initialized:
        return
    _initialized = True
    if firebase_admin is None or fb_firestore is None:
        _db = None
        return
    try:
        if not firebase_admin._apps:
            firebase_admin.initialize_app(options={"projectId": _config["projectId"]})
        _db = fb_firestore.client(database_id=_config.get("firestoreDatabaseId", "scoutsearch-db"))
    except Exception as exc:
        print(f"Firebase Admin init fallback (non-fatal locally): {exc}")
        _db = None


def get_firestore_db():
    if not _initialized:
        init_firebase_admin()
    return _db


def verify_id_token(auth_header: str | None) -> dict | None:
    if not auth_header or not auth_header.startswith("Bearer "):
        return None
    token = auth_header[7:].strip()
    if not token or token.startswith("sk_scout_"):
        return None
    init_firebase_admin()
    try:
        return fb_auth.verify_id_token(token)
    except Exception:
        return None
