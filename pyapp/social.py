"""Zero-Cost Public TikTok & Instagram Extractor and Discovery Module (v7.1).

Uses ONLY public, non-authenticated endpoints and respects all login walls and
anti-bot gates (never bypasses CAPTCHAs, cookies, or private account restrictions):

- **TikTok** (`tiktok.com`, `m.tiktok.com`, `vm.tiktok.com`, `vt.tiktok.com`):
  1. Parses public SSR `<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__">` JSON for
     videos, photo carousels, and public profiles (caption, views, likes, comments,
     shares, saves, author, bio, followers, music, hashtags, cover image, embed player).
  2. Enriches / falls back via TikTok's official free public oEmbed endpoint
     (`https://www.tiktok.com/oembed?url=...`, zero API key required).

- **Instagram** (`instagram.com`, `instagr.am`):
  1. For public posts & reels (`/p/<sc>/`, `/reel/<sc>/`, `/tv/<sc>/`), fetches
     Instagram's public `/embed/captioned/` widget + public permalink HTML with
     standard navigation headers to extract author, verified status, follower/post
     counts, like count, clean caption (login chrome stripped), hashtags, mentions,
     HD `og:image`, and embed URL.
  2. For public profiles (`/<username>/`), parses public SSR OpenGraph metadata when
     served, or gracefully respects `/accounts/login/` redirects via clearly labeled
     public search-index metadata (`instagram-public-index`).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import html as html_lib
import json
import re
import time
from urllib.parse import quote_plus, urlparse

import httpx
import _scoutcore
from .security import safe_fetch, normalize_url, extract_domain, validate_public_url, BROWSER_UA, BOT_UA
from .structured import _normalize_schema_properties, _coerce_value

_MOBILE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_6 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.6 Mobile/15E148 Safari/604.1"
)
_NAV_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
}
_SOCIAL_SPAM_SNIPPET_RE = re.compile(
    r"(?:download\s+tiktok|tiktok\s+downloader|without\s+watermark|snaptik|ssstik|tikmate|savefrom|musicallydown)",
    re.I,
)

_TT_HOSTS = {"tiktok.com", "www.tiktok.com", "m.tiktok.com", "vm.tiktok.com", "vt.tiktok.com"}
_IG_HOSTS = {"instagram.com", "www.instagram.com", "m.instagram.com", "instagr.am", "www.instagr.am"}
_IG_RESERVED_PATHS = {
    "", "accounts", "explore", "about", "legal", "developer", "developers",
    "direct", "stories", "reels", "p", "reel", "tv", "api", "graphql",
    "challenge", "session", "oauth", "privacy", "terms", "directory",
}

_TT_REHYD_RE = re.compile(
    r'<script[^>]+id=["\']__UNIVERSAL_DATA_FOR_REHYDRATION__["\'][^>]*>(.*?)</script>',
    re.I | re.S,
)
_TITLE_TAG_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_META_PROP_1_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\']([^"\']+)["\'][^>]+content=["\']([^"\']*)["\']',
    re.I,
)
_META_PROP_2_RE = re.compile(
    r'<meta[^>]+content=["\']([^"\']*)["\'][^>]+(?:property|name)=["\']([^"\']+)["\']',
    re.I,
)
_HASHTAG_RE = re.compile(r"(?:^|[\s(])#([A-Za-z0-9_\u00C0-\u024F\u0600-\u06FF]{2,48})")
_MENTION_RE = re.compile(r"(?:^|[\s(])@([A-Za-z0-9_.]{2,32})")
_IG_POST_PATH_RE = re.compile(r"^/(p|reel|reels|tv)/([A-Za-z0-9_-]{5,32})(?:/|$)", re.I)
_TT_VIDEO_PATH_RE = re.compile(r"^/@([^/]+)/(video|photo)/(\d{8,24})(?:/|$)", re.I)
_TT_BARE_VIDEO_PATH_RE = re.compile(r"^/(video|photo)/(\d{8,24})(?:/|$)", re.I)
_TT_PROFILE_PATH_RE = re.compile(r"^/@([A-Za-z0-9_.]{2,32})(?:/|$)", re.I)
_COMPACT_NUM_RE = re.compile(r"^([\d.,]+)\s*([KkMmBb])?$")

# Instagram UI banner noise patterns to strip from extracted body text
_IG_NOISE_LINES = {
    "log in", "sign up", "follow", "view profile", "view more on instagram",
    "likecommentsharesave", "original audio", "no comments yet.",
    "start the conversation.", "log in to like or comment.",
    "add a comment...", "add a comment...instagram", "playwatch on instagram",
    "watch on instagram", "view all comments", "more", "•", "·",
}


def detect_social_platform(url: str) -> str | None:
    """Return 'tiktok', 'instagram', or None for a given URL."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return None
    if host in _TT_HOSTS or host.endswith(".tiktok.com"):
        return "tiktok"
    if host in _IG_HOSTS or host.endswith(".instagram.com"):
        return "instagram"
    return None


def _parse_compact_count(raw) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return int(raw)
    s = str(raw).strip()
    if not s:
        return None
    m = _COMPACT_NUM_RE.match(s)
    if not m:
        digits = re.sub(r"[^\d]", "", s)
        return int(digits) if digits else None
    num_str, suffix = m.group(1), (m.group(2) or "").upper()
    try:
        if suffix:
            val = float(num_str.replace(",", ""))
        else:
            val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    mult = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}.get(suffix, 1)
    return int(round(val * mult))


def _fmt_count(n: int | None) -> str:
    if n is None:
        return "—"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,}"


def _extract_hashtags_mentions(text: str) -> tuple[list[str], list[str]]:
    tags = list(dict.fromkeys(m.group(1) for m in _HASHTAG_RE.finditer(text or "")))[:20]
    mentions = list(dict.fromkeys(m.group(1) for m in _MENTION_RE.finditer(text or "")))[:15]
    return tags, mentions


def _extract_meta_tags(html_text: str) -> dict[str, str]:
    head = html_text[:65000]
    out: dict[str, str] = {}
    tm = _TITLE_TAG_RE.search(head)
    if tm:
        out["title"] = html_lib.unescape(re.sub(r"\s+", " ", tm.group(1))).strip()
    for k, v in _META_PROP_1_RE.findall(head):
        kl = k.lower().strip()
        if kl not in out and v.strip():
            out[kl] = html_lib.unescape(v.strip())
    for v, k in _META_PROP_2_RE.findall(head):
        kl = k.lower().strip()
        if kl not in out and v.strip():
            out[kl] = html_lib.unescape(v.strip())
    return out


def _clean_ig_caption_lines(raw_text: str, author_handle: str = "") -> str:
    """Strip Instagram web UI boilerplate (Log In / Sign Up / Follow) leaving clean post caption."""
    lines = [ln.strip() for ln in (raw_text or "").replace("\r\n", "\n").split("\n")]
    cleaned: list[str] = []
    handle_low = (author_handle or "").lower().lstrip("@")
    for ln in lines:
        if not ln:
            continue
        ln = re.sub(r"\s*Add a comment\.\.\.(?:Instagram)?\s*$", "", ln, flags=re.I).strip()
        if not ln:
            continue
        low = ln.lower()
        if low in _IG_NOISE_LINES:
            continue
        if low.startswith((
            "never miss a post from ",
            "sign up for instagram",
            "by continuing, you agree to instagram",
            "log in to like",
            "see instagram photos and videos",
            "view all ",
            "playwatch on instagram",
            "add a comment...",
        )):
            continue
        if re.match(r"^\d[\d,.]*[kmb]?\s+(?:followers|posts|likes)$", low):
            continue
        if re.match(r"^\d[\d,.]*\s+posts\s*[·•]\s*\d", low):
            continue
        if re.match(r"^\d+[wdhms]$", low):
            continue
        if handle_low and low in (handle_low, f"{handle_low}verified", f"@{handle_low}"):
            continue
        cleaned.append(ln)
    # Deduplicate consecutive identical lines
    deduped: list[str] = []
    for ln in cleaned:
        if not deduped or deduped[-1] != ln:
            deduped.append(ln)
    return "\n\n".join(deduped).strip()


def _parse_ig_embed_text(embed_html: str) -> dict:
    """Extract clean structured fields from Instagram's public /embed/captioned/ HTML."""
    out: dict = {}
    if not embed_html:
        return out
    ext = _scoutcore.extract_html(embed_html, 12000)
    md = ext.get("markdown") or ""
    lines = [ln.strip() for ln in md.split("\n") if ln.strip()]

    # Detect author & verified badge ("natgeoVerified" or first line before "followers")
    for ln in lines[:8]:
        m_ver = re.match(r"^([A-Za-z0-9_.]{2,32})Verified$", ln)
        if m_ver:
            out["author_handle"] = m_ver.group(1)
            out["verified"] = True
            break
    if "author_handle" not in out:
        m_u = re.search(r'class=["\']UsernameText["\'][^>]*>([^<]+)<', embed_html)
        if m_u:
            out["author_handle"] = m_u.group(1).strip()

    joined = "\n".join(lines)
    m_pf = re.search(r"([\d.,]+[KMB]?)\s+posts\s*[·•]\s*([\d.,]+[KMB]?)\s+followers", joined, re.I)
    if m_pf:
        out["author_posts"] = _parse_compact_count(m_pf.group(1))
        out["author_followers"] = _parse_compact_count(m_pf.group(2))
    else:
        m_fol = re.search(r"([\d.,]+[KMB]?)\s+followers", joined, re.I)
        if m_fol:
            out["author_followers"] = _parse_compact_count(m_fol.group(1))

    m_likes = re.search(r"([\d.,]+[KMB]?)\s+likes", joined, re.I)
    if m_likes:
        out["likes"] = _parse_compact_count(m_likes.group(1))

    m_img = re.search(r'class=["\']EmbeddedMediaImage["\'][^>]+src=["\']([^"\']+)["\']', embed_html)
    if m_img:
        out["thumbnail_url"] = html_lib.unescape(m_img.group(1))

    caption = _clean_ig_caption_lines(md, out.get("author_handle", ""))
    if caption and caption.lower() != "instagram":
        out["caption"] = caption
    return out


def _parse_ig_og_description(desc: str) -> dict:
    """Parse Instagram's standard public og:description / meta description format."""
    out: dict = {}
    if not desc:
        return out
    # Post format: "72K likes, 412 comments - natgeo on June 22, 2025: \"Your phone...\""
    m_post = re.match(
        r"([\d.,]+[KMB]?)\s+likes?(?:,\s*([\d.,]+[KMB]?)\s+comments?)?\s*[-–—]\s*([^\s]+)\s+on\s+([^:]+):\s*(.+)$",
        desc,
        re.I | re.S,
    )
    if m_post:
        out["likes"] = _parse_compact_count(m_post.group(1))
        if m_post.group(2):
            out["comments"] = _parse_compact_count(m_post.group(2))
        out["author_handle"] = m_post.group(3).lstrip("@").strip()
        out["published_label"] = m_post.group(4).strip()
        out["caption"] = m_post.group(5).strip().strip('"“”')
        return out

    # Profile format: "267M Followers, 150 Following, 32K Posts - See Instagram photos and videos from National Geographic (@natgeo)"
    m_prof = re.search(
        r"([\d.,]+[KMB]?)\s+Followers?,\s*([\d.,]+[KMB]?)\s+Following,\s*([\d.,]+[KMB]?)\s+Posts?\s*[-–—]\s*(.+)$",
        desc,
        re.I | re.S,
    )
    if m_prof:
        out["followers"] = _parse_compact_count(m_prof.group(1))
        out["following"] = _parse_compact_count(m_prof.group(2))
        out["posts"] = _parse_compact_count(m_prof.group(3))
        tail = m_prof.group(4).strip()
        m_name = re.search(r"from\s+(.+?)\s*\(@([A-Za-z0-9_.]+)\)", tail, re.I)
        if m_name:
            out["display_name"] = m_name.group(1).strip()
            out["handle"] = m_name.group(2).strip()
        out["bio"] = tail
    return out


def _build_social_markdown(social: dict, url: str) -> str:
    """Format clean, LLM- and human-ready Markdown from structured social_data."""
    plat = "TikTok" if social.get("platform") == "tiktok" else "Instagram"
    ctype = social.get("content_type") or "post"
    handle = social.get("author_handle") or social.get("handle") or ""
    name = social.get("author_name") or social.get("display_name") or handle or plat
    verified = " ✓" if social.get("verified") else ""
    handle_str = f" (@{handle})" if handle and handle.lower() != name.lower() else (f"@{handle}" if handle else "")

    lines = [f"# {name}{verified}{handle_str} — {plat} {ctype.title()}"]
    if social.get("published_at") or social.get("published_label"):
        lines.append(f"*Published: {social.get('published_at') or social.get('published_label')}* · [Open on {plat}]({url})")
    else:
        lines.append(f"[Open on {plat}]({url})")

    # Compact engagement / profile stats table
    stats_pairs: list[tuple[str, str]] = []
    if ctype == "profile":
        for lbl, key in (
            ("Followers", "followers"),
            ("Following", "following"),
            ("Total Likes", "total_likes"),
            ("Videos", "videos"),
            ("Posts", "posts"),
        ):
            if social.get(key) is not None:
                stats_pairs.append((lbl, _fmt_count(social[key])))
    else:
        for lbl, key in (
            ("Views", "views"),
            ("Likes", "likes"),
            ("Comments", "comments"),
            ("Shares", "shares"),
            ("Saves", "saves"),
            ("Author Followers", "author_followers"),
            ("Author Posts", "author_posts"),
        ):
            if social.get(key) is not None:
                stats_pairs.append((lbl, _fmt_count(social[key])))
        if social.get("duration_s"):
            stats_pairs.append(("Duration", f"{social['duration_s']}s"))

    if stats_pairs:
        lines.append("")
        lines.append("| " + " | ".join(k for k, _ in stats_pairs) + " |")
        lines.append("| " + " | ".join("---" for _ in stats_pairs) + " |")
        lines.append("| " + " | ".join(v for _, v in stats_pairs) + " |")

    body = social.get("caption") or social.get("bio") or ""
    if body:
        lines.append("")
        lines.append("## Bio" if ctype == "profile" else "## Caption")
        lines.append(body)

    if social.get("music"):
        lines.append("")
        lines.append(f"**Audio / Music:** {social['music']}")

    if social.get("hashtags"):
        lines.append("")
        lines.append("**Hashtags:** " + " ".join(f"#{t}" for t in social["hashtags"]))

    if social.get("mentions"):
        lines.append("**Mentions:** " + " ".join(f"@{m}" for m in social["mentions"]))

    if social.get("bio_link"):
        lines.append(f"**Link:** {social['bio_link']}")

    if social.get("recent_items"):
        lines.append("")
        lines.append("## Public Posts & Videos")
        for it in social["recent_items"][:6]:
            t = (it.get("caption") or it.get("title") or it.get("url") or "").replace("\n", " ").strip()
            meta_bits = []
            if it.get("likes") is not None:
                meta_bits.append(f"{_fmt_count(it['likes'])} likes")
            if it.get("comments") is not None:
                meta_bits.append(f"{_fmt_count(it['comments'])} comments")
            if it.get("published_label"):
                meta_bits.append(str(it["published_label"]))
            suffix = f" ({' · '.join(meta_bits)})" if meta_bits else ""
            lines.append(f"- [{t[:120]}]({it['url']}){suffix}")

    if social.get("note"):
        lines.append("")
        lines.append(f"> {social['note']}")

    return "\n".join(lines).strip()


def _build_social_rich_snippet(social: dict) -> dict:
    """Build a rich_snippet compatible with ScoutSearch's RichSnippetBar & search cards."""
    plat = "TikTok" if social.get("platform") == "tiktok" else "Instagram"
    return {
        "type": f"{plat} {(social.get('content_type') or 'Post').title()}",
        "author": f"@{social.get('author_handle') or social.get('handle')}" if (social.get("author_handle") or social.get("handle")) else social.get("author_name"),
        "verified": bool(social.get("verified")),
        "views": social.get("views"),
        "likes": social.get("likes"),
        "comments": social.get("comments"),
        "followers": social.get("followers") if social.get("followers") is not None else social.get("author_followers"),
        "published_date": social.get("published_at") or social.get("published_label"),
    }


def _fill_social_schema(social: dict, schema: dict, url: str, title: str) -> dict:
    """Deterministically fill user JSON Schema fields directly from social_data at $0."""
    props = _normalize_schema_properties(schema)
    data: dict = {}
    filled = 0
    alias_map = {
        "platform": social.get("platform"),
        "type": social.get("content_type"),
        "content_type": social.get("content_type"),
        "url": url,
        "title": title,
        "headline": title,
        "name": social.get("author_name") or social.get("display_name") or title,
        "author": social.get("author_name") or social.get("author_handle") or social.get("display_name"),
        "username": social.get("author_handle") or social.get("handle"),
        "handle": social.get("author_handle") or social.get("handle"),
        "verified": social.get("verified"),
        "caption": social.get("caption") or social.get("bio"),
        "description": social.get("caption") or social.get("bio"),
        "summary": (social.get("caption") or social.get("bio") or "")[:280],
        "bio": social.get("bio") or social.get("author_bio"),
        "views": social.get("views"),
        "play_count": social.get("views"),
        "likes": social.get("likes") if social.get("likes") is not None else social.get("total_likes"),
        "like_count": social.get("likes"),
        "comments": social.get("comments"),
        "comment_count": social.get("comments"),
        "shares": social.get("shares"),
        "saves": social.get("saves"),
        "followers": social.get("followers") if social.get("followers") is not None else social.get("author_followers"),
        "following": social.get("following"),
        "posts": social.get("posts") if social.get("posts") is not None else social.get("author_posts"),
        "videos": social.get("videos"),
        "hashtags": social.get("hashtags"),
        "tags": social.get("hashtags"),
        "mentions": social.get("mentions"),
        "music": social.get("music"),
        "audio": social.get("music"),
        "duration": social.get("duration_s"),
        "published_date": social.get("published_at") or social.get("published_label"),
        "published_at": social.get("published_at") or social.get("published_label"),
        "thumbnail": social.get("thumbnail_url"),
        "image": social.get("thumbnail_url"),
        "embed_url": social.get("embed_url"),
        "shortcode": social.get("shortcode"),
        "video_id": social.get("video_id"),
    }
    for field, spec in props.items():
        fl = field.lower().strip()
        raw_val = alias_map.get(fl)
        if raw_val is None:
            # Fuzzy substring fallback
            for k, v in alias_map.items():
                if v is not None and (k in fl or fl in k):
                    raw_val = v
                    break
        field_type = spec.get("type", "string") if isinstance(spec, dict) else str(spec or "string")
        coerced = _coerce_value(raw_val, field_type)
        data[field] = coerced
        if coerced is not None and coerced != [] and coerced != "":
            filled += 1
    return {
        "mode": "social-structured-zero-cost",
        "data": data,
        "fields_filled": filled,
        "fields_total": len(props),
    }


def _parse_tiktok_rehydration(html_text: str, final_url: str) -> dict | None:
    """Parse TikTok's public __UNIVERSAL_DATA_FOR_REHYDRATION__ SSR JSON."""
    m = _TT_REHYD_RE.search(html_text or "")
    if not m:
        return None
    try:
        blob = json.loads(m.group(1))
    except Exception:
        return None
    scope = blob.get("__DEFAULT_SCOPE__")
    if not isinstance(scope, dict):
        return None

    # 1. Video / Photo post detail
    vid_detail = scope.get("webapp.video-detail") or {}
    item = ((vid_detail.get("itemInfo") or {}).get("itemStruct")) or {}
    if isinstance(item, dict) and item.get("id"):
        vid_id = str(item.get("id"))
        desc = str(item.get("desc") or "").strip()
        author = item.get("author") if isinstance(item.get("author"), dict) else {}
        stats = item.get("statsV2") if isinstance(item.get("statsV2"), dict) and item.get("statsV2") else (item.get("stats") or {})
        video_obj = item.get("video") if isinstance(item.get("video"), dict) else {}
        music_obj = item.get("music") if isinstance(item.get("music"), dict) else {}
        challenges = item.get("challenges") if isinstance(item.get("challenges"), list) else []

        tags, mentions = _extract_hashtags_mentions(desc)
        for ch in challenges:
            if isinstance(ch, dict) and ch.get("title"):
                t = str(ch["title"]).strip()
                if t and t not in tags:
                    tags.append(t)

        pub_iso = None
        ct_raw = item.get("createTime")
        if ct_raw:
            try:
                pub_iso = datetime.fromtimestamp(int(ct_raw), timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            except Exception:
                pass

        music_title = str(music_obj.get("title") or "").strip()
        music_author = str(music_obj.get("authorName") or "").strip()
        music_str = f"{music_title} — {music_author}" if (music_title and music_author) else music_title

        is_photo = bool(item.get("imagePost"))
        cover = video_obj.get("originCover") or video_obj.get("cover") or ""
        if not cover and is_photo:
            imgs = (item.get("imagePost") or {}).get("images") or []
            if imgs and isinstance(imgs[0], dict):
                urls = ((imgs[0].get("imageURL") or {}).get("urlList")) or []
                if urls:
                    cover = urls[0]

        return {
            "platform": "tiktok",
            "content_type": "photo" if is_photo else "video",
            "video_id": vid_id,
            "author_handle": str(author.get("uniqueId") or "").strip(),
            "author_name": str(author.get("nickname") or "").strip(),
            "verified": bool(author.get("verified")),
            "author_bio": str(author.get("signature") or "").strip(),
            "author_avatar": str(author.get("avatarLarger") or author.get("avatarMedium") or ""),
            "caption": desc,
            "hashtags": tags[:20],
            "mentions": mentions[:15],
            "views": _parse_compact_count(stats.get("playCount")),
            "likes": _parse_compact_count(stats.get("diggCount")),
            "comments": _parse_compact_count(stats.get("commentCount")),
            "shares": _parse_compact_count(stats.get("shareCount")),
            "saves": _parse_compact_count(stats.get("collectCount")),
            "duration_s": int(video_obj.get("duration") or 0) or None,
            "music": music_str or None,
            "published_at": pub_iso,
            "thumbnail_url": str(cover or ""),
            "embed_url": f"https://www.tiktok.com/player/v1/{vid_id}",
            "source_method": "tiktok-ssr-rehydration",
        }

    # 2. Public Profile detail
    user_detail = scope.get("webapp.user-detail") or {}
    uinfo = user_detail.get("userInfo") if isinstance(user_detail.get("userInfo"), dict) else {}
    uobj = uinfo.get("user") if isinstance(uinfo.get("user"), dict) else {}
    ustats = uinfo.get("statsV2") if isinstance(uinfo.get("statsV2"), dict) and uinfo.get("statsV2") else (uinfo.get("stats") or {})
    if uobj and (uobj.get("uniqueId") or uobj.get("nickname")):
        bio = str(uobj.get("signature") or "").strip()
        tags, mentions = _extract_hashtags_mentions(bio)
        bio_link = ""
        if isinstance(uobj.get("bioLink"), dict):
            bio_link = str(uobj["bioLink"].get("link") or "")
        return {
            "platform": "tiktok",
            "content_type": "profile",
            "handle": str(uobj.get("uniqueId") or "").strip(),
            "author_handle": str(uobj.get("uniqueId") or "").strip(),
            "display_name": str(uobj.get("nickname") or "").strip(),
            "author_name": str(uobj.get("nickname") or "").strip(),
            "verified": bool(uobj.get("verified")),
            "private_account": bool(uobj.get("privateAccount")),
            "bio": bio,
            "bio_link": bio_link or None,
            "hashtags": tags,
            "mentions": mentions,
            "followers": _parse_compact_count(ustats.get("followerCount")),
            "following": _parse_compact_count(ustats.get("followingCount")),
            "total_likes": _parse_compact_count(ustats.get("heartCount") or ustats.get("heart")),
            "videos": _parse_compact_count(ustats.get("videoCount")),
            "thumbnail_url": str(uobj.get("avatarLarger") or uobj.get("avatarMedium") or ""),
            "source_method": "tiktok-ssr-rehydration",
        }

    return None


def _detect_tiktok_status_error(html_text: str) -> tuple[int | None, str | None]:
    """Detect TikTok's explicit SSR status codes (10221 deleted/banned user, 10222 private user, 10204 deleted video)."""
    m = _TT_REHYD_RE.search(html_text or "")
    if not m:
        return (None, None)
    try:
        scope = (json.loads(m.group(1)) or {}).get("__DEFAULT_SCOPE__") or {}
    except Exception:
        return (None, None)
    ud = scope.get("webapp.user-detail") or {}
    if isinstance(ud, dict):
        sc = ud.get("statusCode")
        if sc == 10221:
            return (10221, "TikTok reports this account no longer exists or was suspended (status 10221). Try an active public account or video URL.")
        if sc == 10222:
            return (10222, "TikTok reports this account is private (status 10222). Only public TikTok accounts can be extracted.")
    vd = scope.get("webapp.video-detail") or {}
    if isinstance(vd, dict):
        sc = vd.get("statusCode")
        if sc in (10204, 10216, 10217):
            return (int(sc), f"TikTok reports this video was deleted, private, or unavailable (status {sc}).")
    return (None, None)


async def _fetch_tiktok_oembed(url: str, timeout_s: float = 4.0) -> dict | None:
    """Official zero-auth TikTok oEmbed API (https://www.tiktok.com/oembed)."""
    try:
        res = await safe_fetch(
            f"https://www.tiktok.com/oembed?url={quote_plus(url)}",
            timeout_s=timeout_s,
            skip_dns_check=True,
            use_bot_ua=True,
            headers={"Accept": "application/json"},
        )
        if not res["ok"]:
            return None
        data = json.loads(res["text"])
        return data if isinstance(data, dict) else None
    except Exception:
        return None


async def _fetch_tiktok_public_html(
    raw_url: str, *, timeout_s: float = 7.0, mobile: bool = False, include_nav: bool = True
) -> dict:
    """Fetch public TikTok HTML over HTTP/1.1 with an isolated per-request client (allows anonymous edge cookie during redirect, zero login)."""
    try:
        await validate_public_url(raw_url)
        headers = {
            "User-Agent": _MOBILE_UA if mobile else BROWSER_UA,
            **(_NAV_HEADERS if include_nav else {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", "Accept-Language": "en-US,en;q=0.9,id;q=0.8"}),
        }
        async with httpx.AsyncClient(http2=False, follow_redirects=True, timeout=timeout_s) as cli:
            async with cli.stream("GET", raw_url, headers=headers) as resp:
                final_u = str(resp.url)
                if detect_social_platform(final_u) != "tiktok":
                    return {"ok": False, "status": resp.status_code, "url": final_u, "text": ""}
                chunks = []
                received = 0
                max_bytes = 2_500_000
                async for chunk in resp.aiter_bytes():
                    received += len(chunk)
                    if received > max_bytes:
                        chunks.append(chunk[: max(0, max_bytes - (received - len(chunk)))])
                        break
                    chunks.append(chunk)
                text = b"".join(chunks).decode("utf-8", errors="replace")
                return {
                    "ok": 200 <= resp.status_code < 300,
                    "status": resp.status_code,
                    "url": final_u,
                    "text": text,
                }
    except Exception:
        return {"ok": False, "status": 0, "url": raw_url, "text": ""}


def _parse_tiktok_meta_fallback(html_text: str, url_handle: str = "", vid_id: str = "") -> dict | None:
    """Parse TikTok's public <meta name='description'> / OpenGraph tags when SSR JSON is omitted on cloud edges."""
    if not html_text:
        return None
    meta = _extract_meta_tags(html_text)
    desc = meta.get("og:description") or meta.get("description") or ""
    if not desc or _SOCIAL_SPAM_SNIPPET_RE.search(desc):
        return None

    # Video meta: "741 Likes, 34 Comments. TikTok video from Pohara Jasa (@poharajasa): \"iklan djarum 76...\""
    m_vid = re.match(
        r"([\d.,]+[KMB]?)\s+Likes?(?:,\s*([\d.,]+[KMB]?)\s+Comments?)?\.\s*TikTok\s+(?:video|photo)\s+from\s+(.+?)\s*\(@([A-Za-z0-9_.]+)\)\s*:\s*(.+)$",
        desc,
        re.I | re.S,
    )
    if m_vid:
        cap = m_vid.group(5).strip().strip('"“”')
        tags, mentions = _extract_hashtags_mentions(cap)
        handle = m_vid.group(4).strip() or url_handle
        return {
            "platform": "tiktok",
            "content_type": "video",
            "video_id": vid_id or None,
            "author_handle": handle,
            "author_name": m_vid.group(3).strip() or (f"@{handle}" if handle else "TikTok"),
            "caption": cap,
            "hashtags": tags,
            "mentions": mentions,
            "likes": _parse_compact_count(m_vid.group(1)),
            "comments": _parse_compact_count(m_vid.group(2)) if m_vid.group(2) else None,
            "thumbnail_url": meta.get("og:image") or "",
            "embed_url": f"https://www.tiktok.com/player/v1/{vid_id}" if vid_id else None,
            "source_method": "tiktok-public-meta",
        }

    # Profile meta: "98.2M Followers, 2 Following, 473.8M Likes - Watch awesome short videos created by TikTok"
    m_prof = re.match(
        r"([\d.,]+[KMB]?)\s+Followers?,\s*([\d.,]+[KMB]?)\s+Following,\s*([\d.,]+[KMB]?)\s+Likes?\s*[-–—]\s*(.+)$",
        desc,
        re.I | re.S,
    )
    if m_prof and url_handle:
        tail = m_prof.group(4).strip()
        m_by = re.search(r"created by\s+(.+?)(?:\.|$)", tail, re.I)
        disp = m_by.group(1).strip() if m_by else url_handle
        return {
            "platform": "tiktok",
            "content_type": "profile",
            "handle": url_handle,
            "author_handle": url_handle,
            "display_name": disp,
            "author_name": disp,
            "bio": tail,
            "followers": _parse_compact_count(m_prof.group(1)),
            "following": _parse_compact_count(m_prof.group(2)),
            "total_likes": _parse_compact_count(m_prof.group(3)),
            "thumbnail_url": meta.get("og:image") or "",
            "source_method": "tiktok-public-meta",
        }
    return None


def _parse_tiktok_indexed_snippet(snippet: str) -> dict:
    """Extract structured likes, comments, published_label, and author_name from indexed TikTok snippets."""
    out: dict = {}
    s = (snippet or "").strip()
    if not s:
        return out
    m_dt = re.match(r"^([A-Z][a-z]{2,8}\s+\d{1,2},\s+\d{4})\s*[·•-]\s*", s)
    if m_dt:
        out["published_label"] = m_dt.group(1).strip()
    m_likes = re.search(r"\b([\d.,]+[KMB]?)\s+Likes?\b", s, re.I)
    if m_likes:
        out["likes"] = _parse_compact_count(m_likes.group(1))
    m_comm = re.search(r"\b([\d.,]+[KMB]?)\s+Comments?\b", s, re.I)
    if m_comm:
        out["comments"] = _parse_compact_count(m_comm.group(1))
    m_auth = re.search(r"TikTok\s+(?:video|photo)\s+from\s+(.+?)\s*\(\s*@\s*([A-Za-z0-9_.]+)\s*\)", s, re.I)
    if m_auth:
        out["author_name"] = m_auth.group(1).strip()
        out["author_handle"] = m_auth.group(2).strip()
    return out


async def _fallback_tiktok_video_index(vid_id: str, handle: str = "") -> tuple[str, str]:
    """Pull clean indexed title & snippet for a public TikTok video when datacenter edges serve oEmbed-only shells."""
    if not vid_id:
        return ("", "")
    try:
        from .search import search_yahoo_web
        q = f"site:tiktok.com/@{handle} {vid_id}" if handle else f"site:tiktok.com {vid_id}"
        res = await asyncio.wait_for(search_yahoo_web(q, limit=5, timeout_s=2.0, lang="id"), timeout=2.2)
        for it in res.get("results") or []:
            u = it.get("url") or ""
            host = (urlparse(u).hostname or "").lower()
            if host not in ("tiktok.com", "www.tiktok.com", "m.tiktok.com"):
                continue
            if vid_id not in u:
                continue
            title = (it.get("title") or "").strip()
            snip = (it.get("snippet") or "").strip()
            if _SOCIAL_SPAM_SNIPPET_RE.search(f"{title} {snip}"):
                continue
            clean_title = re.sub(r"\s*[|–-]\s*TikTok\s*$", "", title, flags=re.I).strip()
            return (clean_title, snip)
    except Exception:
        pass
    return ("", "")


async def _fetch_tiktok_account_posts(
    handle: str,
    *,
    limit: int = 6,
    timeout_s: float = 3.5,
) -> list[dict]:
    """Fetch publicly indexed TikTok video/photo posts for a specific @handle via Yahoo Video (HD thumbs) + Yahoo Web + official oEmbed."""
    clean_handle = (handle or "").lstrip("@").strip()
    if not clean_handle:
        return []
    try:
        from .search import search_yahoo_web, _search_yahoo_video_tiktok

        posts_by_id: dict[str, dict] = {}
        order_ids: list[str] = []
        h_low = clean_handle.lower()

        def _ingest(res_obj) -> None:
            if not isinstance(res_obj, dict):
                return
            for it in res_obj.get("results") or []:
                u = it.get("url") or ""
                pu = urlparse(u)
                host = (pu.hostname or "").lower()
                if host not in ("tiktok.com", "www.tiktok.com", "m.tiktok.com"):
                    continue
                mv = _TT_VIDEO_PATH_RE.match(pu.path or "")
                if not mv or mv.group(1).lower() != h_low:
                    continue
                kind = mv.group(2).lower()
                vid_id = mv.group(3)
                raw_title = (it.get("title") or "").strip()
                raw_snip = (it.get("snippet") or "").strip()
                if _SOCIAL_SPAM_SNIPPET_RE.search(f"{raw_title} {raw_snip}"):
                    continue
                clean_title = re.sub(r"\s*[|–-]\s*TikTok\s*$", "", raw_title, flags=re.I).strip()
                clean_title = re.sub(rf"^{re.escape(clean_handle)}\s*[›>]\s*video\s*", "", clean_title, flags=re.I).strip()
                parsed_idx = _parse_tiktok_indexed_snippet(raw_snip)
                thumb_u = str(it.get("image_url") or "")
                canon_u = f"https://www.tiktok.com/@{clean_handle}/{kind}/{vid_id}"

                if vid_id in posts_by_id:
                    ex = posts_by_id[vid_id]
                    if thumb_u and not ex.get("thumbnail_url"):
                        ex["thumbnail_url"] = thumb_u
                    if parsed_idx.get("likes") is not None and ex.get("likes") is None:
                        ex["likes"] = parsed_idx["likes"]
                    if parsed_idx.get("comments") is not None and ex.get("comments") is None:
                        ex["comments"] = parsed_idx["comments"]
                    if parsed_idx.get("published_label") and not ex.get("published_label"):
                        ex["published_label"] = parsed_idx["published_label"]
                    if len(raw_snip) > len(ex.get("caption") or ""):
                        ex["caption"] = raw_snip
                    continue

                if len(order_ids) >= limit:
                    continue
                order_ids.append(vid_id)
                posts_by_id[vid_id] = {
                    "video_id": vid_id,
                    "content_type": kind,
                    "url": canon_u,
                    "title": clean_title or (raw_snip[:110] if raw_snip else f"@{clean_handle} {kind}"),
                    "caption": raw_snip or clean_title,
                    "likes": parsed_idx.get("likes"),
                    "comments": parsed_idx.get("comments"),
                    "published_label": parsed_idx.get("published_label"),
                    "thumbnail_url": thumb_u,
                    "embed_url": f"https://www.tiktok.com/player/v1/{vid_id}",
                }

        # Run Yahoo Video (HD vertical thumbnails, immune to Yahoo Web 500s) + Yahoo Web (likes/comments snippets) in parallel
        r_yv, r_yw = await asyncio.gather(
            asyncio.wait_for(
                _search_yahoo_video_tiktok(clean_handle, limit=limit + 2, timeout_s=min(timeout_s, 2.6), target_handle=clean_handle),
                timeout=min(timeout_s, 2.9),
            ),
            asyncio.wait_for(
                search_yahoo_web(f"site:tiktok.com/@{clean_handle}", limit=limit + 4, timeout_s=min(timeout_s, 2.2), lang="id", base_offset=1),
                timeout=min(timeout_s, 2.5),
            ),
            return_exceptions=True,
        )
        _ingest(r_yv)
        _ingest(r_yw)

        posts = [posts_by_id[vid] for vid in order_ids[:limit]]
        if not posts:
            return []

        # Enrich any posts still missing cover thumbnail or clean caption via official TikTok oEmbed
        need_oe = [i for i, p_it in enumerate(posts[:4]) if not p_it.get("thumbnail_url") or len(p_it.get("caption") or "") < 12]
        if need_oe:
            oembeds = await asyncio.gather(
                *(_fetch_tiktok_oembed(posts[i]["url"], timeout_s=2.0) for i in need_oe),
                return_exceptions=True,
            )
            for idx_o, oe in zip(need_oe, oembeds):
                if isinstance(oe, dict):
                    if oe.get("thumbnail_url") and not posts[idx_o].get("thumbnail_url"):
                        posts[idx_o]["thumbnail_url"] = str(oe["thumbnail_url"])
                    oe_cap = str(oe.get("title") or "").strip()
                    if oe_cap and oe_cap.lower() != "tiktok":
                        posts[idx_o]["caption"] = oe_cap
                        posts[idx_o]["title"] = oe_cap[:120]
        return posts
    except Exception:
        return []


async def extract_tiktok_url(
    raw_url: str,
    *,
    max_chars: int = 18000,
    timeout_s: float = 8.0,
    schema: dict | None = None,
    fallback_title: str = "",
    fallback_snippet: str = "",
) -> dict:
    """Extract public TikTok video, photo, or profile data (+ public profile posts) at $0 via HTTP/1.1 SSR JSON + redirect SSR + meta + official oEmbed."""
    t0 = time.perf_counter()
    normalized = normalize_url(raw_url)
    p = urlparse(normalized)
    mp_path = _TT_PROFILE_PATH_RE.match(p.path)
    is_profile_hint = bool(mp_path and "/video/" not in p.path and "/photo/" not in p.path)
    profile_posts: list[dict] = []

    if is_profile_hint:
        hint_handle = mp_path.group(1) if mp_path else ""
        html_res, profile_posts = await asyncio.gather(
            _fetch_tiktok_public_html(normalized, timeout_s=min(timeout_s, 6.5), mobile=False),
            _fetch_tiktok_account_posts(hint_handle, limit=6, timeout_s=min(timeout_s, 3.6)),
        )
        oembed_res = None
    else:
        html_res, oembed_res = await asyncio.gather(
            _fetch_tiktok_public_html(normalized, timeout_s=min(timeout_s, 6.5), mobile=False),
            _fetch_tiktok_oembed(normalized, min(timeout_s, 4.5)),
        )

    final_url = html_res.get("url") or normalized
    domain = extract_domain(final_url) or "tiktok.com"
    html_text = html_res.get("text") or ""
    social = _parse_tiktok_rehydration(html_text, final_url)
    tt_status_code, tt_status_note = _detect_tiktok_status_error(html_text) if not social else (None, None)

    # Extract URL handle & video_id hints upfront so fallback never leaves author_handle blank
    final_path = urlparse(final_url).path
    mv_hint = _TT_VIDEO_PATH_RE.match(final_path) or _TT_VIDEO_PATH_RE.match(p.path)
    mb_hint = None if mv_hint else (_TT_BARE_VIDEO_PATH_RE.match(final_path) or _TT_BARE_VIDEO_PATH_RE.match(p.path))
    mp_hint = _TT_PROFILE_PATH_RE.match(final_path) or _TT_PROFILE_PATH_RE.match(p.path)
    url_handle = mv_hint.group(1) if mv_hint else (mp_hint.group(1) if mp_hint else "")
    url_vid_id = mv_hint.group(3) if mv_hint else (mb_hint.group(2) if mb_hint else "")
    oembed_vid_id = str(oembed_res.get("embed_product_id") or "") if isinstance(oembed_res, dict) else ""
    resolved_vid_id = url_vid_id or oembed_vid_id

    if not social and html_text:
        social = _parse_tiktok_meta_fallback(html_text, url_handle=url_handle, vid_id=resolved_vid_id)

    # If desktop www.tiktok.com returned a thin shell on cloud edge, try m.tiktok.com/v/<id>.html with DESKTOP BROWSER_UA
    # (desktop UA redirects m.tiktok.com/v/<id>.html -> www.tiktok.com/@/video/<id>?_r=1 with full 440KB webapp.video-detail JSON!)
    if not social and resolved_vid_id and tt_status_code not in (10204, 10216, 10217):
        mob_url = f"https://m.tiktok.com/v/{resolved_vid_id}.html"
        mob_res = await _fetch_tiktok_public_html(mob_url, timeout_s=min(timeout_s, 5.5), mobile=False, include_nav=False)
        mob_text = mob_res.get("text") or ""
        if mob_res.get("ok") and mob_text:
            social = _parse_tiktok_rehydration(mob_text, final_url)
            if social:
                social["source_method"] = "tiktok-redirect-ssr"
            else:
                social = _parse_tiktok_meta_fallback(mob_text, url_handle=url_handle, vid_id=resolved_vid_id)
                if not social and not tt_status_code:
                    tt_status_code, tt_status_note = _detect_tiktok_status_error(mob_text)

    # Merge official oEmbed fields (or construct full result from oEmbed + URL handle if SSR was thin)
    if isinstance(oembed_res, dict) and (oembed_res.get("title") or oembed_res.get("embed_product_id") or oembed_res.get("author_name")):
        vid_id = resolved_vid_id or str(oembed_res.get("embed_product_id") or "")
        oe_handle = str(oembed_res.get("author_unique_id") or "").strip() or url_handle
        oe_name = str(oembed_res.get("author_name") or "").strip() or (f"@{oe_handle}" if oe_handle else "")
        if not social:
            caption = str(oembed_res.get("title") or "").strip()
            tags, mentions = _extract_hashtags_mentions(caption)
            social = {
                "platform": "tiktok",
                "content_type": (mv_hint.group(2).lower() if mv_hint else (mb_hint.group(1).lower() if mb_hint else "video")),
                "video_id": vid_id or None,
                "author_handle": oe_handle,
                "author_name": oe_name,
                "caption": caption,
                "hashtags": tags,
                "mentions": mentions,
                "thumbnail_url": str(oembed_res.get("thumbnail_url") or ""),
                "embed_url": f"https://www.tiktok.com/player/v1/{vid_id}" if vid_id else None,
                "source_method": "tiktok-oembed-official",
            }
        else:
            if not social.get("author_handle") and oe_handle:
                social["author_handle"] = oe_handle
            if not social.get("thumbnail_url") and oembed_res.get("thumbnail_url"):
                social["thumbnail_url"] = str(oembed_res["thumbnail_url"])
            if not social.get("caption") and oembed_res.get("title"):
                social["caption"] = str(oembed_res["title"]).strip()
            if not social.get("author_name") and oe_name:
                social["author_name"] = oe_name
            if not social.get("embed_url") and vid_id:
                social["embed_url"] = f"https://www.tiktok.com/player/v1/{vid_id}"

    # Enrich empty oEmbed video captions & indexed stats from caller search metadata or public search index
    if social and social.get("content_type") in ("video", "photo") and not social.get("caption"):
        fb_cap = (fallback_snippet or "").strip()
        fb_title = re.sub(r"\s*[|–-]\s*TikTok\s*$", "", (fallback_title or "").strip(), flags=re.I).strip()
        if not fb_cap and fb_title and fb_title.lower() != "tiktok":
            fb_cap = fb_title
        if not fb_cap and resolved_vid_id:
            idx_title, idx_snip = await _fallback_tiktok_video_index(resolved_vid_id, social.get("author_handle") or url_handle)
            fb_cap = idx_snip or idx_title
        if fb_cap and not _SOCIAL_SPAM_SNIPPET_RE.search(fb_cap):
            social["caption"] = fb_cap
            parsed_idx = _parse_tiktok_indexed_snippet(fb_cap)
            if parsed_idx.get("likes") is not None and social.get("likes") is None:
                social["likes"] = parsed_idx["likes"]
            if parsed_idx.get("comments") is not None and social.get("comments") is None:
                social["comments"] = parsed_idx["comments"]
            if parsed_idx.get("published_label") and not social.get("published_label") and not social.get("published_at"):
                social["published_label"] = parsed_idx["published_label"]
            if parsed_idx.get("author_name") and (not social.get("author_name") or social["author_name"].startswith("@")):
                social["author_name"] = parsed_idx["author_name"]
            tags, mentions = _extract_hashtags_mentions(fb_cap)
            if tags and not social.get("hashtags"):
                social["hashtags"] = tags
            if mentions and not social.get("mentions"):
                social["mentions"] = mentions
        if social.get("views") is None and social.get("likes") is None and not social.get("note"):
            social["note"] = tt_status_note or (
                "Playable TikTok embed and public metadata extracted; live view/like counters were omitted by TikTok's cloud edge response."
            )

    # Fallback: extract handle from URL path and try public search index if TikTok returned empty shell
    if not social:
        if mv_hint or mb_hint:
            vid_id = mv_hint.group(3) if mv_hint else mb_hint.group(2)
            v_kind = mv_hint.group(2).lower() if mv_hint else mb_hint.group(1).lower()
            v_handle = mv_hint.group(1) if mv_hint else ""
            fb_cap = (fallback_snippet or fallback_title or "").strip()
            if not fb_cap:
                idx_title, idx_snip = await _fallback_tiktok_video_index(vid_id, v_handle)
                fb_cap = idx_snip or idx_title
            parsed_idx = _parse_tiktok_indexed_snippet(fb_cap) if fb_cap else {}
            v_handle = v_handle or parsed_idx.get("author_handle") or ""
            tags, mentions = _extract_hashtags_mentions(fb_cap)
            social = {
                "platform": "tiktok",
                "content_type": v_kind,
                "video_id": vid_id,
                "author_handle": v_handle,
                "author_name": parsed_idx.get("author_name") or (f"@{v_handle}" if v_handle else "TikTok"),
                "caption": fb_cap if not _SOCIAL_SPAM_SNIPPET_RE.search(fb_cap) else "",
                "likes": parsed_idx.get("likes"),
                "comments": parsed_idx.get("comments"),
                "published_label": parsed_idx.get("published_label"),
                "hashtags": tags,
                "mentions": mentions,
                "embed_url": f"https://www.tiktok.com/player/v1/{vid_id}",
                "note": tt_status_note or "Public TikTok video embed resolved; detailed metrics were not included in this edge response.",
                "source_method": "tiktok-url-metadata",
            }
        elif mp_hint:
            idx_data = await _fallback_social_search_index("tiktok", mp_hint.group(1), final_url)
            if idx_data:
                social = idx_data
                if tt_status_code in (10221, 10222):
                    social["account_unavailable"] = True
                    social["tiktok_status_code"] = tt_status_code
                    social["note"] = tt_status_note
            elif tt_status_code in (10221, 10222):
                return {
                    "url": raw_url,
                    "final_url": final_url,
                    "domain": domain,
                    "ok": False,
                    "status": 404 if tt_status_code == 10221 else 403,
                    "document_type": "social",
                    "social_platform": "tiktok",
                    "render_engine": "tiktok-ssr-status",
                    "error": tt_status_note,
                    "latency_ms": round((time.perf_counter() - t0) * 1000),
                    "cache_hit": False,
                }

    if not social:
        return {
            "url": raw_url,
            "final_url": final_url,
            "domain": domain,
            "ok": False,
            "status": html_res.get("status", 0),
            "document_type": "social",
            "social_platform": "tiktok",
            "render_engine": "tiktok-public-extractor",
            "error": "Could not extract public TikTok metadata (post may be private, removed, or region-restricted).",
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
        }

    # Attach publicly indexed video/photo posts to active TikTok profile responses
    if social.get("content_type") == "profile" and profile_posts and not social.get("account_unavailable"):
        existing_items = social.get("recent_items") or []
        seen_post_urls = {it.get("url") for it in profile_posts if it.get("url")}
        merged_posts = list(profile_posts)
        for ex in existing_items:
            if ex.get("url") and ex["url"] not in seen_post_urls:
                merged_posts.append(ex)
                seen_post_urls.add(ex["url"])
        social["recent_items"] = merged_posts[:6]

    md = _build_social_markdown(social, final_url)[:max_chars]
    plain = re.sub(r"[#*_`|]", "", md)
    author_disp = social.get("author_name") or (f"@{social['author_handle']}" if social.get("author_handle") else "TikTok")
    cap_preview = (social.get("caption") or social.get("bio") or "").replace("\n", " ").strip()
    title = f"{author_disp}: {cap_preview[:90]}" if cap_preview else f"{author_disp} — TikTok {(social.get('content_type') or 'Post').title()}"

    result = {
        "url": raw_url,
        "final_url": final_url,
        "domain": domain,
        "ok": True,
        "status": html_res.get("status") or 200,
        "document_type": "social",
        "social_platform": "tiktok",
        "social_data": social,
        "rich_snippet": _build_social_rich_snippet(social),
        "render_engine": social.get("source_method", "tiktok-ssr-rehydration"),
        "title": title[:180],
        "author": author_disp,
        "og_image": social.get("thumbnail_url") or None,
        "site_name": "TikTok",
        "excerpt": (cap_preview or title)[:280],
        "markdown": md,
        "raw_content": md,
        "text": plain[:max_chars],
        "headings": [title[:120]],
        "links_count": len(social.get("recent_items") or []) + 1,
        "word_count": len(plain.split()),
        "char_count": len(plain),
        "signal_ratio": 1.0,
        "truncated": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "cache_hit": False,
        "cache_tier": None,
    }
    if schema:
        result["extracted_json"] = _fill_social_schema(social, schema, final_url, title)
    return result


async def _fallback_social_search_index(platform: str, identifier: str, original_url: str) -> dict | None:
    """When Instagram/TikTok restricts direct profile feeds on cloud IPs, pull clean publicly indexed snippets (zero login bypass)."""
    try:
        from .search import ENGINE_RUNNERS
        allowed_hosts = (
            {"instagram.com", "www.instagram.com", "m.instagram.com"}
            if platform == "instagram"
            else {"tiktok.com", "www.tiktok.com", "m.tiktok.com"}
        )
        site_dom = "instagram.com" if platform == "instagram" else "tiktok.com"
        clean_id = identifier.lstrip("@").strip()
        q_site = f"site:{site_dom} {clean_id}"
        q_kw = f"{clean_id} {platform}"
        jobs = []
        if "yahoo_web" in ENGINE_RUNNERS:
            jobs.append(asyncio.wait_for(ENGINE_RUNNERS["yahoo_web"](q_site, 6, 2.2), timeout=2.5))
        if "bing_web" in ENGINE_RUNNERS:
            jobs.append(asyncio.wait_for(ENGINE_RUNNERS["bing_web"](q_site, 6, 1.8), timeout=2.0))
        if "duckduckgo" in ENGINE_RUNNERS:
            jobs.append(asyncio.wait_for(ENGINE_RUNNERS["duckduckgo"](q_kw, 6, 1.5), timeout=1.8))
        if not jobs:
            return None
        responses = await asyncio.gather(*jobs, return_exceptions=True)
        hits = []
        seen_urls: set[str] = set()
        for r in responses:
            if not isinstance(r, dict):
                continue
            for item in r.get("results") or []:
                u = item.get("url") or ""
                host = (urlparse(u).hostname or "").lower()
                if u in seen_urls or host not in allowed_hosts:
                    continue
                if "/accounts/login" in u or "/signup" in u or "/login" in u:
                    continue
                hay = f"{item.get('title') or ''} {item.get('snippet') or ''}"
                if _SOCIAL_SPAM_SNIPPET_RE.search(hay):
                    continue
                seen_urls.add(u)
                hits.append(item)
        if not hits:
            return None

        # Prefer exact handle match (profile URL over stories/reels)
        exact = None
        for h in hits:
            hl = h["url"].lower().rstrip("/")
            if hl.endswith(f"/{clean_id.lower()}") or hl.endswith(f"/@{clean_id.lower()}"):
                exact = h
                break
        if not exact:
            for h in hits:
                if f"/{clean_id.lower()}" in h["url"].lower() or f"@{clean_id.lower()}" in (h.get("title") or "").lower():
                    exact = h
                    break
        best = exact or hits[0]
        title = best.get("title") or clean_id
        snippet = best.get("snippet") or ""
        if _SOCIAL_SPAM_SNIPPET_RE.search(snippet):
            snippet = ""
        parsed_meta = _parse_ig_og_description(snippet) if platform == "instagram" else {}

        display_name = parsed_meta.get("display_name") or re.sub(r"\s*[•|–-]\s*(?:Instagram|TikTok).*$", "", title, flags=re.I).strip()
        display_name = re.sub(r"\s*\(@[^)]+\)\s*$", "", display_name).strip() or clean_id
        recent = [
            {"title": h.get("title") or h["url"], "url": h["url"]}
            for h in hits
            if h["url"] != best["url"] and ("/p/" in h["url"] or "/reel/" in h["url"] or "/video/" in h["url"])
        ][:5]

        return {
            "platform": platform,
            "content_type": "profile",
            "handle": clean_id,
            "author_handle": clean_id,
            "display_name": display_name,
            "author_name": display_name,
            "bio": parsed_meta.get("bio") or snippet,
            "followers": parsed_meta.get("followers"),
            "following": parsed_meta.get("following"),
            "posts": parsed_meta.get("posts"),
            "recent_items": recent,
            "login_wall_respected": True,
            "note": (
                f"{platform.title()} restricted direct profile feed access from this cloud IP. "
                f"Showing publicly indexed profile metadata without bypassing login. For full post stats, paste a public post/reel/video URL."
            ),
            "source_method": f"{platform}-public-index",
        }
    except Exception:
        return None


async def extract_instagram_url(
    raw_url: str,
    *,
    max_chars: int = 18000,
    timeout_s: float = 8.0,
    schema: dict | None = None,
) -> dict:
    """Extract public Instagram post/reel/profile metadata at $0 while respecting login walls."""
    t0 = time.perf_counter()
    normalized = normalize_url(raw_url)
    p = urlparse(normalized)
    path = p.path or "/"
    m_post = _IG_POST_PATH_RE.match(path)

    if m_post:
        kind_raw = m_post.group(1).lower()
        kind = "reel" if kind_raw in ("reel", "reels") else ("tv" if kind_raw == "tv" else "p")
        shortcode = m_post.group(2)
        canon_url = f"https://www.instagram.com/{kind}/{shortcode}/"
        embed_url = f"https://www.instagram.com/{kind}/{shortcode}/embed/captioned/"

        # Fetch BOTH public embed/captioned + public permalink concurrently
        embed_res, page_res = await asyncio.gather(
            safe_fetch(embed_url, timeout_s=timeout_s, max_bytes=1_800_000, headers=_NAV_HEADERS),
            safe_fetch(canon_url, timeout_s=timeout_s, max_bytes=1_800_000, headers=_NAV_HEADERS),
        )

        embed_info = _parse_ig_embed_text(embed_res.get("text") or "") if embed_res.get("ok") else {}
        page_html = page_res.get("text") or ""
        page_final = page_res.get("url") or canon_url
        login_redirected = "/accounts/login" in page_final

        page_meta = _extract_meta_tags(page_html) if (page_res.get("ok") and not login_redirected) else {}
        og_parsed = _parse_ig_og_description(page_meta.get("og:description") or page_meta.get("description") or "")

        # Extract author name & handle from <title> ("National Geographic (@natgeo) • Instagram photo")
        author_name = ""
        author_handle = embed_info.get("author_handle") or og_parsed.get("author_handle") or ""
        content_type = "reel" if kind == "reel" else "post"
        raw_title = page_meta.get("title") or page_meta.get("og:title") or ""
        m_title = re.match(r"^(.+?)\s*\(@([A-Za-z0-9_.]+)\)\s*[•·-]\s*Instagram\s*(.*)$", raw_title, re.I)
        if m_title:
            author_name = m_title.group(1).strip()
            author_handle = author_handle or m_title.group(2).strip()
            t_kind = m_title.group(3).lower()
            if "reel" in t_kind:
                content_type = "reel"
            elif "photos and videos" in t_kind:
                content_type = "carousel"

        # Clean body caption from direct page if embed caption wasn't found
        caption = embed_info.get("caption") or og_parsed.get("caption") or ""
        published_label = og_parsed.get("published_label") or ""
        if not caption and page_html and not login_redirected:
            ext = _scoutcore.extract_html(page_html, max_chars)
            caption = _clean_ig_caption_lines(ext.get("markdown") or "", author_handle)
            # Pull date line like "November 25" or "June 22, 2025" if visible
            if not published_label:
                m_dt = re.search(
                    r"\b((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,\s*\d{4})?)\b",
                    ext.get("text") or "",
                )
                if m_dt:
                    published_label = m_dt.group(1)

        thumb = page_meta.get("og:image") or embed_info.get("thumbnail_url") or ""
        has_real_content = bool(caption or author_handle or author_name or thumb or embed_info.get("likes") is not None)

        if not has_real_content:
            return {
                "url": raw_url,
                "final_url": page_final,
                "domain": "instagram.com",
                "ok": False,
                "status": page_res.get("status") or embed_res.get("status") or 429,
                "document_type": "social",
                "social_platform": "instagram",
                "requires_login": True,
                "render_engine": "instagram-public-extractor",
                "error": "Instagram restricted anonymous access to this post (private account, login wall, or temporary datacenter rate limit). Automated login bypass is not performed.",
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "cache_hit": False,
            }

        tags, mentions = _extract_hashtags_mentions(caption)
        social = {
            "platform": "instagram",
            "content_type": content_type,
            "shortcode": shortcode,
            "author_handle": author_handle,
            "author_name": author_name or (f"@{author_handle}" if author_handle else "Instagram"),
            "verified": bool(embed_info.get("verified")),
            "author_followers": embed_info.get("author_followers"),
            "author_posts": embed_info.get("author_posts"),
            "caption": caption,
            "hashtags": tags,
            "mentions": mentions,
            "likes": embed_info.get("likes") if embed_info.get("likes") is not None else og_parsed.get("likes"),
            "comments": og_parsed.get("comments"),
            "published_label": published_label or None,
            "thumbnail_url": thumb,
            "embed_url": embed_url,
            "source_method": "instagram-embed+ssr" if (embed_info and page_meta) else ("instagram-embed" if embed_info else "instagram-public-ssr"),
        }

        md = _build_social_markdown(social, canon_url)[:max_chars]
        plain = re.sub(r"[#*_`|]", "", md)
        disp = social["author_name"]
        cap_one = caption.replace("\n", " ").strip()
        author_label = f"{disp} (@{author_handle})" if (author_handle and disp.lstrip("@").lower() != author_handle.lower()) else disp
        title = f"{author_label} — {cap_one[:85]}" if cap_one else (raw_title or f"{author_label} — Instagram {content_type.title()}")

        result = {
            "url": raw_url,
            "final_url": canon_url,
            "domain": "instagram.com",
            "ok": True,
            "status": 200,
            "document_type": "social",
            "social_platform": "instagram",
            "social_data": social,
            "rich_snippet": _build_social_rich_snippet(social),
            "render_engine": social["source_method"],
            "title": title[:180],
            "author": disp,
            "og_image": thumb or None,
            "site_name": "Instagram",
            "excerpt": (cap_one or title)[:280],
            "markdown": md,
            "raw_content": md,
            "text": plain[:max_chars],
            "headings": [title[:120]],
            "links_count": 1,
            "word_count": len(plain.split()),
            "char_count": len(plain),
            "signal_ratio": 1.0,
            "truncated": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
            "cache_tier": None,
        }
        if schema:
            result["extracted_json"] = _fill_social_schema(social, schema, canon_url, title)
        return result

    # Instagram Profile URL (https://www.instagram.com/<username>/)
    seg = path.strip("/").split("/")[0] if path.strip("/") else ""
    if not seg or seg.lower() in _IG_RESERVED_PATHS:
        return {
            "url": raw_url,
            "final_url": normalized,
            "domain": "instagram.com",
            "ok": False,
            "status": 400,
            "document_type": "social",
            "social_platform": "instagram",
            "render_engine": "instagram-public-extractor",
            "error": "Provide a public Instagram post (/p/...), reel (/reel/...), or profile (/<username>/) URL.",
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
        }

    username = seg.lstrip("@")
    canon_profile = f"https://www.instagram.com/{username}/"
    prof_res = await safe_fetch(canon_profile, timeout_s=min(timeout_s, 6.0), max_bytes=1_500_000, headers=_NAV_HEADERS)
    final_u = prof_res.get("url") or canon_profile
    social: dict | None = None

    if prof_res.get("ok") and "/accounts/login" not in final_u:
        meta = _extract_meta_tags(prof_res.get("text") or "")
        og_p = _parse_ig_og_description(meta.get("og:description") or meta.get("description") or "")
        if og_p.get("followers") is not None or og_p.get("display_name"):
            social = {
                "platform": "instagram",
                "content_type": "profile",
                "handle": og_p.get("handle") or username,
                "author_handle": og_p.get("handle") or username,
                "display_name": og_p.get("display_name") or username,
                "author_name": og_p.get("display_name") or username,
                "bio": og_p.get("bio") or "",
                "followers": og_p.get("followers"),
                "following": og_p.get("following"),
                "posts": og_p.get("posts"),
                "thumbnail_url": meta.get("og:image") or "",
                "source_method": "instagram-public-ssr",
            }

    # Respect login wall -> enrich cleanly via public search-index metadata
    if not social:
        social = await _fallback_social_search_index("instagram", username, canon_profile)

    if not social:
        return {
            "url": raw_url,
            "final_url": final_u,
            "domain": "instagram.com",
            "ok": False,
            "status": prof_res.get("status") or 429,
            "document_type": "social",
            "social_platform": "instagram",
            "requires_login": True,
            "render_engine": "instagram-public-extractor",
            "error": "Instagram requires sign-in to access this profile directly and no public index summary was returned. Paste a specific public /p/ or /reel/ URL instead.",
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "cache_hit": False,
        }

    md = _build_social_markdown(social, canon_profile)[:max_chars]
    plain = re.sub(r"[#*_`|]", "", md)
    title = f"{social.get('display_name') or username} (@{username}) — Instagram Profile"
    result = {
        "url": raw_url,
        "final_url": canon_profile,
        "domain": "instagram.com",
        "ok": True,
        "status": 200,
        "document_type": "social",
        "social_platform": "instagram",
        "social_data": social,
        "rich_snippet": _build_social_rich_snippet(social),
        "render_engine": social.get("source_method", "instagram-public-index"),
        "title": title[:180],
        "author": social.get("display_name") or username,
        "og_image": social.get("thumbnail_url") or None,
        "site_name": "Instagram",
        "excerpt": (social.get("bio") or title)[:280],
        "markdown": md,
        "raw_content": md,
        "text": plain[:max_chars],
        "headings": [title[:120]],
        "links_count": len(social.get("recent_items") or []) + 1,
        "word_count": len(plain.split()),
        "char_count": len(plain),
        "signal_ratio": 1.0,
        "truncated": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "cache_hit": False,
        "cache_tier": None,
    }
    if schema:
        result["extracted_json"] = _fill_social_schema(social, schema, canon_profile, title)
    return result


async def extract_social_url(
    raw_url: str,
    *,
    max_chars: int = 18000,
    timeout_s: float = 8.0,
    schema: dict | None = None,
    fallback_title: str = "",
    fallback_snippet: str = "",
) -> dict | None:
    """Auto-detect and extract public TikTok or Instagram URLs; returns None for other domains."""
    platform = detect_social_platform(raw_url)
    if platform == "tiktok":
        return await extract_tiktok_url(
            raw_url,
            max_chars=max_chars,
            timeout_s=timeout_s,
            schema=schema,
            fallback_title=fallback_title,
            fallback_snippet=fallback_snippet,
        )
    if platform == "instagram":
        return await extract_instagram_url(raw_url, max_chars=max_chars, timeout_s=timeout_s, schema=schema)
    return None


def _is_useful_social_url(url: str, platform: str) -> bool:
    try:
        p = urlparse(url)
        host = (p.hostname or "").lower()
        path = (p.path or "/").lower().strip("/")
    except Exception:
        return False
    if platform == "tiktok":
        if not (host in _TT_HOSTS or host.endswith(".tiktok.com")):
            return False
        if not path or path in ("en", "id", "discover", "explore", "foryou", "following", "live", "upload"):
            return False
        if path.startswith(("about", "signup", "login", "legal", "business", "community", "safety")):
            return False
        return True
    if platform == "instagram":
        if not (host in _IG_HOSTS or host.endswith(".instagram.com")):
            return False
        first = path.split("/")[0] if path else ""
        if not first or first in ("accounts", "about", "legal", "developer", "developers", "privacy", "terms", "explore"):
            return False
        return True
    return False


async def run_social_workflow(params: dict) -> dict:
    """Unified POST /api/social handler: extract TikTok/Instagram URLs OR search + enrich public posts."""
    t0 = time.perf_counter()
    urls = params.get("urls") or ([params["url"]] if params.get("url") else [])
    query = str(params.get("query") or "").strip()
    platform = str(params.get("platform") or "all").lower().strip()
    if platform not in ("all", "tiktok", "instagram"):
        platform = "all"
    limit = max(1, min(int(params.get("limit") or 6), 10))
    enrich = params.get("enrich", True) is not False
    schema = params.get("schema") if isinstance(params.get("schema"), dict) else None
    max_chars = max(500, min(int(params.get("max_chars") or 12000), 40000))

    # Mode A: Direct URL scraping (up to 8 TikTok / Instagram URLs concurrently)
    if isinstance(urls, list) and urls:
        clean_urls = [str(u).strip() for u in urls if str(u).strip()][:8]
        sem = asyncio.Semaphore(4)

        async def _one(u: str) -> dict:
            async with sem:
                plat = detect_social_platform(u)
                if not plat:
                    return {
                        "url": u,
                        "ok": False,
                        "error": "URL must be a public tiktok.com or instagram.com link",
                    }
                return await extract_social_url(u, max_chars=max_chars, timeout_s=8.0, schema=schema)

        items = await asyncio.gather(*(_one(u) for u in clean_urls))
        elapsed_s = time.perf_counter() - t0
        return {
            "mode": "extract",
            "total": len(items),
            "succeeded": sum(1 for x in items if x and x.get("ok")),
            "results": items,
            "response_time_ms": round(elapsed_s * 1000),
            "response_time": round(elapsed_s, 3),
        }

    # Mode B: Discover & enrich public TikTok / Instagram posts & profiles by keyword
    if not query:
        raise ValueError("Provide 'urls' (TikTok/Instagram links) or 'query' for /api/social")

    from .search import run_web_search

    platforms = ["tiktok", "instagram"] if platform == "all" else [platform]

    async def _discover_one(plat: str) -> list[dict]:
        dom = "tiktok.com" if plat == "tiktok" else "instagram.com"
        sr = await run_web_search(
            {
                "query": f"site:{dom} {query}",
                "topic": "social",
                "max_results": limit + 2,
                "include_answer": False,
                "include_images": False,
                "include_knowledge": False,
                "use_cache": params.get("use_cache", True) is not False,
            }
        )
        out = []
        for r in sr.get("results") or []:
            if _is_useful_social_url(r.get("url") or "", plat):
                out.append({**r, "social_platform": plat})
        return out[:limit]

    found_lists = await asyncio.gather(*(_discover_one(p) for p in platforms))
    merged: list[dict] = []
    seen_u: set[str] = set()
    # Interleave platforms fairly when platform="all"
    max_len = max((len(lst) for lst in found_lists), default=0)
    for i in range(max_len):
        for lst in found_lists:
            if i < len(lst):
                u = lst[i]["url"]
                if u not in seen_u:
                    seen_u.add(u)
                    merged.append(lst[i])
    merged = merged[:limit]

    # Enrich top 4 hits concurrently (reusing any live social_data already attached by topic="social" unless schema is needed)
    enriched_count = 0
    if enrich and merged:
        enrich_n = min(4, len(merged))
        need_idxs = []
        for idx_m in range(enrich_n):
            item_m = merged[idx_m]
            if item_m.get("social_data"):
                enriched_count += 1
                if schema and not item_m.get("extracted_json"):
                    item_m["extracted_json"] = _fill_social_schema(
                        item_m["social_data"], schema, item_m.get("url") or "", item_m.get("title") or ""
                    )
            else:
                need_idxs.append(idx_m)
        if need_idxs:
            ext_list = await asyncio.gather(
                *(
                    extract_social_url(
                        merged[idx_m]["url"],
                        max_chars=4000,
                        timeout_s=5.5,
                        schema=schema,
                        fallback_title=merged[idx_m].get("title") or "",
                        fallback_snippet=merged[idx_m].get("snippet") or "",
                    )
                    for idx_m in need_idxs
                )
            )
            for idx_m, ext in zip(need_idxs, ext_list):
                if ext and ext.get("ok"):
                    enriched_count += 1
                    merged[idx_m]["social_data"] = ext.get("social_data")
                    merged[idx_m]["rich_snippet"] = ext.get("rich_snippet")
                    merged[idx_m]["og_image"] = ext.get("og_image") or merged[idx_m].get("image_url")
                    merged[idx_m]["markdown"] = ext.get("markdown")
                    if ext.get("extracted_json"):
                        merged[idx_m]["extracted_json"] = ext["extracted_json"]
                    if ext.get("excerpt") and len(ext["excerpt"]) > len(merged[idx_m].get("snippet") or ""):
                        merged[idx_m]["snippet"] = ext["excerpt"]

    elapsed_s = time.perf_counter() - t0
    return {
        "mode": "search",
        "query": query,
        "platform": platform,
        "total": len(merged),
        "enriched": enriched_count,
        "results": merged,
        "response_time_ms": round(elapsed_s * 1000),
        "response_time": round(elapsed_s, 3),
    }
