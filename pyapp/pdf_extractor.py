"""ScoutSearch C/C++ PDF-to-Markdown Extractor (v5.0).

100% C/C++ + CPython stack (zero Rust, zero AGPL):
- Uses Google Chrome's C++ PDFium engine (`pypdfium2`, 8.2 MB libpdfium.so, GLIBC 2.16)
  to read page dimensions, text rectangles, rendered font sizes, font weights,
  bookmarks/outline, and embedded image counts.
- Feeds span geometry into ScoutSearch's compiled C99 `_scoutcore.structure_pdf_page`
  (GIL-released) for 2-column XY-cut reading order, Markdown table reconstruction,
  heading hierarchy (# / ## / ###), ligature normalization, and soft-hyphen dehyphenation.
- Enforces strict concurrency (`Semaphore(2)`), page caps, and early-stop truncation
  to stay well within Cloud Run Starter Tier's 512 MiB memory budget.
"""
import asyncio
import ctypes
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlparse

import _scoutcore

_VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor"
if _VENDOR_DIR.exists() and str(_VENDOR_DIR) not in sys.path:
    sys.path.append(str(_VENDOR_DIR))

try:
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
    import pypdfium2_raw as _pdfium_raw_pkg
    _PDFIUM_AVAILABLE = True
    _LIBPDFIUM_PATH = str(Path(_pdfium_raw_pkg.__file__).resolve().parent / "libpdfium.so")
    if not Path(_LIBPDFIUM_PATH).exists():
        _LIBPDFIUM_PATH = ""
except Exception:
    pdfium = None
    pdfium_c = None
    _PDFIUM_AVAILABLE = False
    _LIBPDFIUM_PATH = ""

_PDF_SEMAPHORE = asyncio.Semaphore(2)
_MD_STRIP_RE = re.compile(r"[#*_`>|]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_DOT_LEADER_RE = re.compile(r"^[.\u2024\u2025\u2026·•_-]{3,}$")
_SINGLE_DOT_LEADER = {".", "\u2024", "\u2025", "\u2026", "·", "•"}


def pdf_runtime_status() -> dict:
    return {
        "available": _PDFIUM_AVAILABLE,
        "engine": "pypdfium2 (C++ PDFium) + _scoutcore C99 v2" + (" [direct-c-ffi]" if _LIBPDFIUM_PATH else ""),
        "license": "BSD-3 / Apache-2.0",
    }


def is_pdf_url_or_response(url: str, content_type: str = "", raw_bytes: bytes | None = None) -> bool:
    if raw_bytes and raw_bytes[:5] == b"%PDF-":
        return True
    ct = (content_type or "").lower()
    if "application/pdf" in ct or "application/x-pdf" in ct:
        return True
    try:
        parsed = urlparse(url)
        path = (parsed.path or "").lower()
        if path.endswith(".pdf"):
            return True
        host = (parsed.hostname or "").lower()
        if host.endswith("arxiv.org") and path.startswith("/pdf/"):
            return True
        if host.endswith("openreview.net") and path == "/pdf":
            return True
        if (host.endswith("biorxiv.org") or host.endswith("medrxiv.org")) and path.endswith(".full.pdf"):
            return True
        if "format=pdf" in (parsed.query or "").lower():
            return True
        return False
    except Exception:
        return False


def _strip_md_plain(md: str) -> str:
    txt = _MD_STRIP_RE.sub(" ", md)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = _MULTI_NL_RE.sub("\n\n", txt)
    return txt.strip()


def _extract_page_word_spans(tp, n_chars: int) -> list[tuple]:
    """Extract zero-duplication word/run spans with exact PDFium char boxes and dot-leader stripping."""
    if n_chars <= 0:
        return []
    full_txt = tp.get_text_range(0, n_chars) or ""
    if len(full_txt) != n_chars:
        full_txt = "".join(chr(pdfium_c.FPDFText_GetUnicode(tp, idx)) for idx in range(n_chars))

    raw_spans: list[tuple] = []
    l_c = ctypes.c_double()
    r_c = ctypes.c_double()
    b_c = ctypes.c_double()
    t_c = ctypes.c_double()
    get_box = pdfium_c.FPDFText_GetCharBox
    get_fs = pdfium_c.FPDFText_GetFontSize
    get_fw = pdfium_c.FPDFText_GetFontWeight
    get_angle = getattr(pdfium_c, "FPDFText_GetCharAngle", None)

    i = 0
    while i < n_chars:
        ch = full_txt[i]
        if ch <= " " or ch == "\xa0":
            i += 1
            continue
        start = i
        while i < n_chars and full_txt[i] > " " and full_txt[i] != "\xa0":
            i += 1
        end = i
        tok = full_txt[start:end]
        # Attach trailing PDFium soft hyphen (\x02) if immediately following token
        if i < n_chars and full_txt[i] == "\x02":
            tok = tok + "\x02"
            i += 1
        if _DOT_LEADER_RE.match(tok):
            continue
        # Drop rotated vertical/diagonal text (arXiv margin watermarks & rotated figure labels)
        if get_angle is not None:
            ang = float(get_angle(tp, start))
            if abs(ang) > 0.25:
                continue

        if not get_box(tp, start, ctypes.byref(l_c), ctypes.byref(r_c), ctypes.byref(b_c), ctypes.byref(t_c)):
            continue
        sl, sr, sb, st = l_c.value, r_c.value, b_c.value, t_c.value
        fs = float(get_fs(tp, start))
        fw = int(get_fw(tp, start))

        tok_len = end - start
        if tok_len > 1:
            if get_box(tp, end - 1, ctypes.byref(l_c), ctypes.byref(r_c), ctypes.byref(b_c), ctypes.byref(t_c)):
                el, er, eb, et = l_c.value, r_c.value, b_c.value, t_c.value
                eff_h = fs if (2.5 < fs < 80.0) else max(st - sb, 6.0)
                if (
                    abs(eb - sb) > max(eff_h * 0.65, 4.0)
                    or (er - sl) > max(tok_len * eff_h * 1.15, eff_h * 4.0)
                    or er < sl
                ):
                    sub_start = start
                    pl, pr, pb, pt = sl, sr, sb, st
                    cur_fs, cur_fw = fs, fw
                    for k in range(start + 1, end):
                        if not get_box(tp, k, ctypes.byref(l_c), ctypes.byref(r_c), ctypes.byref(b_c), ctypes.byref(t_c)):
                            continue
                        kl, kr, kb, kt = l_c.value, r_c.value, b_c.value, t_c.value
                        if abs(kb - pb) > max(eff_h * 0.55, 3.5) or (kl - pr) > max(eff_h * 0.55, 4.0) or kl < pl - eff_h:
                            sub_tok = full_txt[sub_start:k]
                            if sub_tok and not _DOT_LEADER_RE.match(sub_tok):
                                raw_spans.append((pl, pb, pr, pt, cur_fs, cur_fw, sub_tok))
                            sub_start = k
                            pl, pr, pb, pt = kl, kr, kb, kt
                            cur_fs = float(get_fs(tp, k))
                            cur_fw = int(get_fw(tp, k))
                        else:
                            if kl < pl:
                                pl = kl
                            if kr > pr:
                                pr = kr
                            if kb < pb:
                                pb = kb
                            if kt > pt:
                                pt = kt
                    sub_tok = full_txt[sub_start:end] + ("\x02" if tok.endswith("\x02") else "")
                    if sub_tok and not _DOT_LEADER_RE.match(sub_tok):
                        raw_spans.append((pl, pb, pr, pt, cur_fs, cur_fw, sub_tok))
                    continue
                if el < sl:
                    sl = el
                if er > sr:
                    sr = er
                if eb < sb:
                    sb = eb
                if et > st:
                    st = et
        raw_spans.append((sl, sb, sr, st, fs, fw, tok))

    # Strip spaced dot-leader runs (e.g. ". . . . . . . .") on the same baseline
    cleaned: list[tuple] = []
    n_sp = len(raw_spans)
    idx = 0
    while idx < n_sp:
        sp = raw_spans[idx]
        if sp[6] in _SINGLE_DOT_LEADER:
            j = idx + 1
            ref_y = 0.5 * (sp[1] + sp[3])
            while j < n_sp and raw_spans[j][6] in _SINGLE_DOT_LEADER:
                jy = 0.5 * (raw_spans[j][1] + raw_spans[j][3])
                if abs(jy - ref_y) > 4.0:
                    break
                j += 1
            if j - idx >= 3:
                idx = j
                continue
        cleaned.append(sp)
        idx += 1
    return cleaned


def _extract_page_rules(page) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Extract horizontal & vertical vector grid rules from PDFium FPDF_PAGEOBJ_PATH objects."""
    h_rules: list[tuple[float, float, float]] = []
    v_rules: list[tuple[float, float, float]] = []
    try:
        for obj in page.get_objects(max_depth=3):
            if obj.type != pdfium_c.FPDF_PAGEOBJ_PATH:
                continue
            l, b, r, t = obj.get_bounds()
            if r < l:
                l, r = r, l
            if t < b:
                b, t = t, b
            w = r - l
            h = t - b
            if w >= 18.0 and h <= 3.5:
                h_rules.append((float(l), float(0.5 * (b + t)), float(r)))
            elif h >= 12.0 and w <= 3.5:
                v_rules.append((float(0.5 * (l + r)), float(b), float(t)))
            elif w >= 18.0 and h >= 10.0:
                sc = pdfium_c.FPDFPath_CountSegments(obj)
                if 4 <= sc <= 6:
                    h_rules.append((float(l), float(b), float(r)))
                    h_rules.append((float(l), float(t), float(r)))
                    v_rules.append((float(l), float(b), float(t)))
                    v_rules.append((float(r), float(b), float(t)))
    except Exception:
        pass
    return h_rules, v_rules


def _extract_pdf_sync(
    data: bytes,
    *,
    max_chars: int = 18000,
    max_pages: int = 40,
    fallback_title: str = "",
) -> dict:
    t0 = time.perf_counter()
    if not _PDFIUM_AVAILABLE:
        return {
            "ok": False,
            "error": "PDF runtime (pypdfium2) is not installed.",
            "document_type": "pdf",
            "pdf_engine": "unavailable",
        }
    if not data or len(data) < 8:
        return {
            "ok": False,
            "error": "Empty PDF payload.",
            "document_type": "pdf",
            "pdf_engine": "pypdfium2+scoutcore-c99-v2",
        }

    max_chars = max(500, min(int(max_chars or 18000), 250000))
    max_pages = max(1, min(int(max_pages or 40), 200))

    # Primary fast path: direct C99 <-> libpdfium.so (zero Python/ctypes per-word/per-object loops)
    if _LIBPDFIUM_PATH and hasattr(_scoutcore, "extract_pdf_document_native"):
        native = _scoutcore.extract_pdf_document_native(data, max_chars, max_pages, _LIBPDFIUM_PATH)
        if native is not None:
            if not native.get("ok"):
                if native.get("encrypted_pdf"):
                    return {
                        "ok": False,
                        "encrypted_pdf": True,
                        "scanned_pdf_detected": False,
                        "document_type": "pdf",
                        "pdf_engine": "pypdfium2+scoutcore-c99-v2",
                        "error": "PDF is password-protected and requires a password to extract.",
                    }
                return {
                    "ok": False,
                    "encrypted_pdf": False,
                    "scanned_pdf_detected": False,
                    "document_type": "pdf",
                    "pdf_engine": "pypdfium2+scoutcore-c99-v2",
                    "error": f"Unable to parse PDF document (PDFium error {native.get('pdf_error_code', 0)}).",
                }

            page_count = int(native.get("page_count") or 0)
            pages_extracted = int(native.get("pages_extracted") or 0)
            meta_title = str(native.get("meta_title") or "").strip()
            meta_author = str(native.get("meta_author") or "").strip()
            headings = list(native.get("headings") or [])
            all_tables = list(native.get("tables") or [])
            total_tables = int(native.get("table_count") or len(all_tables))
            two_col_pages = int(native.get("two_column_pages") or 0)
            image_only_pages = int(native.get("image_only_pages") or 0)
            text_chars_total = int(native.get("text_chars_total") or 0)
            c_struct_ms = float(native.get("c_parse_ms") or 0.0)

            full_md = _MULTI_NL_RE.sub("\n\n", str(native.get("markdown") or "")).strip()
            scanned_detected = (text_chars_total < 40) and (image_only_pages > 0 or len(full_md) < 30)
            if scanned_detected:
                full_md = (
                    f"# {meta_title or fallback_title or 'Scanned PDF Document'}\n\n"
                    f"> **Scanned / Image-Only PDF Detected:** This PDF has **{page_count} page(s)** "
                    f"with no embedded text layer ({image_only_pages} image-only page(s) checked). "
                    "Local OCR is disabled on serverless instances to preserve speed and memory."
                )

            truncated = len(full_md) > max_chars or pages_extracted < page_count
            final_md = f"{full_md[:max_chars]}\n\n...[truncated — extracted {pages_extracted}/{page_count} pages]" if len(full_md) > max_chars else full_md
            plain = _strip_md_plain(final_md)
            title = meta_title or (headings[0] if headings else "") or fallback_title or "PDF Document"
            excerpt = plain[:300].strip()
            word_count = len(plain.split())
            parse_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            return {
                "ok": True,
                "document_type": "pdf",
                "pdf_engine": "pypdfium2+scoutcore-c99-v2",
                "title": title[:180],
                "author": meta_author[:120],
                "excerpt": excerpt[:320],
                "markdown": final_md,
                "text": plain,
                "headings": headings[:20],
                "tables": all_tables,
                "page_count": page_count,
                "pages_extracted": pages_extracted,
                "table_count": total_tables,
                "two_column_pages": two_col_pages,
                "scanned_pdf_detected": scanned_detected,
                "encrypted_pdf": False,
                "word_count": word_count,
                "char_count": len(final_md),
                "pdf_bytes": len(data),
                "truncated": truncated,
                "c_parse_ms": round(c_struct_ms, 2),
                "pdf_parse_ms": parse_ms,
            }

    try:
        doc = pdfium.PdfDocument(data)
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "password" in low or "encrypt" in low:
            return {
                "ok": False,
                "encrypted_pdf": True,
                "scanned_pdf_detected": False,
                "document_type": "pdf",
                "pdf_engine": "pypdfium2+scoutcore-c99",
                "error": "PDF is password-protected and requires a password to extract.",
            }
        return {
            "ok": False,
            "encrypted_pdf": False,
            "scanned_pdf_detected": False,
            "document_type": "pdf",
            "pdf_engine": "pypdfium2+scoutcore-c99",
            "error": f"Unable to parse PDF document: {msg[:160]}",
        }

    try:
        page_count = len(doc)
        meta = {}
        try:
            meta = doc.get_metadata_dict() or {}
        except Exception:
            meta = {}

        meta_title = str(meta.get("Title") or "").strip()
        meta_author = str(meta.get("Author") or "").strip()

        toc_headings: list[str] = []
        try:
            for item in doc.get_toc():
                t = str(getattr(item, "title", "") or "").strip()
                if t and t not in toc_headings:
                    toc_headings.append(t[:120])
                if len(toc_headings) >= 24:
                    break
        except Exception:
            pass

        pages_to_scan = min(page_count, max_pages)
        md_parts: list[str] = []
        headings: list[str] = []
        seen_headings: set[str] = set()
        all_tables: list[dict] = []
        total_tables = 0
        two_col_pages = 0
        image_only_pages = 0
        text_chars_total = 0
        acc_md_len = 0
        pages_extracted = 0
        body_font_size = 0.0
        c_struct_ms = 0.0

        for pidx in range(pages_to_scan):
            page = doc[pidx]
            tp = None
            try:
                pw, ph = page.get_size()
                tp = page.get_textpage()
                n_chars = tp.count_chars()

                if n_chars < 15:
                    has_img = False
                    try:
                        for obj in page.get_objects(max_depth=2):
                            if obj.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
                                has_img = True
                                break
                    except Exception:
                        pass
                    if has_img:
                        image_only_pages += 1
                    pages_extracted += 1
                    continue

                text_chars_total += n_chars

                # Fast path for extreme CAD / dense vector maps (>45,000 chars on a single page)
                if n_chars > 45000:
                    raw_txt = (tp.get_text_bounded() or "").replace("\r\n", "\n").replace("\x02\n", "").replace("\x02", "")
                    clean_txt = _MULTI_NL_RE.sub("\n\n", raw_txt).strip()
                    if clean_txt:
                        md_parts.append(clean_txt)
                        acc_md_len += len(clean_txt) + 2
                else:
                    spans = _extract_page_word_spans(tp, n_chars)
                    h_rules, v_rules = _extract_page_rules(page)

                    tc0 = time.perf_counter()
                    structured = _scoutcore.structure_pdf_page(
                        spans, float(pw), float(ph), float(body_font_size), h_rules, v_rules
                    )
                    c_struct_ms += (time.perf_counter() - tc0) * 1000.0

                    if body_font_size <= 2.0 and structured.get("body_font_size", 0.0) > 4.0:
                        body_font_size = float(structured["body_font_size"])
                    if structured.get("two_column"):
                        two_col_pages += 1
                    page_tables = structured.get("tables") or []
                    for tbl in page_tables:
                        if isinstance(tbl, dict) and len(all_tables) < 60:
                            tbl_copy = dict(tbl)
                            tbl_copy["page"] = pidx + 1
                            all_tables.append(tbl_copy)
                    total_tables += int(structured.get("table_count") or len(page_tables))
                    for h in structured.get("headings") or []:
                        hl = h.strip()
                        if hl and hl.lower() not in seen_headings and len(headings) < 24:
                            seen_headings.add(hl.lower())
                            headings.append(hl[:140])

                    page_md = (structured.get("markdown") or "").strip()
                    if page_md:
                        md_parts.append(page_md)
                        acc_md_len += len(page_md) + 2

                pages_extracted += 1
                if acc_md_len >= max_chars + 1200:
                    break
            finally:
                if tp is not None:
                    try:
                        tp.close()
                    except Exception:
                        pass
                try:
                    page.close()
                except Exception:
                    pass

        # Merge TOC headings if layout detected fewer headings
        if len(headings) < 4 and toc_headings:
            for th in toc_headings:
                if th.lower() not in seen_headings and len(headings) < 24:
                    seen_headings.add(th.lower())
                    headings.append(th)

        full_md = _MULTI_NL_RE.sub("\n\n", "\n\n".join(md_parts)).strip()
        scanned_detected = (text_chars_total < 40) and (image_only_pages > 0 or len(full_md) < 30)

        if scanned_detected:
            full_md = (
                f"# {meta_title or fallback_title or 'Scanned PDF Document'}\n\n"
                f"> **Scanned / Image-Only PDF Detected:** This PDF has **{page_count} page(s)** "
                f"with no embedded text layer ({image_only_pages} image-only page(s) checked). "
                "Local OCR is disabled on serverless instances to preserve speed and memory."
            )

        truncated = len(full_md) > max_chars or pages_extracted < page_count
        final_md = f"{full_md[:max_chars]}\n\n...[truncated — extracted {pages_extracted}/{page_count} pages]" if len(full_md) > max_chars else full_md
        plain = _strip_md_plain(final_md)
        title = meta_title or (headings[0] if headings else "") or fallback_title or "PDF Document"
        excerpt = plain[:300].strip()
        word_count = len(plain.split())
        parse_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "ok": True,
            "document_type": "pdf",
            "pdf_engine": "pypdfium2+scoutcore-c99-v2",
            "title": title[:180],
            "author": meta_author[:120],
            "excerpt": excerpt[:320],
            "markdown": final_md,
            "text": plain,
            "headings": headings[:20],
            "tables": all_tables,
            "page_count": page_count,
            "pages_extracted": pages_extracted,
            "table_count": total_tables,
            "two_column_pages": two_col_pages,
            "scanned_pdf_detected": scanned_detected,
            "encrypted_pdf": False,
            "word_count": word_count,
            "char_count": len(final_md),
            "pdf_bytes": len(data),
            "truncated": truncated,
            "c_parse_ms": round(c_struct_ms, 2),
            "pdf_parse_ms": parse_ms,
        }
    finally:
        try:
            doc.close()
        except Exception:
            pass


async def extract_pdf_bytes(
    data: bytes,
    *,
    max_chars: int = 18000,
    max_pages: int = 40,
    fallback_title: str = "",
) -> dict:
    async with _PDF_SEMAPHORE:
        return await asyncio.to_thread(
            _extract_pdf_sync,
            data,
            max_chars=max_chars,
            max_pages=max_pages,
            fallback_title=fallback_title,
        )
