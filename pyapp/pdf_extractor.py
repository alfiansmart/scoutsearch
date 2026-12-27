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
    _PDFIUM_AVAILABLE = True
except Exception:
    pdfium = None
    pdfium_c = None
    _PDFIUM_AVAILABLE = False

_PDF_SEMAPHORE = asyncio.Semaphore(2)
_MD_STRIP_RE = re.compile(r"[#*_`>|]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def pdf_runtime_status() -> dict:
    return {
        "available": _PDFIUM_AVAILABLE,
        "engine": "pypdfium2 (C++ PDFium) + _scoutcore C99",
        "license": "BSD-3 / Apache-2.0",
    }


def is_pdf_url_or_response(url: str, content_type: str = "", raw_bytes: bytes | None = None) -> bool:
    if raw_bytes and raw_bytes[:5] == b"%PDF-":
        return True
    ct = (content_type or "").lower()
    if "application/pdf" in ct or "application/x-pdf" in ct:
        return True
    try:
        path = (urlparse(url).path or "").lower()
        return path.endswith(".pdf")
    except Exception:
        return False


def _strip_md_plain(md: str) -> str:
    txt = _MD_STRIP_RE.sub(" ", md)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = _MULTI_NL_RE.sub("\n\n", txt)
    return txt.strip()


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
            "pdf_engine": "pypdfium2+scoutcore-c99",
        }

    max_chars = max(500, min(int(max_chars or 18000), 60000))
    max_pages = max(1, min(int(max_pages or 40), 60))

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
                n_rects = tp.count_rects()

                if n_chars < 15:
                    # Check if this page contains raster images (scanned PDF detection)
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

                # Fast path for extreme vector/CAD pages (>1500 tiny rects)
                if n_rects <= 0 or n_rects > 1500:
                    raw_txt = (tp.get_text_bounded() or "").replace("\r\n", "\n").replace("\x02\n", "").replace("\x02", "")
                    clean_txt = _MULTI_NL_RE.sub("\n\n", raw_txt).strip()
                    if clean_txt:
                        md_parts.append(clean_txt)
                        acc_md_len += len(clean_txt) + 2
                else:
                    spans = []
                    for ri in range(n_rects):
                        l, b, r, t = tp.get_rect(ri)
                        txt = tp.get_text_bounded(l, b, r, t)
                        if not txt or not txt.strip():
                            continue
                        cx = (l + min(r, l + 10.0)) * 0.5
                        cy = (b + t) * 0.5
                        ci = pdfium_c.FPDFText_GetCharIndexAtPos(tp, cx, cy, 8.0, 8.0)
                        if ci >= 0:
                            fs = float(pdfium_c.FPDFText_GetFontSize(tp, ci))
                            fw = int(pdfium_c.FPDFText_GetFontWeight(tp, ci))
                        else:
                            fs = float(t - b)
                            fw = 400
                        spans.append((float(l), float(b), float(r), float(t), fs, fw, txt))

                    tc0 = time.perf_counter()
                    structured = _scoutcore.structure_pdf_page(spans, float(pw), float(ph), float(body_font_size))
                    c_struct_ms += (time.perf_counter() - tc0) * 1000.0

                    if body_font_size <= 2.0 and structured.get("body_font_size", 0.0) > 4.0:
                        body_font_size = float(structured["body_font_size"])
                    if structured.get("two_column"):
                        two_col_pages += 1
                    total_tables += int(structured.get("table_count") or 0)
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
            "pdf_engine": "pypdfium2+scoutcore-c99",
            "title": title[:180],
            "author": meta_author[:120],
            "excerpt": excerpt[:320],
            "markdown": final_md,
            "text": plain,
            "headings": headings[:20],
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
