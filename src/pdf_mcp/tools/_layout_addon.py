"""Run the opt-in table add-on on pages a tool call already has open.

Shared by pdf_read_pages (one page at a time, inside its page loop) and
pdf_search's table context (its candidate pages, capped). Every call runs
under the caller's pdf_access; between pages that run inference it yields
the lock so waiting calls get a turn. Only a successful inference is
cached ([] included); a download in progress, a failure, a page with no
text layer or a page past the cap is reported and never cached.
"""

from __future__ import annotations

import time
from typing import Any

from .. import _core, layout_tables, model_store, reread_models
from ..concurrency import yield_pdf_access
from ..reread_ink import DPI as REREAD_DPI
from ..reread_page import page_factor

#: pdf_search runs the add-on on at most this many pages per call.
ADDON_SEARCH_PAGE_CAP = 3


#: Shown with every re-read table.
REREAD_NOTE = (
    "Numeric cells were re-read from the page image; other cells keep the stored "
    "text. A 'confirmed' value passed the available cross-checks but can still "
    "be wrong. Check 'unconfirmed' values against the page before relying on "
    "them."
)


def _entry(
    tables: list[dict[str, Any]],
    status: str,
    reason: str | None,
    t0: float,
    reread: str | None = None,
) -> dict[str, Any]:
    out = {
        "tables": tables,
        "status": status,
        "reason": reason,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    if reread:
        out["reread"] = reread
    return out


def _with_reread(
    tables: list[dict[str, Any]], rereads: list[dict[str, Any] | None]
) -> list[dict[str, Any]]:
    """New table dicts, each with its re-read (and the note) when it has one."""
    out = []
    for table, again in zip(tables, rereads):
        out.append(
            {**table, "reread": {**again, "note": REREAD_NOTE}} if again else table
        )
    return out


def _noted(tables: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Tables only the re-read found, each re-read carrying the note."""
    return [{**t, "reread": {**t["reread"], "note": REREAD_NOTE}} for t in tables if t]


def _reread_request(
    local_path: str, page: Any, n: int, width: float, height: float, models: str
) -> dict[str, Any]:
    """The page's grey render and reader settings for the worker."""
    from ..backend.raster import render_page
    from ..extractor import find_tesseract

    dpi = max(1, int(round(REREAD_DPI * page_factor(width, height))))
    grey = render_page(local_path, n, dpi=dpi, grayscale=True).convert("L")
    rot = page.rotation % 360
    if rot:
        grey = grey.rotate(rot, expand=True)
    return {
        "size": grey.size,
        "data": grey.tobytes(),
        "factor": dpi / REREAD_DPI,
        "models": models,
        "tesseract": find_tesseract(),
    }


def table_model_field(entry: dict[str, Any]) -> dict[str, Any]:
    """The page-level `table_model` object of a response."""
    out: dict[str, Any] = {"status": entry["status"], "seconds": entry["seconds"]}
    if entry["reason"]:
        out["reason"] = entry["reason"]
    if entry.get("reread"):
        out["reread"] = entry["reread"]
    return out


class AddonCall:
    """State one tool call shares across its add-on pages.

    pdf_read_pages asks for one page at a time, so the model check, the
    lock yield and the failure bound live here rather than in one
    layout_tables_for_pages call (final review, 2026-12-13).
    """

    def __init__(self) -> None:
        self.model: tuple[str, Any] | None = None
        self.readers: tuple[str, Any] | None = None
        self.attempts = 0
        self.failed: str | None = None

    def ensure(self) -> tuple[str, Any]:
        if self.model is None:
            self.model = model_store.ensure()
        return self.model

    def ensure_readers(self) -> tuple[str, Any]:
        if self.readers is None:
            self.readers = reread_models.ensure()
        return self.readers


def layout_tables_for_pages(
    local_path: str,
    doc: Any,
    page_nums: list[int],
    cache: Any,
    *,
    cap: int | None = None,
    page_sources: dict[int, str] | None = None,
    call: AddonCall | None = None,
    reread_pages: set[int] | None = None,
) -> dict[int, dict[str, Any]]:
    """{page: {tables, status, reason, seconds}}; {} when the add-on is off.

    status: ran | cached | downloading | unavailable | skipped_cap |
    no_text_layer | ocr_page. ``cap`` counts inference attempts, failed
    ones included; after the worker dies or times out, the rest of the
    call's pages are reported unavailable without running.

    Pages in ``reread_pages`` (scans with a text layer) also get their
    tables' numeric cells re-read when the re-read is switched on; an entry
    then carries ``reread``: ran | cached | downloading | unavailable.
    """
    if not _core.TABLE_ADDON:
        return {}
    call = call or AddonCall()
    state, detail = call.ensure()
    mid = model_store.model_id()
    out: dict[int, dict[str, Any]] = {}
    for n in page_nums:
        t0 = time.perf_counter()
        again: str | None = None  # the reader models directory when re-reading
        again_state: str | None = None
        rkey = ""
        if _core.TABLE_REREAD and reread_pages and n in reread_pages:
            again_state, readers_dir = call.ensure_readers()
            rkey = reread_models.cache_key(mid)
            if again_state == "ready":
                again = str(readers_dir)
        # A page whose text is not the PDF's own: the add-on has no stored
        # text to build tables from, so only the re-read can find any.
        bare: tuple[str, str] | None = None
        if page_sources and page_sources.get(n) == "ocr":
            bare = ("ocr_page", "the table add-on reads the text layer only")
            if not again:
                out[n] = _entry([], *bare, t0, again_state)
                continue
        cached = None if bare else cache.get_layout_tables(local_path, n, mid)
        if cached is not None:
            rereads = cache.get_reread_tables(local_path, n, rkey) if rkey else None
            if rereads is not None and len(rereads) >= len(cached):
                # Entries past the add-on's own tables are whole tables the
                # re-read found on a page where the add-on found none.
                found = [t for t in rereads[len(cached) :] if t]
                out[n] = _entry(
                    _with_reread(cached, rereads) + _noted(found),
                    "cached",
                    None,
                    t0,
                    "cached",
                )
                continue
            capped = cap is not None and call.attempts >= cap
            if not again or state != "ready" or call.failed or capped:
                out[n] = _entry(cached, "cached", None, t0, again_state)
                continue
        if state != "ready":
            out[n] = _entry([], state, detail, t0)
            continue
        if call.failed:
            out[n] = _entry(
                [],
                "unavailable",
                f"the table models failed earlier in this call: {call.failed}",
                t0,
            )
            continue
        if cap is not None and call.attempts >= cap:
            out[n] = _entry(
                [],
                "skipped_cap",
                f"the table add-on runs on at most {cap} pages per search; "
                "read this page with pdf_read_pages for its tables",
                t0,
            )
            continue
        try:
            page = doc[n]
            words = [] if bare else page.get_text("words")
            if not words:
                bare = bare or ("no_text_layer", "this page has no text layer")
                if not again:
                    out[n] = _entry([], *bare, t0, again_state)
                    continue
                kept = cache.get_reread_tables(local_path, n, rkey)
                if kept is not None:
                    out[n] = _entry(_noted(kept), *bare, t0, "cached")
                    continue
            if call.attempts:
                yield_pdf_access()
            call.attempts += 1
            image = (
                page.get_pixmap(dpi=int(72 * layout_tables.SCALE))
                .to_pil()
                .convert("RGB")
            )
            # Words are in the unrotated frame, the render is rotated: turn
            # the render back so cells, bboxes and search hits share a frame.
            rot = page.rotation % 360
            if rot:
                image = image.rotate(rot, expand=True)
            r = page.rect
            w, h = (
                (r.y1 - r.y0, r.x1 - r.x0)
                if rot in (90, 270)
                else (
                    r.x1 - r.x0,
                    r.y1 - r.y0,
                )
            )
            # In a recycled child process: in-process onnxruntime memory
            # grows without bound over many pages.
            request = (
                _reread_request(local_path, page, n, w, h, again) if again else None
            )
            tables = layout_tables.extract_page_isolated(
                image, words, (0.0, 0.0, w, h), str(detail), request
            )
        except Exception as exc:  # noqa: BLE001 - the add-on is optional
            if isinstance(exc, layout_tables.WorkerFailed):
                call.failed = str(exc)
            if cached is not None:  # only the re-read failed: keep the tables
                out[n] = _entry(cached, "cached", None, t0, "unavailable")
                continue
            out[n] = _entry(
                [], "unavailable", f"the table add-on failed on this page: {exc}", t0
            )
            continue
        if bare:  # nothing of the add-on's own to cache for this page
            only: list[dict[str, Any] | None] = [*tables]
            cache.save_reread_tables(local_path, n, rkey, only)
            out[n] = _entry(_noted(only), *bare, t0, "ran")
            continue
        found = [t for t in tables if t.get("reread_only")]
        tables = [t for t in tables if not t.get("reread_only")]
        rereads = [t.pop("reread", None) for t in tables]
        cache.save_layout_tables(local_path, n, mid, tables)
        if again:
            cache.save_reread_tables(local_path, n, rkey, rereads + found)
            again_state = "ran"
        out[n] = _entry(
            _with_reread(tables, rereads) + _noted(found),
            "ran",
            None,
            t0,
            again_state,
        )
    return out
