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

from .. import _core, layout_tables, model_store
from ..concurrency import yield_pdf_access

#: pdf_search runs the add-on on at most this many pages per call.
ADDON_SEARCH_PAGE_CAP = 3


def _entry(
    tables: list[dict[str, Any]], status: str, reason: str | None, t0: float
) -> dict[str, Any]:
    return {
        "tables": tables,
        "status": status,
        "reason": reason,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def table_model_field(entry: dict[str, Any]) -> dict[str, Any]:
    """The page-level `table_model` object of a response."""
    out: dict[str, Any] = {"status": entry["status"], "seconds": entry["seconds"]}
    if entry["reason"]:
        out["reason"] = entry["reason"]
    return out


class AddonCall:
    """State one tool call shares across its add-on pages.

    pdf_read_pages asks for one page at a time, so the model check, the
    lock yield and the failure bound live here rather than in one
    layout_tables_for_pages call (final review, 2026-12-13).
    """

    def __init__(self) -> None:
        self.model: tuple[str, Any] | None = None
        self.attempts = 0
        self.failed: str | None = None

    def ensure(self) -> tuple[str, Any]:
        if self.model is None:
            self.model = model_store.ensure()
        return self.model


def layout_tables_for_pages(
    local_path: str,
    doc: Any,
    page_nums: list[int],
    cache: Any,
    *,
    cap: int | None = None,
    page_sources: dict[int, str] | None = None,
    call: AddonCall | None = None,
) -> dict[int, dict[str, Any]]:
    """{page: {tables, status, reason, seconds}}; {} when the add-on is off.

    status: ran | cached | downloading | unavailable | skipped_cap |
    no_text_layer | ocr_page. ``cap`` counts inference attempts, failed
    ones included; after the worker dies or times out, the rest of the
    call's pages are reported unavailable without running.
    """
    if not _core.TABLE_ADDON:
        return {}
    call = call or AddonCall()
    state, detail = call.ensure()
    mid = model_store.model_id()
    out: dict[int, dict[str, Any]] = {}
    for n in page_nums:
        t0 = time.perf_counter()
        if page_sources and page_sources.get(n) == "ocr":
            out[n] = _entry(
                [], "ocr_page", "the table add-on reads the text layer only", t0
            )
            continue
        cached = cache.get_layout_tables(local_path, n, mid)
        if cached is not None:
            out[n] = _entry(cached, "cached", None, t0)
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
            words = page.get_text("words")
            if not words:
                out[n] = _entry([], "no_text_layer", "this page has no text layer", t0)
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
            tables = layout_tables.extract_page_isolated(
                image, words, (0.0, 0.0, w, h), str(detail)
            )
        except Exception as exc:  # noqa: BLE001 - the add-on is optional
            if isinstance(exc, layout_tables.WorkerFailed):
                call.failed = str(exc)
            out[n] = _entry(
                [], "unavailable", f"the table add-on failed on this page: {exc}", t0
            )
            continue
        cache.save_layout_tables(local_path, n, mid, tables)
        out[n] = _entry(tables, "ran", None, t0)
    return out
