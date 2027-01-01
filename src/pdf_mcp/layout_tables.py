"""Opt-in table add-on: Heron finds tables, TATR splits rows and columns.

Pure logic over onnxruntime, numpy and Pillow (no torch). The caller renders
the page at SCALE and passes its words in PDF points, in the same frame as
the image; this module never opens a PDF. Ported from the benchmark harness
that measured the add-on, with its hard-coded /2 replaced by SCALE.

Models: Heron (docling-project/docling-layout-heron rev 8f39ad3c,
Apache-2.0) and TATR structure v1.1-all (rev 7587a7ef, MIT), exported to
ONNX opset 17. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import re
import statistics
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .extractor import _columns_reliable

#: Bump when thresholds, header resolution or the output shape change: it
#: keys the page_layout_tables cache rows.
LAYOUT_TABLE_VERSION = 2

SCALE = 2.0
PAD = 30
HERON_SIZE = 640
HERON_TOPK = 300
HERON_TABLE = 8
HERON_T = 0.5
TATR_EDGE = 1000
TATR_T = 0.5
#: TATR v1.1-all id2label (checked at rev 7587a7ef).
TATR_COLUMN, TATR_ROW, TATR_HEADER = 1, 2, 3
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_YEAR = re.compile(r"\b20\d{2}\b")
_DIGIT = re.compile(r"\d")
_LETTER = re.compile(r"[^\W\d_]")

Word = Sequence[Any]  # (x0, y0, x1, y1, text, ...) in PDF points


class Sessions:
    """The two ONNX sessions, loaded once per models directory."""

    _lock = threading.Lock()
    _instances: dict[str, "Sessions"] = {}

    def __init__(self, models_dir: str) -> None:
        import onnxruntime as ort  # type: ignore[import-untyped]

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 4
        root = Path(models_dir)
        cpu = ["CPUExecutionProvider"]
        self._heron = ort.InferenceSession(str(root / "heron.onnx"), opt, providers=cpu)
        self._tatr = ort.InferenceSession(
            str(root / "tatr_structure.onnx"), opt, providers=cpu
        )

    @classmethod
    def get(cls, models_dir: str) -> "Sessions":
        with cls._lock:
            if models_dir not in cls._instances:
                cls._instances[models_dir] = cls(models_dir)
            return cls._instances[models_dir]

    def heron(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, boxes = self._heron.run(None, {"pixel_values": x})
        return logits, boxes

    def tatr(
        self, x: np.ndarray, crop_size: tuple[int, int], crop_offset: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        # crop_size / crop_offset are for test stubs; the model needs only x.
        logits, boxes = self._tatr.run(None, {"pixel_values": x})
        return logits, boxes


def _cxcywh_to_xyxy(b: np.ndarray, w: float, h: float) -> np.ndarray:
    cx, cy, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack(
        [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
        axis=1,
    )


def heron_table_queries(logits: np.ndarray) -> list[int]:
    """Indices of the Heron queries kept as tables (the parity criterion)."""
    scores = 1 / (1 + np.exp(-logits[0]))
    flat = scores.reshape(-1)
    top = np.argsort(-flat)[:HERON_TOPK]
    q, lab, sc = top // scores.shape[1], top % scores.shape[1], flat[top]
    return sorted(q[(lab == HERON_TABLE) & (sc > HERON_T)].tolist())


def find_tables(image: Any, sessions: Any) -> list[list[float]]:
    """Table boxes in image pixels."""
    x = np.asarray(image.resize((HERON_SIZE, HERON_SIZE)), dtype=np.float32) / 255.0
    logits, boxes = sessions.heron(x.transpose(2, 0, 1)[None])
    keep = heron_table_queries(logits)
    xyxy = _cxcywh_to_xyxy(boxes[0][keep], image.width, image.height)
    return [[float(v) for v in b] for b in xyxy]


def _detr_size(w: int, h: int, edge: int = TATR_EDGE) -> tuple[int, int]:
    size = edge
    mn, mx = min(w, h), max(w, h)
    if mx / mn * size > edge:
        size = int(round(edge * mn / mx))
    if (h <= w and h == size) or (w <= h and w == size):
        return w, h
    return (size, int(size * h / w)) if w < h else (int(size * w / h), size)


def structure(
    crop: Any, sessions: Any, crop_offset: tuple[int, int]
) -> list[tuple[int, list[float]]]:
    """(label, box in crop pixels) for TATR columns, rows and header rows."""
    ow, oh = _detr_size(crop.width, crop.height)
    x = np.asarray(crop.resize((ow, oh)), dtype=np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    logits, boxes = sessions.tatr(x, (crop.width, crop.height), crop_offset)
    e = np.exp(logits[0] - logits[0].max(-1, keepdims=True))
    prob = (e / e.sum(-1, keepdims=True))[:, :-1]
    lab, sc = prob.argmax(-1), prob.max(-1)
    xyxy = _cxcywh_to_xyxy(boxes[0], crop.width, crop.height)
    wanted = {TATR_COLUMN, TATR_ROW, TATR_HEADER}
    return [
        (int(label), [float(v) for v in box])
        for label, box, score in zip(lab, xyxy, sc)
        if score > TATR_T and int(label) in wanted
    ]


def _dedupe(boxes: list[list[float]], axis: str) -> list[list[float]]:
    """Drop boxes overlapping a kept one by more than half the smaller span."""
    lo_i, hi_i = (1, 3) if axis == "y" else (0, 2)
    keep: list[list[float]] = []
    for b in boxes:
        lo, hi = b[lo_i], b[hi_i]
        if all(
            max(0.0, min(hi, k[hi_i]) - max(lo, k[lo_i]))
            <= 0.5 * min(hi - lo, k[hi_i] - k[lo_i])
            for k in keep
        ):
            keep.append(b)
    return sorted(keep, key=lambda b: b[lo_i])


def _text_lines(words: Sequence[Word], top: float, bottom: float) -> list[list[Word]]:
    """Words whose centre lies in [top, bottom], grouped into text lines.

    A word joins the current line when its centre is within 40% of the median
    word height of the line's first word, so one printed line stays together
    even when its words' baselines differ by a point.
    """
    inside = sorted(
        (w for w in words if top <= (w[1] + w[3]) / 2 <= bottom),
        key=lambda w: (w[1] + w[3]) / 2,
    )
    if not inside:
        return []
    heights = sorted(w[3] - w[1] for w in inside)
    tol = 0.4 * heights[len(heights) // 2]
    lines: list[list[Word]] = []
    for w in inside:
        cy = (w[1] + w[3]) / 2
        if lines and cy - (lines[-1][0][1] + lines[-1][0][3]) / 2 <= tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    return lines


_NIL = {"—", "–", "-", "$", "%"}
_NUMERIC = re.compile(r"^[$(]*-?[\d,.]*\d[\d,.]*%?\)?$")


def _is_value_line(line: list[Word], cols_pt: list[tuple[float, float]]) -> bool:
    """A line printing a row's values: numbers or nil dashes in two or more
    value columns (the only value column of a two-column table), and mostly
    numbers there. A wrapped label or description holds a few rates or years
    among words, so it is not one."""
    hit, numeric, total = set(), 0, 0
    for w in line:
        cx = (w[0] + w[2]) / 2
        j = next((j for j, (a, z) in enumerate(cols_pt) if a <= cx <= z), None)
        if not j:
            continue
        for tok in str(w[4]).split():
            total += 1
            if tok in _NIL or _NUMERIC.match(tok):
                numeric += 1
                if tok not in ("$", "%"):
                    hit.add(j)
    enough = len(hit) >= 2 or (len(cols_pt) == 2 and len(hit) == 1)
    return enough and numeric * 2 >= total


def _row_for_line(line: list[Word], rows_pt: list[tuple[float, float]]) -> int:
    """The row whose centre is nearest the line's centre, preferring rows that
    contain it, so overlapping boxes never split or drop a line."""
    cy = sum((w[1] + w[3]) / 2 for w in line) / len(line)
    containing = [i for i, (a, z) in enumerate(rows_pt) if a <= cy <= z]
    pool = containing or range(len(rows_pt))
    return min(pool, key=lambda i: abs((rows_pt[i][0] + rows_pt[i][1]) / 2 - cy))


def _year_row(row: list[str]) -> bool:
    """>= 2 cells that each name exactly one year: a year header row."""
    return sum(len(_YEAR.findall(c)) == 1 for c in row) >= 2


def _col_of(w: Word, cols_pt: list[tuple[float, float]]) -> int | None:
    cx = (w[0] + w[2]) / 2
    return next((j for j, (a, z) in enumerate(cols_pt) if a <= cx <= z), None)


def _header_cells(line: list[Word], cols_pt: list[tuple[float, float]]) -> list[str]:
    """One line as header cells, with a spanning phrase in every column it
    covers.

    Words closer than 0.8 x their height form one phrase. A phrase whose
    words fall in two or more columns, and that is neither numbers side by
    side nor the same words repeated per column, is a spanning label ("As of
    December 31," over two year columns): each column it touches gets the
    whole phrase.
    """
    ws = sorted(line, key=lambda w: w[0])
    gap = 0.8 * statistics.median(float(w[3]) - float(w[1]) for w in ws)
    phrases: list[list[Word]] = [[ws[0]]]
    for w in ws[1:]:
        if float(w[0]) - float(phrases[-1][-1][2]) > gap:
            phrases.append([w])
        else:
            phrases[-1].append(w)
    cells = ["" for _ in cols_pt]
    for ph in phrases:
        hit = [(_col_of(w, cols_pt), str(w[4])) for w in ph]
        cols = sorted({j for j, _ in hit if j is not None})
        pieces = [" ".join(t for j2, t in hit if j2 == j) for j in cols]
        spans = len(cols) >= 2 and len(set(pieces)) > 1
        if spans and any(_LETTER.search(p) and not _DIGIT.search(p) for p in pieces):
            text = " ".join(t for _, t in hit)
            for j in range(cols[0], cols[-1] + 1):
                cells[j] = (cells[j] + " " + text).strip()
        else:
            for col, t in hit:
                if col is not None:
                    cells[col] = (cells[col] + " " + t).strip()
    return cells


def resolve_header(
    grid: list[list[str]],
    header_rows: list[int],
    header_grid: list[list[str]] | None = None,
) -> tuple[list[str], list[list[str]], list[int]]:
    """(header, body, body row indices into grid).

    TATR's own column-header rows win when it found any at the top of the
    table; otherwise the first year row and everything above it (the
    measured rule); otherwise the first row, as the native finder does.
    header_grid, when given, supplies the header text (spanning phrases
    spread, see _header_cells); grid decides where the header ends.
    """
    if not grid:
        return [], [], []
    top = 0
    while top in header_rows:
        top += 1
    if top == 0:
        top = next((i + 1 for i, r in enumerate(grid) if _year_row(r)), 1)
    ncols = len(grid[0])
    src = grid if header_grid is None else header_grid
    header = [
        " / ".join(src[r][c] for r in range(top) if src[r][c]) for c in range(ncols)
    ]
    return header, grid[top:], list(range(top, len(grid)))


# A table Heron boxes but scores under another label (issue #117). Used only
# for the re-read, and only on a page where Heron keeps no table at all.
MISSED_T = 0.10
MISSED_NUMBER_SHARE = 0.5
MISSED_NUMBER_LINES = 3


def _number_like(text: str) -> bool:
    text = str(text).strip()
    return bool(text) and 2 * sum(c.isdigit() for c in text) >= len(text)


def find_missed_table(
    image: Any, words: Sequence[Word], sessions: Any
) -> list[list[float]]:
    """Heron's best table-scored box that the stored text says holds numbers.

    At least half the words inside are numbers and at least three lines hold
    three or more numbers. At most one box, in image pixels.
    """
    x = np.asarray(image.resize((HERON_SIZE, HERON_SIZE)), dtype=np.float32) / 255.0
    logits, boxes = sessions.heron(x.transpose(2, 0, 1)[None])
    scores = (1 / (1 + np.exp(-logits[0])))[:, HERON_TABLE]
    xyxy = _cxcywh_to_xyxy(boxes[0], image.width, image.height)
    for q in np.argsort(-scores):
        if scores[q] < MISSED_T:
            break
        box = [float(v) for v in xyxy[q]]
        pt = [v / SCALE for v in box]
        inside = [
            w
            for w in words
            if pt[0] <= (w[0] + w[2]) / 2 <= pt[2]
            and pt[1] <= (w[1] + w[3]) / 2 <= pt[3]
        ]
        numbers = sum(_number_like(str(w[4])) for w in inside)
        if not inside or numbers < MISSED_NUMBER_SHARE * len(inside):
            continue
        lines = _text_lines(inside, pt[1], pt[3])
        full = sum(sum(_number_like(str(w[4])) for w in ln) >= 3 for ln in lines)
        if full >= MISSED_NUMBER_LINES:
            return [box]
    return []


def _reread_only(
    box: Sequence[float],
    cols_pt: list[tuple[float, float]],
    reread: Any,
    why: str,
) -> dict[str, Any] | None:
    """A table that exists only as its re-read: header and rows are its text."""
    if reread is None:
        return None
    try:
        again = reread([v / SCALE for v in box], cols_pt)
    except Exception:  # noqa: BLE001 - the re-read is an extra
        return None
    if not again or len(again["cells"]) < 2:
        return None
    header, body = again["cells"][0], again["cells"][1:]
    return {
        "bbox": [round(v / SCALE, 1) for v in box],
        "row_count": 1 + len(body),
        "col_count": len(header),
        "header": header,
        "rows": body,
        "row_bboxes": [],
        "columns_reliable": _columns_reliable(body, header=header),
        "split_cells": 0,
        "reread": again,
        "reread_only": why,
    }


def extract_page(
    image: Any,
    words: Sequence[Word],
    page_rect: Sequence[float],
    sessions: Any,
    reread: Any = None,
) -> list[dict[str, Any]]:
    """Tables on one rendered page, native-shaped (the caller sets `index`).

    ``reread``, when given, is called with each table's box and columns in
    points; what it returns is attached to the table as ``reread``.
    """
    tables: list[dict[str, Any]] = []
    boxes = find_tables(image, sessions)
    missed = False
    if not boxes and reread is not None:
        boxes = find_missed_table(image, words, sessions)
        missed = bool(boxes)
    for box in boxes:
        x0 = max(0, int(box[0] - PAD))
        y0 = max(0, int(box[1] - PAD))
        x1 = min(image.width, int(box[2] + PAD))
        y1 = min(image.height, int(box[3] + PAD))
        if x1 <= x0 or y1 <= y0:
            continue
        objs = structure(image.crop((x0, y0, x1, y1)), sessions, (x0, y0))
        # Rows are not de-duplicated: TATR sometimes predicts them at half the
        # line pitch, and keeping an arbitrary subset left gaps that dropped
        # whole lines. Each text line picks one row below; unused rows go.
        rows = sorted((b for lab, b in objs if lab == TATR_ROW), key=lambda b: b[1])
        cols = _dedupe([b for lab, b in objs if lab == TATR_COLUMN], "x")
        if not rows or not cols:
            continue
        heads = [b for lab, b in objs if lab == TATR_HEADER]
        rows_pt = [((r[1] + y0) / SCALE, (r[3] + y0) / SCALE) for r in rows]
        cols_pt = [((c[0] + x0) / SCALE, (c[2] + x0) / SCALE) for c in cols]
        grid = [["" for _ in cols_pt] for _ in rows_pt]
        head_grid = [["" for _ in cols_pt] for _ in rows_pt]
        has_values = [False] * len(rows_pt)
        for line in _text_lines(words, rows_pt[0][0], rows_pt[-1][1]):
            ri = _row_for_line(line, rows_pt)
            values = _is_value_line(line, cols_pt)
            if values and has_values[ri]:
                # Two lines that both carry values never share a row: give
                # this one a row of its own (a wrapped label carries none).
                top = min(float(w[1]) for w in line)
                bottom = max(float(w[3]) for w in line)
                rows.append([0.0, top * SCALE - y0, 0.0, bottom * SCALE - y0])
                rows_pt.append((top, bottom))
                grid.append(["" for _ in cols_pt])
                head_grid.append(["" for _ in cols_pt])
                has_values.append(False)
                ri = len(rows_pt) - 1
            has_values[ri] = has_values[ri] or values
            for w in sorted(line, key=lambda w: w[0]):
                cx = (w[0] + w[2]) / 2
                ci = next((j for j, (a, z) in enumerate(cols_pt) if a <= cx <= z), None)
                if ci is not None:
                    grid[ri][ci] = (grid[ri][ci] + " " + str(w[4])).strip()
            for j, text in enumerate(_header_cells(line, cols_pt)):
                if text:
                    head_grid[ri][j] = (head_grid[ri][j] + " " + text).strip()
        used = sorted(
            (i for i, r in enumerate(grid) if any(r)), key=lambda i: rows_pt[i]
        )
        rows = [rows[i] for i in used]
        rows_pt = [rows_pt[i] for i in used]
        grid = [grid[i] for i in used]
        head_grid = [head_grid[i] for i in used]
        if not grid:
            # No stored text under the table (a scan without a text layer):
            # the re-read, when asked for, is all there is to return.
            found = _reread_only(box, cols_pt, reread, "no_text")
            if found:
                tables.append(found)
            continue
        header_rows = [
            i
            for i, r in enumerate(rows)
            if any(h[1] <= (r[1] + r[3]) / 2 <= h[3] for h in heads)
        ]
        header, body, body_idx = resolve_header(grid, header_rows, head_grid)
        bx0, bx1 = cols_pt[0][0], cols_pt[-1][1]
        row_bboxes = [
            [
                round(bx0, 1),
                round(rows_pt[i][0], 1),
                round(bx1, 1),
                round(rows_pt[i][1], 1),
            ]
            for i in body_idx
        ]
        tables.append(
            {
                "bbox": [round(v / SCALE, 1) for v in box],
                "row_count": 1 + len(body),
                "col_count": len(header),
                "header": header,
                "rows": body,
                "row_bboxes": row_bboxes,
                "columns_reliable": _columns_reliable(body, header=header),
                "split_cells": 0,
            }
        )
        if reread is not None:
            try:
                again = reread([v / SCALE for v in box], cols_pt)
            except Exception:  # noqa: BLE001 - the re-read is an extra
                again = None
            if again:
                tables[-1]["reread"] = again
        if missed:
            # Kept only with a re-read, and marked: the caller files it with
            # the re-read, never with the add-on's own tables.
            if "reread" in tables[-1]:
                tables[-1]["reread_only"] = "low_score"
            else:
                tables.pop()
    return tables


# ---- Isolated inference ----------------------------------------------------
#
# onnxruntime grew an in-process add-on from 0.5 GB to 3.6-4.1 GB over
# 60-150 annual-report pages without levelling off (2026-12-13; TATR's
# variable input shapes cost ~135 MB each, and neither disabling the arena
# nor arena shrinkage stopped it). Inference therefore runs in a child
# process that is replaced every RECYCLE_PAGES pages and shut down when idle,
# which bounds the memory whatever the cause, and keeps the measured pipeline unchanged.

#: Run inference in a recycled child process. Tests set False.
ISOLATE = True
RECYCLE_PAGES = 10
#: Shut the child down after this long with no page, so an idle server
#: holds none of its memory (startup costs ~0.4 s).
IDLE_SECONDS = 30.0
PAGE_TIMEOUT = 120.0
#: The same bound for a page whose tables are also re-read cell by cell.
REREAD_PAGE_TIMEOUT = 600.0
#: A models_dir that makes the child use a no-op session (tests only).
STUB_MODELS = ":stub:"


class WorkerFailed(RuntimeError):
    """The child process died or stopped answering (not a per-page error)."""


class WorkerTimeout(WorkerFailed, TimeoutError):
    """The child took longer than PAGE_TIMEOUT on one page."""


class _NullSessions:
    """Finds no table; ':raise' / ':hang' suffixes exercise the error paths."""

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def heron(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.mode.endswith(":raise"):
            raise RuntimeError("boom")
        if self.mode.endswith(":hang"):
            import time

            time.sleep(3600)
        return (
            np.full((1, 1, 17), -10.0, dtype=np.float32),
            np.zeros((1, 1, 4), dtype=np.float32),
        )


def _page_reread(
    image: Any, words: Sequence[Word], sessions: Any, again: dict[str, Any]
) -> Any:
    """The per-table re-read for one page, from the parent's request."""
    from . import reread_worker

    width, height = again["size"]
    grey = np.frombuffer(again["data"], dtype=np.uint8).reshape(height, width)
    readers = reread_worker.load_readers(again["models"], again["tesseract"])
    return reread_worker.PageReread(
        image, grey, again["factor"], words, sessions, readers
    )


def _child_main(conn: Any, models_dir: str) -> None:
    from PIL import Image

    sessions: Any = (
        _NullSessions(models_dir)
        if models_dir.startswith(STUB_MODELS)
        else Sessions(models_dir)
    )
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        mode, size, data, words, rect, again = msg
        try:
            image = Image.frombytes(mode, size, data)
            reread = _page_reread(image, words, sessions, again) if again else None
            conn.send(("ok", extract_page(image, words, rect, sessions, reread)))
        except Exception as exc:  # noqa: BLE001 - reported to the parent
            conn.send(("err", f"{type(exc).__name__}: {exc}"))


class _Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: Any = None
        self.conn: Any = None
        self.models_dir: str | None = None
        self.pages = 0
        self.timer: threading.Timer | None = None
        self.generation = 0

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    def _idle_check(self, generation: int) -> None:
        # A generation, not a clock check: Windows' monotonic clock ticks
        # in ~16 ms steps, so a timer can fire before the clock agrees
        # IDLE_SECONDS have passed, and a clock check then never retried.
        with self.lock:
            if self.proc is not None and generation == self.generation:
                self._kill()

    def _arm_idle_timer(self) -> None:
        self.generation += 1
        if self.timer is not None:
            self.timer.cancel()
        self.timer = threading.Timer(
            IDLE_SECONDS, self._idle_check, args=(self.generation,)
        )
        self.timer.daemon = True
        self.timer.start()

    def _kill(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if self.proc is not None:
            try:
                self.conn.send(None)
            except (OSError, ValueError):
                pass
            self.proc.join(timeout=2)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join()
            self.conn.close()
        self.proc = self.conn = None
        self.pages = 0

    def _start(self, models_dir: str) -> None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        self.proc = ctx.Process(
            target=_child_main,
            args=(child, models_dir),
            name="pdf-mcp-table-models",
            daemon=True,
        )
        self.proc.start()
        child.close()
        self.conn = parent
        self.models_dir = models_dir
        self.pages = 0

    def run(
        self,
        image: Any,
        words: Sequence[Word],
        rect: Sequence[float],
        models_dir: str,
        reread: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        with self.lock:
            if (
                self.proc is None
                or not self.proc.is_alive()
                or self.models_dir != models_dir
                or self.pages >= RECYCLE_PAGES
            ):
                self._kill()
                self._start(models_dir)
            msg = (
                image.mode,
                image.size,
                image.tobytes(),
                [tuple(w[:5]) for w in words],
                tuple(rect),
                reread,
            )
            try:
                self.conn.send(msg)
                limit = REREAD_PAGE_TIMEOUT if reread else PAGE_TIMEOUT
                answered = self.conn.poll(limit)
                if answered:
                    status, payload = self.conn.recv()
            except (EOFError, OSError) as exc:
                code = self.proc.exitcode if self.proc is not None else None
                self._kill()
                raise WorkerFailed(
                    f"the table model worker stopped (exit code {code}): {exc}"
                ) from exc
            if not answered:
                self._kill()
                raise WorkerTimeout(
                    f"table models took over {limit:.0f} s on this page"
                )
            self.pages += 1
            self._arm_idle_timer()
            if status == "err":
                raise RuntimeError(payload)
            return list(payload)

    def close(self) -> None:
        with self.lock:
            self._kill()


_WORKER = _Worker()


def extract_page_isolated(
    image: Any,
    words: Sequence[Word],
    rect: Sequence[float],
    models_dir: str,
    reread: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """extract_page in the recycled child process (in-process when ISOLATE
    is False, as the tests run it).

    ``reread`` asks for the scanned-table re-read too: the page's grey
    400 dpi render (``size``, ``data``), its ``factor`` against the page's
    points, the reader ``models`` directory and the ``tesseract`` path.
    """
    if not ISOLATE:
        sessions = Sessions.get(models_dir)
        if not reread:
            return extract_page(image, words, rect, sessions)
        again = _page_reread(image, words, sessions, reread)
        return extract_page(image, words, rect, sessions, again)
    return _WORKER.run(image, words, rect, models_dir, reread)
