"""Opt-in table add-on: Heron finds tables, TATR splits rows and columns.

Pure logic over onnxruntime, numpy and Pillow (no torch). The caller renders
the page at SCALE and passes its words in PDF points, in the same frame as
the image; this module never opens a PDF. Ported from the bench run that
measured the add-on (pdf-mcp-bench table_structure/addon_before_after_
2026-12-09, oracle/run_onnx_hybrid.py and oracle/oracle_addon.py), with the
oracle's hard-coded /2 replaced by SCALE.

Models: Heron (docling-project/docling-layout-heron rev 8f39ad3c,
Apache-2.0) and TATR structure v1.1-all (rev 7587a7ef, MIT), exported to
ONNX opset 17. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .extractor import _columns_reliable

#: Bump when thresholds, header resolution or the output shape change: it
#: keys the page_layout_tables cache rows.
LAYOUT_TABLE_VERSION = 1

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


def _year_row(row: list[str]) -> bool:
    """>= 2 cells that each name exactly one year: a year header row."""
    return sum(len(_YEAR.findall(c)) == 1 for c in row) >= 2


def resolve_header(
    grid: list[list[str]], header_rows: list[int]
) -> tuple[list[str], list[list[str]], list[int]]:
    """(header, body, body row indices into grid).

    TATR's own column-header rows win when it found any at the top of the
    table; otherwise the first year row and everything above it (the
    measured rule); otherwise the first row, as the native finder does.
    """
    if not grid:
        return [], [], []
    top = 0
    while top in header_rows:
        top += 1
    if top == 0:
        top = next((i + 1 for i, r in enumerate(grid) if _year_row(r)), 1)
    ncols = len(grid[0])
    header = [
        " / ".join(grid[r][c] for r in range(top) if grid[r][c]) for c in range(ncols)
    ]
    return header, grid[top:], list(range(top, len(grid)))


def extract_page(
    image: Any,
    words: Sequence[Word],
    page_rect: Sequence[float],
    sessions: Any,
) -> list[dict[str, Any]]:
    """Tables on one rendered page, native-shaped (the caller sets `index`)."""
    tables: list[dict[str, Any]] = []
    for box in find_tables(image, sessions):
        x0 = max(0, int(box[0] - PAD))
        y0 = max(0, int(box[1] - PAD))
        x1 = min(image.width, int(box[2] + PAD))
        y1 = min(image.height, int(box[3] + PAD))
        if x1 <= x0 or y1 <= y0:
            continue
        objs = structure(image.crop((x0, y0, x1, y1)), sessions, (x0, y0))
        rows = _dedupe([b for lab, b in objs if lab == TATR_ROW], "y")
        cols = _dedupe([b for lab, b in objs if lab == TATR_COLUMN], "x")
        if not rows or not cols:
            continue
        heads = [b for lab, b in objs if lab == TATR_HEADER]
        rows_pt = [((r[1] + y0) / SCALE, (r[3] + y0) / SCALE) for r in rows]
        cols_pt = [((c[0] + x0) / SCALE, (c[2] + x0) / SCALE) for c in cols]
        grid = [["" for _ in cols_pt] for _ in rows_pt]
        for w in words:
            cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
            ri = next((i for i, (a, z) in enumerate(rows_pt) if a <= cy <= z), None)
            ci = next((j for j, (a, z) in enumerate(cols_pt) if a <= cx <= z), None)
            if ri is not None and ci is not None:
                grid[ri][ci] = (grid[ri][ci] + " " + str(w[4])).strip()
        header_rows = [
            i
            for i, r in enumerate(rows)
            if any(h[1] <= (r[1] + r[3]) / 2 <= h[3] for h in heads)
        ]
        header, body, body_idx = resolve_header(grid, header_rows)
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
    return tables
