"""Child-process side of the scanned-table re-read.

The table add-on's worker hands each table it finds to ``PageReread``,
which holds the page's 400 dpi grey render and the readers. Everything
here runs inside that worker process.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import layout_tables as lt
from . import reread_models
from .reread_ink import level_page
from .reread_reader import Reader
from .reread_table import Band, Readers, reread_any_way, tesseract_reader

#: Threads per reader: the same readings as one thread, in about half the time.
THREADS = min(4, os.cpu_count() or 1)

_readers: dict[tuple[str, str | None], Readers] = {}


def load_readers(models_dir: str, tesseract: str | None) -> Readers:
    """The readers for a models directory, loaded once per process."""
    key = (models_dir, tesseract)
    if key not in _readers:
        assets = reread_models.load_pins()["assets"]
        main = Reader(str(Path(models_dir) / assets["main"]["file"]), THREADS)
        second = Reader(str(Path(models_dir) / assets["second"]["file"]), THREADS)
        _readers[key] = Readers(
            lambda a: main.read(a)[0],
            lambda a: second.read(a)[0],
            tesseract_reader(tesseract) if tesseract else None,
        )
    return _readers[key]


class PageReread:
    """Re-reads the tables of one page; called once per table found.

    ``factor`` is the scale of the grey render's frame against the page's
    own points (1 unless the page is oddly sized); boxes and columns come
    in and stored words are given in the page's points.
    """

    def __init__(
        self,
        image: Any,
        grey: np.ndarray,
        factor: float,
        words: Sequence[Sequence[Any]],
        sessions: Any,
        readers: Readers,
    ) -> None:
        self.image = image
        self.grey = grey
        self.factor = factor
        self.sessions = sessions
        self.readers = readers
        self.words = [(*(float(v) * factor for v in w[:4]), *w[4:]) for w in words]
        self._page: np.ndarray | None = None
        #: (box, way, re-read) of every table tried, for tests and scoring.
        self.tried: list[tuple[list[float], str, Any]] = []
        self._turned: dict[str, Any] = {}

    def _columns_for(self, way: str, box: Sequence[float]) -> list[Band]:
        """The table's columns on the page turned ``way`` (box in that frame)."""
        if way not in self._turned:
            self._turned[way] = self.image.rotate(
                90 if way == "L" else 270, expand=True
            )
        image = self._turned[way]
        s = lt.SCALE / self.factor
        x0 = max(0, int(box[0] * s - lt.PAD))
        y0 = max(0, int(box[1] * s - lt.PAD))
        x1 = min(image.width, int(box[2] * s + lt.PAD))
        y1 = min(image.height, int(box[3] * s + lt.PAD))
        if x1 <= x0 or y1 <= y0:
            return []
        objs = lt.structure(image.crop((x0, y0, x1, y1)), self.sessions, (x0, y0))
        cols = lt._dedupe([b for lab, b in objs if lab == lt.TATR_COLUMN], "x")
        return [((c[0] + x0) / s, (c[2] + x0) / s) for c in cols]

    def __call__(
        self, box: Sequence[float], cols: Sequence[Band]
    ) -> dict[str, Any] | None:
        if self._page is None:
            self._page = level_page(self.grey)
        f = self.factor
        got, way = reread_any_way(
            self._page,
            [v * f for v in box],
            [(a * f, b * f) for a, b in cols],
            self.words,
            self.readers,
            self._columns_for,
        )
        self.tried.append((list(box), way, got))
        if got is None:
            return None
        cells, status = got.grids()
        flat = [s for row in status for s in row]
        out: dict[str, Any] = {
            "cells": cells,
            "status": status,
            "confirmed": flat.count("confirmed"),
            "unconfirmed": flat.count("unconfirmed"),
            "readers": self.readers.names,
        }
        if way != "U":
            out["turned"] = "left" if way == "L" else "right"
        return out
