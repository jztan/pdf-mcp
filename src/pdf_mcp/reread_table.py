"""Re-read the numeric cells of one scanned table from the page image.

Ties the pieces together: rows and columns from the ink, a picture per
cell, two text readers (and Tesseract when it is there), then the rules
that decide which readings a second source confirms.

The page is a grey 400 dpi array, already levelled; boxes and stored
words are in PDF points.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import reread_crops as crops
from . import reread_grid as grid
from . import reread_page as pages
from . import reread_rules as rules
from .reread_ink import SCALE

Band = tuple[float, float]
Word = Sequence[object]  # x0, y0, x1, y1, text
ReadOne = Callable[[np.ndarray], "str | None"]
ReadMany = Callable[[list[np.ndarray]], "list[str | None]"]
#: (way, table box in that frame) -> the table's columns in that frame
ColumnsFor = Callable[[str, Sequence[float]], "list[Band]"]

TESSERACT_BATCH = 200
_SIGN_MIN = 4
_COMMA_POINT = re.compile(r"\d{1,3}\s?,\s?\d{1,4}")


@dataclass
class Readers:
    """The text readers for one run. ``tesseract`` is optional."""

    main: ReadOne
    second: ReadOne
    tesseract: ReadMany | None = None

    @property
    def names(self) -> list[str]:
        base = ["pp-ocrv5", "pp-ocrv6"]
        return base + ["tesseract"] if self.tesseract else base


@dataclass
class Reread:
    """The re-read of one table, on its own grid of rows and columns."""

    rows: list[Band]
    cols: list[Band]
    cells: dict[tuple[int, int], rules.CellReadings]
    refused: bool

    def status(self, r: int, c: int) -> str:
        cell = self.cells.get((r, c))
        return rules.cell_status(cell, self.refused) if cell else "none"

    def grids(self) -> tuple[list[list[str]], list[list[str]]]:
        """(text, status) row by row. A cell with no numeric reading keeps
        its stored text and the status ``none``."""
        text: list[list[str]] = []
        status: list[list[str]] = []
        for r in range(len(self.rows)):
            text.append([])
            status.append([])
            for c in range(len(self.cols)):
                cell = self.cells.get((r, c))
                mark = self.status(r, c)
                shown = cell.reading if cell and mark != "none" else None
                text[-1].append(shown or (cell.stored if cell else None) or "")
                status[-1].append(mark)
        return text, status


def stored_in(
    words: Sequence[Word], x0: float, x1: float, y0: float, y1: float
) -> str | None:
    """The stored words whose centre falls in a cell, left to right."""
    hit = [
        w
        for w in words
        if x0 <= (float(w[0]) + float(w[2])) / 2 <= x1  # type: ignore[arg-type]
        and y0 <= (float(w[1]) + float(w[3])) / 2 <= y1  # type: ignore[arg-type]
    ]
    hit.sort(key=lambda w: float(w[0]))  # type: ignore[arg-type]
    return " ".join(str(w[4]) for w in hit) or None


def _raised_dot(picture: np.ndarray | None, reading: str | None) -> str | None:
    """The raised-point rule, also where the reader wrote the point as a comma."""
    t = (reading or "").strip()
    if not _COMMA_POINT.fullmatch(t):
        return crops.raised_dot(picture, reading)
    digits = re.sub(r"\D", "", t)
    fixed = crops.raised_dot(picture, digits) or ""
    lead = re.match(r"\d+", t)
    if (
        "." in fixed
        and fixed.replace(".", "") == digits
        and lead is not None
        and fixed.split(".")[0] == lead[0]
    ):
        return fixed
    return reading


def _apply_signs(
    text: dict[tuple[int, int], str | None],
    pictures: dict[tuple[int, int], np.ndarray | None],
    n_rows: int,
    n_cols: int,
) -> set[tuple[int, int]]:
    """A column of lone + and - marks signs the numbers to its right.

    The minus is put on the reading. Returns the cells whose sign could not
    be told, which must not be confirmed.
    """
    unsure: set[tuple[int, int]] = set()
    for k in range(n_cols - 1):
        marks = [
            t.strip() for r in range(n_rows) if (t := text.get((r, k))) and t.strip()
        ]
        lone = [t for t in marks if t in crops.MINUS or t == "+"]
        if len(lone) < _SIGN_MIN or len(lone) < 0.5 * len(marks):
            continue
        if sum(len(t) <= 2 for t in marks) < 0.8 * len(marks):
            continue
        for r in range(n_rows):
            number = text.get((r, k + 1))
            if not number or rules.canon(number) is None:
                continue
            sign = None
            if (r, k) in text:
                sign = crops.sign_of(text[r, k], pictures.get((r, k)))
            if sign == "-":
                text[r, k + 1] = "-" + number.lstrip(crops.MINUS + "+ ")
            elif sign is None:
                unsure.add((r, k + 1))
    return unsure


def _rgb(picture: np.ndarray) -> np.ndarray:
    return np.stack([picture] * 3, axis=-1)


def reread_table(
    page: np.ndarray,
    box: list[float],
    cols: list[Band],
    words: Sequence[Word],
    readers: Readers,
) -> Reread | None:
    """Re-read one table. None when no grid of rows and columns is found."""
    if not cols:
        return None
    rows = grid.table_rows(page, box, cols) or grid.ink_rows(page, box, cols)
    if not rows:
        return None
    cols, boxes = grid.table_cells(page, box, rows, grid.refine_cols(page, rows, cols))
    if not boxes:
        return None
    n_rows, n_cols = len(rows), len(cols)
    page_height = page.shape[0] / SCALE

    clean: dict[tuple[int, int], np.ndarray | None] = {}
    plain: dict[tuple[int, int], np.ndarray | None] = {}
    stored: dict[tuple[int, int], str | None] = {}
    for (r, c), (y0, y1, x0, x1) in boxes.items():
        bands = [(boxes[k, c][0], boxes[k, c][1]) for k in range(n_rows)]
        top, bottom = crops.band_limits(bands, r, page_height)
        clean[r, c] = crops.crop_clean(page, x0, x1, bands[r], (top, bottom), bands)
        plain[r, c] = crops.crop_plain(page, x0, x1, top, bottom)
        stored[r, c] = stored_in(words, x0, x1, y0, y1)

    raw: dict[tuple[int, int], str | None] = {}
    for key, picture in clean.items():
        raw[key] = readers.main(_rgb(picture)) if picture is not None else None
    numeric = [
        k for k, t in raw.items() if t and re.search(r"\d", t) and clean[k] is not None
    ]
    second = {
        k: readers.second(_rgb(p)) for k in numeric if (p := clean[k]) is not None
    }
    on_plain = {
        k: readers.second(_rgb(p)) for k in numeric if (p := plain[k]) is not None
    }
    tess: dict[tuple[int, int], str | None] = {}
    if readers.tesseract and numeric:
        pictures = [p for k in numeric if (p := clean[k]) is not None]
        tess = dict(zip(numeric, readers.tesseract(pictures)))

    text = {k: _raised_dot(clean[k], t) if t else t for k, t in raw.items()}
    formats = {
        c: rules.column_format([text[r, c] for r in range(n_rows) if (r, c) in text])
        for c in range(n_cols)
    }
    for (r, c), t in text.items():
        if t:
            text[r, c] = rules.clean(t, formats[c], stored[r, c])
    unsure = _apply_signs(text, clean, n_rows, n_cols)

    cells = {
        (r, c): rules.CellReadings(
            reading=t,
            stored=stored[r, c],
            second=_cleaned(second.get((r, c)), formats[c], stored[r, c]),
            tesseract=_cleaned(tess.get((r, c)), formats[c], stored[r, c]),
            plain=on_plain.get((r, c)),
            sign_unsure=(r, c) in unsure,
        )
        for (r, c), t in text.items()
    }
    refused = rules.table_refused(list(cells.values()))
    return Reread(rows=rows, cols=cols, cells=cells, refused=refused)


def _numbers_seen(
    page: np.ndarray, box: list[float], cols: list[Band], read: ReadOne
) -> int:
    """How many cells of a plain grid over the box read as numbers."""
    rows = grid.ink_rows(page, box, cols) if cols else []
    if not rows:
        return 0
    cols = grid.refine_cols(page, rows, cols)
    page_height = page.shape[0] / SCALE
    seen = 0
    for r in range(len(rows)):
        limits = crops.band_limits(rows, r, page_height)
        for x0, x1 in cols:
            picture = crops.crop_clean(page, x0, x1, rows[r], limits, rows)
            if picture is not None:
                seen += pages.number_like(read(_rgb(picture)))
    return seen


def reread_any_way(
    page: np.ndarray,
    box: list[float],
    cols: list[Band],
    words: Sequence[Word],
    readers: Readers,
    columns_for: ColumnsFor,
) -> tuple[Reread | None, str]:
    """Re-read one table, turned upright first when it is printed sideways.

    Returns the re-read and the way the page was turned for it: 'U' (as
    printed), 'L' or 'R'. Rows, columns and cells of a turned table are in
    the turned page.
    """
    width, height = page.shape[1] / SCALE, page.shape[0] / SCALE
    turned = {
        way: (pages.turn_page(page, way), list(pages.turn_box(box, width, height, way)))
        for way in "LR"
    }
    way = "U"
    score = pages.upright_score(page, box)
    if score is not None and score < pages.TRY_TURN:
        seen = {"U": _numbers_seen(page, box, cols, readers.main)}
        for w, (p, b) in turned.items():
            seen[w] = _numbers_seen(p, b, columns_for(w, b), readers.main)
        way = pages.pick_turn(score, seen["U"], seen["L"], seen["R"])
    if way == "U":
        return reread_table(page, box, cols, words, readers), way
    p, b = turned[way]
    moved = pages.turn_words(words, width, height, way)
    return reread_table(p, b, columns_for(way, b), moved, readers), way


def _cleaned(
    reading: str | None, fmt: rules.ColumnFormat, stored: str | None
) -> str | None:
    return rules.clean(reading, fmt, stored) if reading else None


def tesseract_reader(exe: str) -> ReadMany:
    """Tesseract on single-line cell pictures, digits and marks only."""
    from PIL import Image

    def read(pictures: list[np.ndarray]) -> list[str | None]:
        out: list[str | None] = []
        env = dict(os.environ, OMP_THREAD_LIMIT="1")
        for i in range(0, len(pictures), TESSERACT_BATCH):
            batch = pictures[i : i + TESSERACT_BATCH]
            with tempfile.TemporaryDirectory() as d:
                names = []
                for n, picture in enumerate(batch):
                    name = str(Path(d) / f"{n}.png")
                    Image.fromarray(picture).save(name)
                    names.append(name)
                listing = Path(d) / "list"
                listing.write_text("".join(n + "\n" for n in names))
                done = subprocess.run(
                    [
                        exe,
                        str(listing),
                        "-",
                        "--psm",
                        "7",
                        "--dpi",
                        "400",
                        "-c",
                        "tessedit_char_whitelist=0123456789.,-·",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=env,
                )
            parts = done.stdout.split("\f")
            if done.returncode != 0 or len(parts) < len(batch):
                out.extend([None] * len(batch))
                continue
            out.extend(s.strip() or None for s in parts[: len(batch)])
        return out

    return read
