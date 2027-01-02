"""Page-level checks before a table is re-read: odd page sizes and sideways tables.

Some archive scans declare pages of 50 inches, or of two; they are brought
to book size so the 400 dpi render has glyphs of a readable height. A table
printed sideways is turned upright first: the shape of its marks says
whether to try, and the readings of both turns say which way.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .reread_ink import DARK, SCALE, Marks

#: A long side over LIMIT or under SMALL points is brought to BOOK points.
LIMIT = 14 * 72
BOOK = 10 * 72
SMALL = 5 * 72

#: Below this share of upright marks a table is tried turned both ways.
TRY_TURN = 0.5
#: Below this share every table judged by eye was sideways.
SURELY_TURNED = 0.28

_NUMBER = re.compile(r"[-+±]?\d*\s?[.,·•*°'-]?\s?\d+[*†‡]?")
_THOUSANDS = re.compile(r"[-+±$£]?\d{1,3}(\s?[,.]\s?\d{3})+")


def page_factor(width: float, height: float) -> float:
    """Scale that brings an oddly sized page to book size, else 1."""
    side = max(width, height)
    return BOOK / side if side > LIMIT or side < SMALL else 1.0


def upright_score(page: np.ndarray, box: Sequence[float]) -> float | None:
    """Share of glyph-sized marks that are taller than wide (None: too few).

    Printed digits and letters are taller than wide; turned a quarter they
    are wider than tall.
    """
    a = page[
        int(box[1] * SCALE) : int(box[3] * SCALE),
        int(box[0] * SCALE) : int(box[2] * SCALE),
    ]
    if a.size == 0:
        return None
    marks = Marks(a < min(DARK, np.percentile(a, 50) * 0.7))
    if marks.count < 20:
        return None
    h, w = marks.height[1:], marks.width[1:]
    glyph = (np.maximum(h, w) >= 14) & (np.maximum(h, w) <= 75)
    glyph &= np.minimum(h, w) >= 4
    if int(glyph.sum()) < 20:
        return None
    h, w = h[glyph], w[glyph]
    tall, wide = h > 1.15 * w, w > 1.15 * h
    return float(tall.sum() / max(1, int((tall | wide).sum())))


def turn_page(page: np.ndarray, way: str) -> np.ndarray:
    """The page turned a quarter: 'L' counter-clockwise, 'R' clockwise."""
    return np.ascontiguousarray(np.rot90(page, 1 if way == "L" else 3))


def turn_box(
    box: Sequence[float], width: float, height: float, way: str
) -> tuple[float, float, float, float]:
    """A box (x0, y0, x1, y1) of the upright page, in the turned page."""
    x0, y0, x1, y1 = box[:4]
    if way == "L":
        return (y0, width - x1, y1, width - x0)
    return (height - y1, x0, height - y0, x1)


def turn_words(
    words: Sequence[Sequence[object]], width: float, height: float, way: str
) -> list[tuple[object, ...]]:
    """Stored words with their boxes in the turned page."""
    return [
        (*turn_box(w[:4], width, height, way), *w[4:])  # type: ignore[arg-type]
        for w in words
    ]


def number_like(reading: str | None) -> bool:
    """A reading of more than one character that looks like a number."""
    t = (reading or "").strip()
    return len(t) > 1 and bool(_NUMBER.fullmatch(t) or _THOUSANDS.fullmatch(t))


def pick_turn(upright: float | None, as_printed: int, left: int, right: int) -> str:
    """'U', 'L' or 'R' from the count of number-like readings each way.

    A near tie between the turns goes right, the usual way books turn a
    table. Unless the marks say the table is surely sideways, a turn must
    clearly beat the page as printed.
    """
    if (upright or 0) >= SURELY_TURNED and max(left, right) < 1.25 * as_printed + 2:
        return "U"
    return "L" if left > 1.25 * right + 2 else "R"
