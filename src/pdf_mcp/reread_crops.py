"""Cell pictures for the scanned-table re-read, and two rules on them.

Each cell is cut from the page twice. The plain picture is the cell's band
grown halfway to its neighbours. The cleaned picture also blanks vertical
rules and everything beyond them, ink belonging to a neighbouring line,
and small marks standing apart at either end. Readers that see only the
cleaned picture share its mistakes, so one reader is given the plain one.
"""

from __future__ import annotations

import re

import numpy as np

from .reread_ink import DARK, SCALE as S, Marks, grow, long_runs, spread

MARGIN = 6
Band = tuple[float, float]
#: Dash-like characters a reader returns for a minus sign.
MINUS = "-\u2212\u2013\u2014"
_PLUS_LOOKALIKES = frozenset({"+", "t", "f", "4", "\u2020", "x", "X"})


def band_limits(rows: list[Band], k: int, page_height: float) -> Band:
    """Row k grown halfway to each neighbour, by at most half its height."""
    y0, y1 = rows[k]
    h = y1 - y0
    up = (y0 - rows[k - 1][1]) / 2 if k else h / 2
    down = (rows[k + 1][0] - y1) / 2 if k + 1 < len(rows) else h / 2
    return (
        max(0, y0 - min(max(up, 0), h / 2)),
        min(page_height, y1 + min(max(down, 0), h / 2)),
    )


def _trim(a: np.ndarray, ink: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(ink)
    if not len(xs):
        return None
    out: np.ndarray = a[
        max(0, ys.min() - MARGIN) : ys.max() + 1 + MARGIN,
        max(0, xs.min() - MARGIN) : xs.max() + 1 + MARGIN,
    ]
    return out if out.size else None


def crop_plain(
    page: np.ndarray, x0: float, x1: float, top: float, bottom: float
) -> np.ndarray | None:
    """The grown band as printed, trimmed to its ink."""
    a = page[
        int(top * S) : int(np.ceil(bottom * S)), int(x0 * S) : int(np.ceil(x1 * S))
    ]
    ink = a < DARK
    if not ink.size:
        return None
    ink = ink & ~(ink.mean(0) > 0.8)[None, :]
    return _trim(a, ink)


def _joined_rules(ink: np.ndarray, marks: Marks, h: float) -> np.ndarray:
    """Upright rules that are one mark with a level rule.

    Where a column rule meets the table's top or bottom rule the two form
    one wide mark, which is no "tall and thin" mark and would stay in the
    picture, to be read as a 1. Only a mark that also holds a long level
    run is looked at, so lines of print that touch are left alone.
    """
    wide = (marks.height > 2 * h) & (marks.width >= 0.4 * h)
    wide[0] = False
    if not wide.any():
        return np.zeros_like(ink)
    lattice = ink & wide[marks.labels]
    level = long_runs(lattice, int(min(2 * h, 0.8 * ink.shape[1])), 1)
    ruled = np.zeros(marks.count + 1, bool)
    ruled[np.unique(marks.labels[level])] = True
    lattice &= ruled[marks.labels]
    upright = long_runs(lattice, int(3 * h), 0)
    out: np.ndarray = lattice & spread(upright, 2, 1)
    return out


def crop_clean(
    page: np.ndarray,
    x0: float,
    x1: float,
    row: Band,
    grown: Band,
    rows: list[Band],
) -> np.ndarray | None:
    """The grown band with rules, neighbouring lines and stray marks blanked."""
    y0, y1 = row
    xa, xb = int(x0 * S), int(np.ceil(x1 * S))
    h = (y1 - y0) * S
    ta = max(0, int(y0 * S - 3 * h))
    tb = min(page.shape[0], int(y1 * S + 3 * h))
    win = page[ta:tb, xa:xb].copy()
    ink = win < DARK
    if not ink.size:
        return None
    paper = int(np.median(win[~ink])) if (~ink).any() else 255
    marks = Marks(ink)
    printed = ink
    joined = _joined_rules(ink, marks, h)
    if joined.any():
        ink = ink & ~joined
        marks = Marks(ink)
    drop = np.zeros(marks.count + 1, bool)
    # A rule also crosses the gaps between lines; stacked digits never do.
    gap = np.zeros(ink.shape[0], bool)
    for (_, a), (b, _) in zip(rows, rows[1:]):
        lo_y = max(0, int(np.ceil(a * S)) + 2 - ta)
        gap[lo_y : max(0, int(b * S) - 2 - ta)] = True
    if gap.sum() >= h / 2:
        rule_cols = (printed[gap].mean(0) > 0.6) & (printed.mean(0) > 0.6)
    else:
        rule_cols = np.zeros(ink.shape[1], bool)
    rule_cols |= joined.any(0)
    for i in range(1, marks.count + 1):
        my0, my1, mx0, mx1 = marks.box[i]
        if my1 - my0 > 2 * h and mx1 - mx0 < 0.4 * h:
            drop[i] = True
            rule_cols[mx0:mx1] = True
    # Ink beyond a rule belongs to the next column.
    lo, hi, mid = 0, win.shape[1], win.shape[1] / 2
    for x in np.where(rule_cols)[0]:
        if x < mid:
            lo = max(lo, int(x) + 1)
        else:
            hi = min(hi, int(x))
    g0, g1 = grown[0] * S - ta, grown[1] * S - ta
    keep: list[tuple[int, int, int, int]] = []
    for i in range(1, marks.count + 1):
        my0, my1, mx0, mx1 = (int(v) for v in marks.box[i])
        cx, cy = (mx0 + mx1) / 2, (my0 + my1) / 2
        # Touching lines form one tall mark: it stays, cut at the grown band.
        shared = my1 - my0 > 1.4 * h and min(my1, g1) - max(my0, g0) > 0.5 * h
        if drop[i] or not lo <= cx <= hi or not (g0 <= cy <= g1 or shared):
            drop[i] = True
        elif marks.size[i] < 12:
            drop[i] = True  # scan specks
        else:
            keep.append((mx0, mx1, my1 - my0, i))
    keep.sort()
    # Small marks standing well apart at either end (leader dots, specks).
    for side in (0, -1):
        while len(keep) > 1:
            if side == 0:
                a_, b_ = keep[0], keep[1]
                space = b_[0] - a_[1]
            else:
                a_ = keep[-1]
                space = a_[0] - max(k[1] for k in keep[:-1])
            if a_[2] < 0.35 * h and a_[1] - a_[0] < 0.35 * h and space > 0.35 * h:
                drop[a_[3]] = True
                keep.pop(side)
            else:
                break
    if not keep:
        return None
    dropped = drop[marks.labels]
    gone = grow((dropped & ink) | joined, 2)
    kept = ink & ~dropped
    win[gone & ~kept] = paper
    r0, r1 = max(0, int(g0)), int(np.ceil(g1))
    return _trim(win[r0:r1], kept[r0:r1])


def raised_dot(picture: np.ndarray | None, reading: str | None) -> str | None:
    """Put back a decimal point printed above the baseline (5·4 read as 54).

    A small round mark standing clear between two digits, with no other
    ink above or below it, is a decimal point. A dash is wider than it is
    tall and is left alone, and so is a reading that already has a point or
    a comma.
    """
    if not reading or picture is None:
        return reading
    t = reading.strip()
    digits = re.sub(r"\D", "", t)
    if len(digits) < 2 or "." in t or "," in t:
        return reading
    if not re.fullmatch(r"\d+\D{0,3}\d+", t):
        return reading
    marks = Marks(picture < DARK)
    if marks.count < 2:
        return reading
    # (x0, x1, y0, y1) per mark
    box = [(int(b[2]), int(b[3]), int(b[0]), int(b[1])) for b in marks.box[1:]]
    h = max(b[3] - b[2] for b in box)
    big = sorted(b for b in box if b[3] - b[2] > 0.5 * h)
    top, bottom = min(b[2] for b in big), max(b[3] for b in big)
    height = bottom - top
    dots = []
    for i, b in enumerate(box, 1):
        w, k = b[1] - b[0], b[3] - b[2]
        c = ((b[2] + b[3]) / 2 - top) / height
        fill = marks.size[i] / (w * k)
        if not (0.06 * h < k < 0.35 * h and 0.06 * h < w < 0.35 * h):
            continue
        if w < 1.6 * k and k < 1.8 * w and fill > 0.5 and 0.08 < c < 0.75:
            # A point stands alone: ink above or below it makes it a colon's
            # dot or a piece broken off a digit.
            if any(
                o is not b and o not in big and o[0] < b[1] and b[0] < o[1] for o in box
            ):
                continue
            left = [g for g in big if (g[0] + g[1]) / 2 < b[0]]
            right = [g for g in big if (g[0] + g[1]) / 2 > b[1]]
            if (
                left
                and right
                and max(g[1] for g in left) <= b[0] + 1
                and min(g[0] for g in right) >= b[1] - 1
            ):
                dots.append((len(left), len(right)))
    if len(dots) != 1:
        return reading
    n_left, n_right = dots[0]
    m = re.fullmatch(r"(\d+)\D+(\d+)", t)
    if m:
        return f"{m[1]}.{m[2]}"
    if n_left + n_right == len(digits):
        return f"{digits[:n_left]}.{digits[n_left:]}"
    return reading


def sign_of(reading: str | None, picture: np.ndarray | None) -> str | None:
    """'-', '+' or None for a cell of a sign column.

    The shape of the ink decides first, because a dash is often read as a
    letter; the reading decides when the shape does not.
    """
    if picture is not None:
        w, h = picture.shape[1] - 2 * MARGIN, picture.shape[0] - 2 * MARGIN
        if w >= 6 and h <= 0.45 * w:
            return "-"
        if w >= 8 and 0.7 <= h / w <= 1.4:
            if (reading or "").strip() in _PLUS_LOOKALIKES:
                return "+"
    t = (reading or "").strip()
    if t and t in MINUS:
        return "-"
    return "+" if t == "+" else None
