"""Rows and columns of a scanned table, from the page's ink.

Input is the page as a grey 400 dpi array, the table box and the detected
columns, all boxes in PDF points. Nothing here reads the page's stored
text. Rows come from the ink profile with printed rules taken out; columns
are the detected ones, moved off ink, then corrected by whole pieces of
ink: a skipped column is added, a column cut by a printed line is split,
and a number printed with a space is joined again.
"""

from __future__ import annotations

from statistics import median
from typing import Callable

import numpy as np

from .reread_ink import DARK, SCALE as S, Marks, no_rules, runs, spread

Band = tuple[float, float]
Span = tuple[int, int]
Shift = Callable[[float, float], float]


# -- rows ----------------------------------------------------------------


def ink_rows(
    page: np.ndarray, box: list[float], cols: list[Band], frac: float = 0.25
) -> list[Band]:
    """Text lines of the box as (top, bottom) in points."""
    y0, y1 = int(box[1] * S), int(box[3] * S)
    ink = np.zeros(y1 - y0, int)
    for xa, xb in cols:
        d = page[y0:y1, max(0, int(xa * S)) : min(page.shape[1], int(xb * S))] < DARK
        ink += d[:, d.sum(0) < 0.6 * (y1 - y0)].sum(1)
    if not len(ink):
        return []
    srt = np.sort(ink)
    floor, peak = srt[int(0.2 * len(srt))], srt[int(0.95 * len(srt))]
    thresh = max(2, floor + frac * (peak - floor))
    bands: list[list[int]] = []
    for i in np.where(ink >= thresh)[0]:
        if bands and i - bands[-1][1] <= int(S):
            bands[-1][1] = int(i)
        else:
            bands.append([int(i), int(i)])
    if not bands:
        return []
    # Slivers of one line, cut where the ink dips, are joined again first.
    hs = sorted(b - t + 1 for t, b in bands)
    tall = hs[int(np.searchsorted(np.cumsum(hs), sum(hs) / 2))]
    joined = [bands[0]]
    for band in bands[1:]:
        p = joined[-1]
        dip = ink[p[1] + 1 : band[0]].min()
        if dip >= 0.7 * thresh and band[1] - p[0] + 1 <= 1.3 * tall:
            p[1] = band[1]
        else:
            joined.append(band)
    med = median(b - t + 1 for t, b in joined)
    out: list[list[int]] = []
    for t, b in (x for x in joined if x[1] - x[0] + 1 >= 0.35 * med):
        k = round((b - t + 1) / med)
        if k < 2:
            out.append([t, b])
            continue
        cuts: list[int] = []
        for i in sorted(range(t + 1, b), key=lambda i: ink[i]):
            if all(abs(i - c) >= 0.6 * med for c in cuts + [t, b]):
                cuts.append(i)
            if len(cuts) == k - 1:
                break
        e = [t] + sorted(cuts) + [b]
        out += [[e[j], e[j + 1]] for j in range(len(e) - 1)]
    return [((t + y0) / S, (b + y0 + 1) / S) for t, b in out]


def glyph_height(ink: np.ndarray) -> float | None:
    """Middle height of the letter-sized marks; None when there are few."""
    marks = Marks(ink)
    h, w = marks.height[1:], marks.width[1:]
    fit = h[(h >= 14) & (h <= 75) & (w >= 4) & (w <= 90)]
    return float(np.median(fit)) if len(fit) >= 12 else None


def straighten(ink: np.ndarray, glyph: float) -> float:
    """Row shift per pixel of width that gives the sharpest lines, or 0."""
    height, width = ink.shape
    strips = np.array([ink[:, x : x + 40].sum(1) for x in range(0, width, 40)], float)
    strips = np.minimum(strips, 20)
    x = (np.arange(len(strips)) * 40 + 20 - width / 2) / width
    tried = []
    for s in np.arange(-3, 3.01, 0.1) * glyph:
        q = np.zeros(height)
        for strip, at in zip(strips, x):
            q += np.roll(strip, -int(round(s * at)))
        tried.append((float((np.diff(q) ** 2).sum()), s))
    top = max(tried)
    zero = min(tried, key=lambda z: abs(z[1]))
    return float(top[1] / width) if top[0] > 1.08 * zero[0] else 0.0


def table_rows(page: np.ndarray, box: list[float], cols: list[Band]) -> list[Band]:
    """Text lines with rules, dashes and the page's tilt taken out first."""
    a = page.copy()
    y0, y1 = max(0, int(box[1] * S)), int(box[3] * S)
    x0, x1 = max(0, int(box[0] * S)), int(box[2] * S)
    g = a[y0:y1, x0:x1]
    d = g < DARK
    h = glyph_height(d)
    if not h:
        return ink_rows(page, box, cols)
    k = no_rules(d, h)
    # Dashes and leader dots must not set the line height.
    marks = Marks(k)
    k = k & ~(marks.height < 0.35 * h)[marks.labels]
    g[d & ~k] = 255
    slope = straighten(k, h)
    if slope:
        for x in range(0, g.shape[1], 40):
            shift = -int(round(slope * (x + 20 - g.shape[1] / 2)))
            g[:, x : x + 40] = np.roll(g[:, x : x + 40], shift, axis=0)
    rows = ink_rows(a, box, cols)
    if len(rows) < 3:
        return rows
    # Lines with few numbers: taken only where the gap is empty.
    med = float(np.median([b - t for t, b in rows]))
    add = [
        (t, b)
        for t, b in ink_rows(a, box, cols, 0.1)
        if 0.6 * med <= b - t <= 1.4 * med
        and all(b < u + 0.1 * med or t > v - 0.1 * med for u, v in rows)
    ]
    return sorted(rows + add)


# -- columns moved off ink -------------------------------------------------


def _profile(page: np.ndarray, rows: list[Band], x0: float, x1: float) -> np.ndarray:
    """Per pixel column, how many text rows have ink there; rules removed."""
    a = page[:, int(x0 * S) : int(np.ceil(x1 * S))] < DARK
    y0, y1 = int(rows[0][0] * S), int(np.ceil(rows[-1][1] * S))
    rule = a[y0:y1].mean(0) > 0.6
    # A slightly tilted rule smears over a few columns: look in thirds too.
    for part in np.array_split(np.arange(y0, y1), 3):
        rule |= a[part].mean(0) > 0.8
    rule = spread(rule, 2, 0)
    p = np.zeros(a.shape[1], int)
    for r0, r1 in rows:
        p += a[int(r0 * S) : max(int(r0 * S) + 1, int(np.ceil(r1 * S)))].any(0)
    p[rule] = 0
    return p


def _emptiest(p: np.ndarray, lo: int, hi: int) -> tuple[float, int]:
    """Centre of the widest stretch at the lowest count in p[lo:hi]."""
    q = p[lo:hi]
    a, b = max(runs(q == q.min()), key=lambda r: r[1] - r[0])
    return lo + (a + b) / 2, int(q.min())


def refine_cols(
    page: np.ndarray, rows: list[Band], cols: list[Band], pad: float = 12
) -> list[Band]:
    """Move a column edge that runs through ink to the emptiest strip."""
    if len(cols) < 2 or not rows:
        return cols
    x0 = max(0, cols[0][0] - pad)
    x1 = min(page.shape[1] / S, cols[-1][1] + pad)
    p = _profile(page, rows, x0, x1)
    n = len(p)
    out = [list(c) for c in cols]

    def px(x: float) -> int:
        return min(n - 1, max(0, int(round((x - x0) * S))))

    def cut(x: float) -> int:
        return int(p[max(0, px(x) - 1) : px(x) + 2].max())

    for i in range(len(cols) - 1):
        a, b = px(sum(cols[i]) / 2), px(sum(cols[i + 1]) / 2)
        if b - a < 3:
            continue
        x, low = _emptiest(p, a, b)
        for j, e in ((i, 1), (i + 1, 0)):
            if cut(cols[j][e]) > low:
                out[j][e] = x / S + x0
    for j, e, step in ((0, 0, -1), (len(cols) - 1, 1, 1)):
        k = px(cols[j][e])
        if cut(cols[j][e]):
            while 0 < k < n - 1 and p[k]:
                k += step
            out[j][e] = k / S + x0
    return [(c[0], c[1]) for c in out]


# -- columns from whole pieces of ink ---------------------------------------


def _body(
    page: np.ndarray, box: list[float], rows: list[Band]
) -> tuple[np.ndarray, list[Span], int]:
    """Dark pixels of the box and the row bands in box pixels."""
    x0, y0 = max(0, int(box[0] * S)), max(0, int(box[1] * S))
    g = page[y0 : int(box[3] * S), x0 : int(box[2] * S)]
    d = g < min(DARK, np.percentile(g, 50) * 0.7)
    bands = [
        (max(0, int(t * S) - y0), min(d.shape[0], int(b * S) - y0)) for t, b in rows
    ]
    return d, [r for r in bands if r[1] - r[0] >= 6], x0


def _tilt(d: np.ndarray, rows: list[Span], cols: list[Span], h: float) -> Shift | None:
    """Vertical offset of the text at (x, y), from each column's own lines."""
    mid = np.array([(t + b) / 2 for t, b in rows])
    pitch = float(np.median(np.diff(mid))) if len(mid) > 2 else 0
    if pitch < 0.9 * h or len(rows) < 5 or len(cols) < 3:
        return None
    pts = []
    for left, right in cols:
        for t, b in runs(d[:, left:right].sum(1) >= 2):
            if 0.6 * h <= b - t <= 1.5 * h:
                pts.append(((left + right) / 2, (t + b) / 2))
    if len(pts) < 12:
        return None
    p = np.array(pts)
    x, y = p[:, 0] / d.shape[1], p[:, 1] / d.shape[0]
    a = np.c_[np.ones(len(p)), x, y, x * y]

    def near(v: np.ndarray) -> np.ndarray:
        out: np.ndarray = v - mid[np.abs(v[:, None] - mid[None]).argmin(1)]
        return out

    best: tuple[float, float, float] | None = None
    for s0 in np.linspace(-1.1, 1.1, 23) * pitch:  # a straight tilt first
        e = near(p[:, 1] - s0 * (x - 0.5))
        q = np.mean(np.abs(e - np.median(e)) < 0.2 * pitch) - 0.02 * abs(s0) / pitch
        if best is None or q > best[0]:
            best = (float(q), float(s0), float(np.median(e)))
    assert best is not None
    w = np.array([best[2] - 0.5 * best[1], best[1], 0, 0])
    for _ in range(4):
        e = near(p[:, 1] - a @ w)
        k = np.abs(e) < 0.3 * pitch
        if k.sum() < 10:
            return None
        lhs = np.r_[a[k], np.diag([0, 0, 1, 1]) * 0.5]
        w = w + np.linalg.lstsq(lhs, np.r_[e[k], np.zeros(4)], rcond=None)[0]
    if np.mean(np.abs(near(p[:, 1] - a @ w)) < 0.2 * pitch) < 0.7:
        return None
    width, height = d.shape[1], d.shape[0]
    return lambda px, py: float(
        w @ np.array([1, px / width, py / height, px * py / width / height])
    )


def _join_spaced(
    cols: list[Span], lines: list[list[list[int]]], rule: np.ndarray, h: float
) -> list[Span]:
    """Join two columns that hold one number printed with a space."""
    out: list[Span] = []
    i = 0
    while i < len(cols):
        if i + 1 < len(cols):
            (left, m), (k, right) = cols[i], cols[i + 1]
            gaps = []
            lone = 0
            for row in lines:
                a = [p for p in row if left <= (p[0] + p[1]) / 2 < m]
                b = [p for p in row if k <= (p[0] + p[1]) / 2 < right]
                a = [p for p in a if p[1] - p[0] >= 0.3 * h]
                b = [p for p in b if p[1] - p[0] >= 0.3 * h]
                if a and b:
                    gaps.append((b[0][0] - a[-1][1], b[0][0], b[-1][1], len(b)))
                elif b:
                    lone += 1
            if len(gaps) >= 6:
                g = np.array(gaps, float)

                def sd(v: np.ndarray) -> float:
                    return float(np.percentile(v, 85) - np.percentile(v, 15))

                w = float(np.median(g[:, 2] - g[:, 1]))
                x = int((m + k) / 2)
                strip = rule[:, max(0, x - int(0.4 * h)) : x + int(0.4 * h)]
                lined = strip.any(1).mean() > 0.4
                if (
                    lone <= 0.1 * len(gaps)
                    and np.median(g[:, 0]) <= 0.9 * h
                    and sd(g[:, 0]) <= 0.3 * h
                    and sd(g[:, 1]) <= 0.4 * h
                    and sd(g[:, 2]) <= 0.4 * h
                    and 1.5 * h <= w <= 3.4 * h
                    and not lined
                ):
                    out.append((left, right))
                    i += 2
                    continue
        out.append(cols[i])
        i += 1
    return out


def _split_at_rules(
    cols: list[Span], lines: list[list[list[int]]], rule: np.ndarray, h: float
) -> list[Span]:
    """Split a column where a printed line runs down inside it."""
    height = rule.shape[0]
    k = max(3, int(0.2 * h))
    seen = np.array([np.any(rule[y : y + 40], 0) for y in range(0, height, 40)])
    seen = seen.astype(int)
    # k either way: printed lines lean
    near = np.array([np.convolve(r, np.ones(2 * k + 1), "same") > 0 for r in seen])
    at = [(a + b) // 2 for a, b in runs(near.mean(0) >= 0.5)]
    out: list[Span] = []
    for left, right in cols:
        for x in at:
            if not left + 0.5 * h < x < right - 0.5 * h:
                continue
            groups = [
                [
                    p
                    for p in row
                    if p[1] - p[0] >= 0.3 * h and left <= (p[0] + p[1]) / 2 < right
                ]
                for row in lines
            ]
            lo = [any(p[1] <= x + k for p in g) for g in groups]
            hi = [any(p[0] >= x - k for p in g) for g in groups]
            over = sum(any(p[0] < x - k and p[1] > x + k for p in g) for g in groups)
            if (
                sum(lo) >= 3
                and sum(hi) >= 3
                and sum(a and b for a, b in zip(lo, hi)) >= 3
                and over <= 0.15 * sum(bool(g) for g in groups)
            ):
                out.append((left, x))
                left = x
        out.append((left, right))
    return out


def _add_missing(
    cols: list[Span],
    lines: list[list[list[int]]],
    d: np.ndarray,
    rows: list[Span],
    shift: Shift,
    h: float,
) -> list[Span]:
    """Add a column where many lines have number-high ink no column holds."""
    loose: list[tuple[int, int, int]] = []
    for i, ((t, b), row) in enumerate(zip(rows, lines)):
        for p, q in row:
            held = max((min(q, r) - max(p, c)) / (q - p) for c, r in cols)
            if q - p < 0.3 * h or q - p > 8 * h or held >= 0.5:
                continue
            o = int(round(shift((p + q) / 2, (t + b) / 2)))
            z = np.flatnonzero(d[max(0, t + o) : max(0, b + o), p:q].any(1))
            if len(z) and z[-1] - z[0] >= 0.55 * h:
                loose.append((p, q, i))
    new: list[Span] = []
    busy = len([1 for row in lines if row])
    while loose:  # most lines sharing one vertical cut first
        x = max(
            (sum(u[0] <= (v[0] + v[1]) / 2 < u[1] for u in loose), (v[0] + v[1]) / 2)
            for v in loose
        )[1]
        g = [u for u in loose if u[0] <= x < u[1]]
        loose = [u for u in loose if u not in g]
        if len({u[2] for u in g}) < max(4, 0.3 * busy):
            break
        left = int(np.percentile([u[0] for u in g], 10))
        right = int(np.percentile([u[1] for u in g], 90))
        if all(min(right, b) - max(left, a) <= 0 for a, b in new):
            new.append((left, right))
        loose = [
            u for u in loose if min(u[1], right) - max(u[0], left) < 0.5 * (u[1] - u[0])
        ]
    if not new:
        return cols
    out = list(new)
    for left, right in cols:  # old columns give way to the new ones
        for a, b in new:
            if a <= (left + right) / 2 < b:
                left, right = (b, right) if right - b >= a - left else (left, a)
            elif (left + right) / 2 < a:
                right = min(right, a)
            else:
                left = max(left, b)
        if right - left >= 6:
            out.append((left, right))
    return sorted(out)


def _line_pieces(
    d: np.ndarray, rows: list[Span], shift: Shift, h: float
) -> list[list[list[int]]]:
    """Pieces of ink on each line, as [left, right] in box pixels."""
    width = d.shape[1]
    close = 0.3
    lines = []
    for t, b in rows:
        m = np.zeros(width, bool)
        for x in range(0, width, 40):
            o = int(round(shift(x + 20, (t + b) / 2)))
            m[x : x + 40] = d[max(0, t + o) : max(0, b + o), x : x + 40].sum(0) >= 1
        pieces: list[list[int]] = []
        last = (0, 0)
        for p, q in runs(m):
            low = False  # '14, 888': a wide gap after a comma is one number
            if (
                pieces
                and close * h < p - pieces[-1][1] <= 1.1 * h
                and last[1] - last[0] <= 0.4 * h
            ):
                o = int(round(shift(last[0], (t + b) / 2)))
                band = d[max(0, t + o) : max(0, b + o), last[0] : last[1]]
                z = np.flatnonzero(band.any(1))
                low = len(z) > 0 and z[0] > 0.5 * (b - t)
            last = (p, q)
            if pieces and (low or p - pieces[-1][1] <= close * h):
                pieces[-1][1] = q
            else:
                pieces.append([p, q])
        lines.append([p for p in pieces if p[1] - p[0] >= 0.12 * h])
    return lines


def _split_pairs(
    cols: list[Span], lines: list[list[list[int]]], h: float
) -> list[Span]:
    """Split a column that holds two pieces on most lines."""
    out: list[Span] = []
    for left, right in cols:
        groups = [
            [
                p
                for p in row
                if left <= (p[0] + p[1]) / 2 < right and p[1] - p[0] >= 0.3 * h
            ]
            for row in lines
        ]
        groups = [g for g in groups if g]
        two = [g for g in groups if len(g) == 2]
        if len(two) >= max(3, 0.6 * len(groups)):
            a = np.percentile([g[0][1] for g in two], 90)
            b = np.percentile([g[1][0] for g in two], 10)
            if b - a >= 0.9 * h:
                out += [(left, int((a + b) / 2)), (int((a + b) / 2), right)]
                continue
        out.append((left, right))
    return out


def table_cells(
    page: np.ndarray, box: list[float], rows: list[Band], cols: list[Band]
) -> tuple[list[Band], dict[tuple[int, int], tuple[float, float, float, float]] | None]:
    """Final columns, and each cell's (y0, y1, x0, x1) in points.

    The cell map is None when the rows or columns cannot be used.
    """
    d, bands, x0 = _body(page, box, rows)
    y0 = max(0, int(box[1] * S))
    if len(bands) != len(rows) or not cols or not bands:
        return cols, None
    h = float(np.median([b - t for t, b in bands]))
    raw = d
    d = no_rules(d, h)
    width = d.shape[1]
    spans = [(max(0, int(a * S) - x0), min(width, int(b * S) - x0)) for a, b in cols]
    spans = [c for c in spans if c[1] - c[0] >= 6]
    if not spans:
        return cols, None
    shift: Shift = _tilt(d, bands, spans, h) or (lambda x, y: 0.0)
    lines = _line_pieces(d, bands, shift, h)
    spans = _add_missing(spans, lines, d, bands, shift, h)
    spans = _split_at_rules(spans, lines, raw & ~d, h)
    spans = _split_pairs(spans, lines, h)
    spans = _join_spaced(spans, lines, raw & ~d, h)
    out = {}
    for i, (t, b) in enumerate(bands):
        held: list[list[tuple[int, int, float]]] = [[] for _ in spans]
        for p, q in lines[i]:
            ov = [min(q, r) - max(p, c) for c, r in spans]
            k = int(np.argmax(ov))
            if ov[k] > 0:
                held[k].append((p, q, ov[k] / (q - p)))
        for k, (left, right) in enumerate(spans):
            o = shift((left + right) / 2, (t + b) / 2)
            own = [a for a in held[k] if a[2] >= 0.5]
            lo = min([a[0] for a in own] + [left]) if own else left
            hi = max([a[1] for a in own] + [right]) if own else right
            for j, others in enumerate(held):  # never reach into a neighbour
                for a in others:
                    if j < k and a[2] >= 0.5 and a[1] > lo:
                        lo = min(a[1] + 1, min([w[0] for w in own], default=a[1] + 1))
                    if j > k and a[2] >= 0.5 and a[0] < hi:
                        hi = max(a[0] - 1, max([w[1] for w in own], default=a[0] - 1))
            if hi - lo < 6:
                lo, hi = left, right
            out[i, k] = (
                (t + o + y0) / S,
                (b + o + y0) / S,
                max(0, lo + x0) / S,
                min(page.shape[1] - 1, hi + x0) / S,
            )
    return [((a + x0) / S, (b + x0) / S) for a, b in spans], out
