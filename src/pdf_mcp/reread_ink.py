"""Ink primitives for the scanned-table re-read, on numpy alone.

Connected marks, straight-run removal and small dilations over a boolean
"dark pixel" array. These stand in for the few image-morphology calls the
method needs, so the table add-on gains no dependency.
"""

from __future__ import annotations

import numpy as np

#: Grey level under which a pixel counts as ink.
DARK = 140
#: Render resolution of the re-read, and its pixels per PDF point.
DPI = 400
SCALE = DPI / 72


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open (start, stop) spans of the true stretches of a 1-D mask."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


class Marks:
    """Connected marks of a mask (touching at corners counts).

    ``labels`` holds 0 for paper and 1..count for marks, numbered in reading
    order of each mark's first pixel. ``box[i]`` is (y0, y1, x0, x1),
    half-open, and ``size[i]`` the pixel count; index 0 is unused.
    """

    def __init__(self, mask: np.ndarray) -> None:
        h, w = mask.shape
        edge = np.zeros((h, w + 2), np.int8)
        edge[:, 1:-1] = mask
        step = np.diff(edge, axis=1)
        rows, start = np.nonzero(step == 1)
        _, stop = np.nonzero(step == -1)
        n = len(rows)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        first = np.searchsorted(rows, np.arange(h + 1)).tolist()
        s, e = start.tolist(), stop.tolist()
        for y in range(1, h):
            a, a_end = first[y - 1], first[y]
            b, b_end = first[y], first[y + 1]
            while a < a_end and b < b_end:
                if s[a] <= e[b] and s[b] <= e[a]:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
                if e[a] < e[b]:
                    a += 1
                else:
                    b += 1
        root = np.array([find(i) for i in range(n)], int)
        uniq, ident = np.unique(root, return_inverse=True)
        ident = ident + 1
        self.count = len(uniq)
        paint = np.zeros((h, w + 1), np.int32)
        np.add.at(paint, (rows, start), ident)
        np.add.at(paint, (rows, stop), -ident)
        self.labels: np.ndarray = np.cumsum(paint, axis=1)[:, :w]
        k = self.count + 1
        y0 = np.full(k, h)
        y1 = np.zeros(k, int)
        x0 = np.full(k, w)
        x1 = np.zeros(k, int)
        np.minimum.at(y0, ident, rows)
        np.maximum.at(y1, ident, rows + 1)
        np.minimum.at(x0, ident, start)
        np.maximum.at(x1, ident, stop)
        self.box: np.ndarray = np.c_[y0, y1, x0, x1]
        self.size: np.ndarray = np.bincount(ident, weights=stop - start, minlength=k)

    @property
    def height(self) -> np.ndarray:
        h: np.ndarray = self.box[:, 1] - self.box[:, 0]
        return h

    @property
    def width(self) -> np.ndarray:
        w: np.ndarray = self.box[:, 3] - self.box[:, 2]
        return w


def _run_length(mask: np.ndarray) -> np.ndarray:
    """For every true pixel, the length of the vertical run it sits in."""
    count = np.cumsum(mask, axis=0)
    base = np.maximum.accumulate(np.where(mask, 0, count), axis=0)
    down = count - base
    flipped = mask[::-1]
    count = np.cumsum(flipped, axis=0)
    base = np.maximum.accumulate(np.where(flipped, 0, count), axis=0)
    up = (count - base)[::-1]
    out: np.ndarray = np.where(mask, down + up - 1, 0)
    return out


def long_runs(mask: np.ndarray, length: int, axis: int) -> np.ndarray:
    """Pixels on a straight run of at least ``length`` along ``axis``."""
    if length <= 1:
        return mask.copy()
    if axis == 1:
        return long_runs(mask.T, length, 0).T
    out: np.ndarray = _run_length(mask) >= length
    return out


def spread(mask: np.ndarray, reach: int, axis: int) -> np.ndarray:
    """Grow the mask by ``reach`` pixels both ways along ``axis``."""
    out = mask.copy()
    if mask.ndim == 1:
        for k in range(1, reach + 1):
            out[k:] |= mask[:-k]
            out[:-k] |= mask[k:]
        return out
    if axis == 1:
        return spread(mask.T, reach, 0).T
    for k in range(1, reach + 1):
        out[k:] |= mask[:-k]
        out[:-k] |= mask[k:]
    return out


def grow(mask: np.ndarray, steps: int) -> np.ndarray:
    """Grow the mask ``steps`` times by its four direct neighbours."""
    out = mask
    for _ in range(steps):
        out = spread(out, 1, 0) | spread(out, 1, 1)
    return out


def no_rules(ink: np.ndarray, glyph: float) -> np.ndarray:
    """Ink without printed rules: straight runs far longer than a digit."""
    upright = long_runs(ink, int(2.2 * glyph), 0)
    level = long_runs(ink, int(3 * glyph), 1)
    out: np.ndarray = ink & ~spread(upright, 2, 1) & ~spread(level, 2, 0)
    return out


def _median9(a: np.ndarray) -> np.ndarray:
    """9 x 9 median filter, edges mirrored."""
    padded = np.pad(a, 4, mode="symmetric")
    view = np.lib.stride_tricks.sliding_window_view(padded, (9, 9))
    out: np.ndarray = np.median(view.reshape(*a.shape, 81), axis=2)
    return out.astype(a.dtype)


def level_page(page: np.ndarray) -> np.ndarray:
    """Grey or unevenly lit paper to near white and faint ink to dark.

    One ink threshold then fits every page. A page that is already white
    with dark ink comes back unchanged.
    """
    from PIL import Image

    k = 24
    h, w = page.shape[0] // k * k, page.shape[1] // k * k
    if not h or not w:
        return page
    tiles = page[:h, :w].reshape(h // k, k, w // k, k).swapaxes(1, 2)
    bright = np.sort(tiles.reshape(h // k, w // k, -1), axis=2)[:, :, int(0.8 * k * k)]
    bg = _median9(bright).astype(np.float32)
    paper = float(np.median(bg))
    sample = page[::4, ::4]
    dark = sample[sample < 0.7 * paper]
    ink = float(np.percentile(dark, 25)) if dark.size > 200 else 0.0
    if paper >= 215 and np.percentile(bg, 5) >= 200 and ink <= 90:
        return page
    small = Image.fromarray(np.clip(bg, 1, 255).astype(np.uint8))
    size = (page.shape[1], page.shape[0])
    full = np.asarray(small.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    lo = min(ink / max(paper, 1), 0.6) * 0.8 if ink > 60 else 0.0
    out = (page / full - lo) / (1 - lo) * 250
    levelled: np.ndarray = np.clip(out, 0, 255).astype(np.uint8)
    return levelled
