"""Link native tables with the opt-in add-on's tables (spec shape C).

Native tables keep their order and index; add-on tables follow. A native
and an add-on table whose boxes overlap (IoU >= 0.5, matched one to one,
best IoU first) share a ``group_id``. A pair that agrees cell for cell,
header included, collapses to the native table with
``confirmed_by: "layout_model"``. Neither is marked preferred: overlap says
where two extractions are, not which is right.
"""

from __future__ import annotations

import re
from typing import Any

GROUP_IOU = 0.5

_WS = re.compile(r"\s+")
_LONE_SIGN = re.compile(r"\$\s+(?=[\d(.-])|(?<=[\d)])\s+%")


def normalise_cell(s: str) -> str:
    """Collapse whitespace and glue a lone $ / % to its number."""
    return _LONE_SIGN.sub(
        lambda m: m.group(0).replace(" ", ""), _WS.sub(" ", s).strip()
    )


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _cells(t: dict[str, Any]) -> list[list[str]]:
    return [[normalise_cell(str(c)) for c in row] for row in [t["header"], *t["rows"]]]


def merge(
    native: list[dict[str, Any]], addon: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """New list of new dicts; never mutates its inputs (native dicts come from
    the cache)."""
    out = [{**t, "source": "native", "group_id": None} for t in native]
    extra = [{**t, "source": "layout_model", "group_id": None} for t in addon]
    pairs = sorted(
        (
            (_iou(n["bbox"], a["bbox"]), i, j)
            for i, n in enumerate(out)
            for j, a in enumerate(extra)
        ),
        key=lambda p: (-p[0], p[1], p[2]),
    )
    used_n: set[int] = set()
    used_a: set[int] = set()
    collapsed: set[int] = set()
    next_group = 0
    for iou, i, j in pairs:
        if iou < GROUP_IOU or i in used_n or j in used_a:
            continue
        used_n.add(i)
        used_a.add(j)
        if _cells(out[i]) == _cells(extra[j]):
            out[i]["confirmed_by"] = "layout_model"
            if "reread" in extra[j]:
                out[i]["reread"] = extra[j]["reread"]
            collapsed.add(j)
            continue
        out[i]["group_id"] = extra[j]["group_id"] = next_group
        next_group += 1
    for j, t in enumerate(extra):
        if j not in collapsed:
            t["index"] = len(out)
            out.append(t)
    return out
