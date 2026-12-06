"""Optional vowel and cantillation marks in Arabic and Hebrew text.

Arabic harakat and Hebrew points are usually left out of running text and
written in only some documents (legal, religious, teaching). Keyword
matching strips them from both the indexed text and the query, so a voweled
page and an unvoweled query (or the reverse) still match. Stripping is
limited to general category ``Mn`` inside the Hebrew and Arabic blocks, plus
tatweel (U+0640, a stretching character): separators such as U+06DD,
spacing letters such as U+06E5, and Hebrew punctuation such as maqaf are
kept. Indic marks are spelling, not optional, and are never touched.
"""

from __future__ import annotations

import re
import unicodedata

_BLOCKS = ((0x0590, 0x05FF), (0x0600, 0x06FF), (0x0870, 0x08FF))
_TATWEEL = "ـ"

STRIP_CHARS: frozenset[str] = frozenset(
    {
        chr(cp)
        for lo, hi in _BLOCKS
        for cp in range(lo, hi + 1)
        if unicodedata.category(chr(cp)) == "Mn"
    }
    | {_TATWEEL}
)

_STRIP_RE = re.compile("[" + "".join(re.escape(c) for c in sorted(STRIP_CHARS)) + "]")


def has_strippable(text: str) -> bool:
    """True when *text* holds at least one mark that `strip_marks` removes."""
    return _STRIP_RE.search(text) is not None


def strip_marks(text: str) -> str:
    """Remove Arabic/Hebrew optional marks; returns *text* itself when none."""
    if not has_strippable(text):
        return text
    return _STRIP_RE.sub("", text)


def strip_with_map(text: str) -> tuple[str, list[int]]:
    """Strip like `strip_marks` and map each kept character to its source.

    ``index[i]`` is the position in *text* of character ``i`` of the stripped
    string; a final entry ``len(text)`` lets a half-open span ``[a, b)`` of the
    stripped string map to ``[index[a], index[b])`` in the original.
    """
    kept: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch not in STRIP_CHARS:
            kept.append(ch)
            index.append(i)
    index.append(len(text))
    return "".join(kept), index
