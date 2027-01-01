"""Rules for re-read scanned-table cells (issue #117). Pure logic, text only.

A numeric cell of a scanned table is read again from the page image by more
than one OCR reader. This module decides what the re-read value is worth:

- ``canon`` turns one printed number into a comparable value.
- ``column_format`` and ``clean`` tidy a reading using the rest of its column.
- ``matches_stored`` says whether the scan's stored text supports a reading.
- ``is_confirmed`` and ``table_refused`` give the per-cell and per-table
  verdicts behind ``reread_status``.

"Confirmed" means a second source gave the same value. On test scans such
values were right about 99% of the time; it is a strong signal, not a
guarantee, so callers keep the stored text beside the re-read value.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

#: Share of a table's cells on which the second reader may disagree with the
#: main reader before no cell of that table is confirmed.
TABLE_DISAGREE_LIMIT = 0.15
#: Fewer cells with two or more digits than this: the table is never refused.
TABLE_MIN_CELLS = 8

_SIGNS = "-+±−–"
_MINUS = "-−–"
_NUM = re.compile(r"[-+±−–]?\s?(\d+)(?:\.(\d+))?$")
_LEAD = re.compile(r"[-+±−–]?\s?\.(\d+)$")
_THOUSANDS = re.compile(r"[-+±−–]?\d{1,3}(,\d{3})+(\.\d{1,2})?")
_SEP = re.compile(r"\D*?(\d+)\s?[-*•·:.]\s?(\d+)\D*$")
_CLEAN_NUMBER = re.compile(r"-?\d*\.?\d+")
_EDGE_NOISE = "~*'`°·"
_LETTER_DIGITS = str.maketrans({"o": "0", "O": "0", "l": "1", "I": "1"})
_DASHES = str.maketrans({"–": "-", "—": "-", "‐": "-"})
# Letters an OCR layer writes where the page has a digit.
_CONFUSED = str.maketrans(
    {
        "O": "0", "o": "0", "Q": "0", "D": "0", "l": "1", "I": "1", "i": "1",
        "|": "1", "!": "1", "j": "1", "S": "5", "s": "5", "B": "8", "Z": "2",
        "z": "2", "a": "2", "t": "1", "U": "4", "h": "4", "k": "4", "g": "9",
        "q": "9", "b": "6", "G": "6", "T": "7",
    }  # fmt: skip
)

#: (usual number of decimals, typical size of a whole-number column, whether
#: the column's numbers start with 0 where a raised point was lost)
ColumnFormat = tuple[int | None, float | None, bool]
NO_FORMAT: ColumnFormat = (None, None, False)


def _digits(text: str | None) -> str:
    return re.sub(r"\D", "", text or "")


def canon(text: str | None) -> str | None:
    """One plain number as canonical text, else None. The sign is kept."""
    s = re.sub(r"\s+", "", str(text or "")).replace("·", ".")
    s = s.strip("*†‡§°%()[]")
    negative = bool(re.match(r"[-−–]", s))
    s = s.lstrip("+-−–±")
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    s = s.replace(",", ".")
    if not re.fullmatch(r"\d+(\.\d*)?|\.\d+", s):
        return None
    value = str(float(s))
    return "-" + value if negative and float(value) else value


def tidy(text: str | None) -> str:
    """Edge marks dropped, a thousands comma closed up, a raised point as '.'."""
    s = re.sub(r"(?<=\d)\s?,\s?(?=\d{3}(?!\d))", ",", (text or "").strip())
    s = s.replace("·", ".").replace("()", "0")
    s = re.sub(r"^[|\[\]!;:,'\"\s]+(?=[-+±.\d])", "", s)
    return re.sub(r"[\s|\[\]!;:,'\"]+$", "", s)


def _decimals(text: str) -> int | None:
    if _THOUSANDS.fullmatch(text):
        return len(text.split(".")[1]) if "." in text else 0
    m = _NUM.match(text) or _LEAD.match(text)
    if not m:
        return None
    return len(m[m.lastindex or 1]) if "." in text else 0


def column_format(texts: Sequence[str | None]) -> ColumnFormat:
    """What the readings of one column have in common."""
    tidied = [tidy(t) for t in texts]
    decs = [k for k in map(_decimals, tidied) if k is not None]
    plain = [k for k in decs if k != 3]
    long = [t for t in tidied if len(re.findall(r"\d", t)) >= 3]
    lead = len(long) >= 4 and sum(
        bool(re.fullmatch(r"\W?0\d{2,}", t)) for t in long
    ) >= 0.6 * len(long)
    if len(decs) < 4:
        return None, None, lead
    three = [t for t in texts if re.fullmatch(r"\d{1,3}[.·]\d{3}", (t or "").strip())]
    true_three = sum("·" in (t or "") or (t or "").strip()[0] == "0" for t in three)
    if len(three) >= 4 and true_three >= 0.2 * len(three):
        plain = decs  # raised points or 0.106: three decimals, not thousands
    usual, count = Counter(decs).most_common(1)[0]
    zero = sum(k == 0 for k in decs)
    whole = zero >= 2 and zero >= 0.9 * len(plain)
    sizes = sorted(
        v
        for t in tidied
        if _decimals(t) == 0 and (v := abs(float(re.sub(r"[^\d]", "", t))))
    )
    return (
        usual if usual and count >= 0.6 * len(decs) else None,
        sizes[len(sizes) // 2] if whole and sizes else None,
        lead,
    )


def clean(
    reading: str | None, fmt: ColumnFormat = NO_FORMAT, stored: str | None = None
) -> str | None:
    """A reading tidied with its column's format and the stored text in view."""
    usual, whole, lead = fmt
    t = tidy(reading)
    stored_tidy = tidy(stored)
    if (
        re.fullmatch(r"\d{1,3}\.\d{3}", t)
        and _THOUSANDS.fullmatch(stored_tidy)
        and stored_tidy.replace(",", ".") == t
    ):
        return stored_tidy
    if not re.search(r"\d", t):
        return reading
    if re.fullmatch(r"[-+±−–]?0,\d+", t):  # 0,106: no whole number starts with 0
        return t.replace(",", ".")
    if re.fullmatch(r"[-+±−–]?\d*\.\d{3}(\s\d{3,4})+", t):  # .939 1483
        return re.sub(r"\s", "", t)
    t = re.sub(r"^(?:[.•·…_-]\s*){3,}(?=\d)", "", t)  # leader dots
    if re.fullmatch(r"0\d{2,}", t) and (
        re.fullmatch(r"\W{1,2}\d{%d}" % len(t), (stored or "").strip()) or lead
    ):
        t = "." + t  # raised point lost: .01548
    if "," in t and re.fullmatch(r"\d{1,3}([.,]\d{3})+", t):
        t = t.replace(".", ",")
    # A footnote sign read as a digit.
    m = re.fullmatch(r"([\d.\s]+?)\s?[§$‡†*]+", stored_tidy)
    if m and _decimals(re.sub(r"\s|\.(?=\s?\.)", "", m[1])) is not None:
        base = re.sub(r"\.+", ".", re.sub(r"\s", "", m[1]))
        if re.fullmatch(re.escape(base) + r"\d", t):
            t = base
    t = re.sub(r"(?<=\d)\s?[tf$§‡†*c]{1,2}$", "", t)
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+\.\d{1,2}", t):
        cut = t.rindex(".")
        return t[:cut].replace(".", "").replace(",", "") + t[cut:]
    if whole and re.fullmatch(r"\d{1,3}\.\d{3}", t) and float(t):
        # 1.134 for 1,134: only if 1134 is nearer the column's usual size.
        as_thousands = abs(math.log(float(t) * 1000 / whole))
        if as_thousands < abs(math.log(float(t) / whole)):
            return t.replace(".", ",")
    if usual:
        m = re.fullmatch(r"([-+±−–]?\d+)\s?[\s:'*•-]\s?(\d{%d})" % usual, t)
        if m:
            return f"{m[1]}.{m[2]}"
        m = re.fullmatch(r"([-+±−–]?\d*\.\d{%d}) [1l|]" % usual, t)
        if m:
            return m[1]  # a column rule read as 1
    return t


def one_number(text: str | None) -> bool:
    return len(re.findall(r"\d+(?:[.,]\d+)*", tidy(text))) == 1


def is_fragment(reading: str | None, stored: str | None) -> bool:
    """000 or 0154, or stored text that stops at a comma: part of a number."""
    return bool(
        re.fullmatch(r"0\d+", tidy(reading))
        or re.search(r"\d\s?,\s*$|^\s*,\s?\d", stored or "")
    )


def _normalize(text: str) -> str:
    t = text.translate(_LETTER_DIGITS).strip(_EDGE_NOISE + " \t\n")
    t = re.sub(r"\s+", "", t).replace("·", ".").replace("−", "-")
    return t[1:] if t.startswith("+") else t


def _strict_value(text: str | None, is_reading: bool = False) -> str | None:
    if not text or not text.strip():
        return None
    t = text
    if is_reading:
        t = t.translate(_DASHES).strip()
        if t.startswith("·"):
            t = "." + t[1:]
        t = t.rstrip(".").strip()
    t = t.lstrip()
    if t.startswith("·"):
        t = "." + t[1:]
    return _normalize(t) or None


def _malformed(text: str | None) -> bool:
    return text is None or not _CLEAN_NUMBER.fullmatch(_normalize(text))


def _lcs(a: str, b: str) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            prev, row[j + 1] = row[j + 1], (
                prev + 1 if x == y else max(row[j + 1], row[j])
            )
    return row[-1]


def _mark_ok(stored: str, reading: str) -> bool:
    """A mark between digits in the stored text needs a decimal mark in ours."""
    s = stored.translate(_CONFUSED)
    return (
        not re.search(r"\d\s*[^\w\s]+\s*\d", s)
        or bool(re.search(r"\d[.,]\d", reading))
        or bool(re.search(r"^[.,]\d", reading.strip()))
    )


def _digits_ok(stored: str, reading: str) -> bool:
    """All but one digit of the reading appear in order in the stored text."""
    s, d = _digits(stored.translate(_CONFUSED)), _digits(reading)
    common = _lcs(s, d)
    return len(d) >= len(s) and common >= len(d) - 1 and common >= 1


def _doubt(stored: str, reading: str) -> bool:
    """Stored text is two digit groups around one mark, with other digits."""
    m = _SEP.match(stored.strip())
    return m is not None and "'" not in stored and _digits(reading) != m[1] + m[2]


def _only_mark_differs(stored: str, reading: str) -> bool:
    m = re.fullmatch(r"[-+±−–]?(\d*)\.(\d+)", tidy(reading))
    q = _SEP.match(stored.strip())
    return m is not None and q is not None and (m[1], m[2]) == (q[1], q[2])


def matches_stored(reading: str | None, stored: str | None) -> bool:
    """The scan's stored text supports this reading.

    Either both say the same number, or the stored text is a garbled form of
    it: the same digits in order with at most one missing, and a decimal mark
    wherever the stored text has a mark between digits.
    """
    if canon(reading) is None or not stored or reading is None:
        return False
    same = _strict_value(stored) == _strict_value(reading, True)
    same = same or _only_mark_differs(stored, reading)
    if not same:
        garbled = _malformed(stored) and not _malformed(reading)
        if not (
            garbled
            and _mark_ok(stored, reading)
            and _digits_ok(stored, reading)
            and not _doubt(stored, reading)
        ):
            return False
    return one_number(reading) and not is_fragment(reading, stored)


def _no_near_miss(reading: str, stored: str | None) -> bool:
    """Stored text is another number, but not a misreading or a cut of ours."""
    mine, theirs = _digits(reading), _digits(stored)
    if theirs == mine or mine in [_digits(t) for t in re.split(r"\s+", stored or "")]:
        return True
    if len(theirs) == len(mine):
        return sum(a != b for a, b in zip(theirs, mine)) >= 3
    return mine not in theirs and theirs not in mine


@dataclass(frozen=True)
class CellReadings:
    """What is known about one cell. Readings are already ``clean``-ed.

    ``second`` and ``tesseract`` read the cleaned cell picture, ``plain`` is
    the second reader on the untouched picture. ``sign_unsure`` marks a number
    beside a sign column whose own sign could not be told.
    """

    reading: str | None
    stored: str | None = None
    second: str | None = None
    tesseract: str | None = None
    plain: str | None = None
    sign_unsure: bool = False


def _join_decimal_space(reading: str) -> str:
    """'20. 1': a stray space beside the decimal point only."""
    return re.sub(r"(?<=\d)\s?\.\s?(?=\d)", ".", tidy(reading))


def is_confirmed(cell: CellReadings) -> bool:
    """Whether a second source gave the same value as the main reader."""
    if not cell.reading:
        return False
    stored_ok = matches_stored(cell.reading, cell.stored)
    reading = _join_decimal_space(cell.reading)
    value = canon(reading)
    if value is None or cell.sign_unsure:
        return False
    plain = canon(cell.plain)
    if plain is not None and plain != value:
        return False
    second_agrees = canon(cell.second) == value
    if stored_ok and second_agrees:
        return True
    if not (second_agrees and canon(cell.tesseract) == value):
        return False
    if not one_number(reading) or is_fragment(reading, cell.stored):
        return False
    stored_value = canon(tidy(cell.stored)) if cell.stored else None
    return stored_value in (None, value) or _no_near_miss(reading, cell.stored)


def table_refused(cells: Sequence[CellReadings]) -> bool:
    """The readers disagree too often for any cell of this table to be confirmed."""
    votes = [
        canon(c.second) != canon(c.reading)
        for c in cells
        if c.reading and len(_digits(c.reading)) >= 2
    ]
    return len(votes) >= TABLE_MIN_CELLS and (
        sum(votes) > TABLE_DISAGREE_LIMIT * len(votes)
    )


def cell_status(cell: CellReadings, refused: bool = False) -> str:
    """``confirmed``, ``unconfirmed`` or ``none`` for one cell."""
    if not cell.reading or canon(cell.reading) is None:
        return "none"
    return "confirmed" if not refused and is_confirmed(cell) else "unconfirmed"
