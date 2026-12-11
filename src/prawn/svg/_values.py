"""Internal: parsers for SVG attribute values (numbers, lengths, lists, transforms, paints).

Every parser raises ``BadValue`` (malformed) or ``Unsupported`` (well formed,
but outside prawn's subset). The reader turns those into
``SvgParseError`` / ``UnsupportedFeatureError`` in strict mode, or into
warnings in lenient mode. Only ASCII syntax is accepted: Python's ``float()``
would also take ``"nan"``, ``"1_000"`` or non-ASCII digits, so every number
is matched against the SVG grammar first.
"""

import math
import re

from prawn.color import Color
from prawn.errors import ValidationError
from prawn.geometry import Affine
from prawn.model.style import INHERIT, Inherit


class BadValue(Exception):
    """A malformed value (an SVG error)."""


class Unsupported(Exception):
    """A valid SVG value that prawn does not support."""


WSP = " \t\n\r"
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_SEP = re.compile(r"[ \t\n\r]*(?:,[ \t\n\r]*)?", re.ASCII)
_UNIT = re.compile(r"[a-zA-Z%]+", re.ASCII)


def to_float(text: str) -> float:
    """Convert a string that already matched NUMBER; reject overflow to infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise BadValue(f"number out of range: {_short(text)}")
    return value


def _short(text: str) -> str:
    return repr(text if len(text) <= 40 else text[:37] + "...")


def number(text: str) -> float:
    """A plain SVG number, surrounding whitespace allowed."""
    s = text.strip(WSP)
    if NUMBER.fullmatch(s) is None:
        raise BadValue(f"expected a number, got {_short(text)}")
    return to_float(s)


def length(text: str) -> float:
    """A number, optionally with the unit ``px``. Other units are unsupported."""
    s = text.strip(WSP)
    m = NUMBER.match(s)
    if m is None:
        raise BadValue(f"expected a length, got {_short(text)}")
    rest = s[m.end() :]
    if rest and rest != "px":
        if rest[0] in WSP + ",":
            raise Unsupported(f"lists of values are not supported, got {_short(text)}")
        if _UNIT.fullmatch(rest):
            raise Unsupported(f"unit {rest!r} is not supported (only plain numbers and px)")
        raise BadValue(f"expected a length, got {_short(text)}")
    return to_float(m.group())


def non_negative_length(text: str) -> float:
    value = length(text)
    if value < 0:
        raise BadValue(f"must be >= 0, got {_short(text)}")
    return value


def number_list(text: str) -> list[float]:
    """Numbers separated by whitespace and/or one comma (SVG ``<list-of-numbers>``)."""
    out: list[float] = []
    s = text
    n = len(s)
    i = _skip_sep(s, 0)
    if "," in s[:i]:
        raise BadValue(f"unexpected comma in {_short(text)}")
    while i < n:
        m = NUMBER.match(s, i)
        if m is None:
            raise BadValue(f"expected a number at offset {i} in {_short(text)}")
        out.append(to_float(m.group()))
        i = m.end()
        j = _skip_sep(s, i)
        if "," in s[i:j] and j >= n:
            raise BadValue(f"trailing comma in {_short(text)}")
        i = j
    return out


def _skip_sep(s: str, i: int) -> int:
    """Index after whitespace and at most one comma starting at ``i``."""
    m = _SEP.match(s, i)
    return i if m is None else m.end()


def length_list(text: str) -> list[float]:
    """A list of lengths; each may carry ``px``."""
    out: list[float] = []
    for part in re.split(r"[ \t\n\r]*,[ \t\n\r]*|[ \t\n\r]+", text.strip(WSP)):
        if not part:
            raise BadValue(f"expected a list of lengths, got {_short(text)}")
        out.append(length(part))
    return out


def opacity(text: str) -> float:
    """A number or percentage, clamped to [0, 1] (CSS Color 4)."""
    s = text.strip(WSP)
    percent = s.endswith("%")
    value = number(s[:-1] if percent else s)
    if percent:
        value /= 100.0
    return min(1.0, max(0.0, value)) + 0.0


def paint(text: str) -> Color | Inherit | None:
    """``none``, ``inherit`` or a color."""
    s = text.strip(WSP)
    low = s.lower()
    if low == "none":
        return None
    if low == "inherit":
        return INHERIT
    if low in ("currentcolor", "context-fill", "context-stroke") or low.startswith("url("):
        raise Unsupported(f"paint {s!r} is not supported (only colors and 'none')")
    try:
        return Color.parse(s)
    except ValidationError as err:
        raise BadValue(err.message) from None


# --- transform lists (SVG 1.1, 7.6) ---

_FUNC = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)[ \t\n\r]*\(", re.ASCII)
_ARITIES: dict[str, tuple[int, ...]] = {
    "matrix": (6,),
    "translate": (1, 2),
    "scale": (1, 2),
    "rotate": (1, 3),
    "skewX": (1,),
    "skewY": (1,),
}


def transform(text: str) -> Affine:
    """Parse a transform list into one matrix (functions compose left to right)."""
    s = text
    n = len(s)
    result: Affine | None = None
    i = _skip_wsp(s, 0)
    expect_item = False
    while i < n:
        m = _FUNC.match(s, i)
        if m is None:
            raise BadValue(f"expected a transform function at offset {i} in {_short(text)}")
        name = m.group(1)
        close = s.find(")", m.end())
        if close == -1:
            raise BadValue(f"missing ')' in {_short(text)}")
        args = number_list(s[m.end() : close])
        if len(args) not in _ARITIES[name]:
            raise BadValue(f"{name}() takes {' or '.join(map(str, _ARITIES[name]))} arguments")
        try:
            t = _make(name, args)
        except ValidationError as err:
            raise BadValue(f"{name}(): {err.message}") from None
        result = t if result is None else _compose(result, t)
        i = _skip_wsp(s, close + 1)
        expect_item = False
        if i < n and s[i] == ",":
            i = _skip_wsp(s, i + 1)
            expect_item = True
    if expect_item:
        raise BadValue(f"trailing comma in {_short(text)}")
    return Affine() if result is None else result


def _skip_wsp(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i] in WSP:
        i += 1
    return i


def _compose(a: Affine, b: Affine) -> Affine:
    try:
        return a @ b
    except ValidationError:
        raise BadValue("transform overflows") from None


def _make(name: str, a: list[float]) -> Affine:
    match name:
        case "matrix":
            return Affine(*a)
        case "translate":
            return Affine.translate(a[0], a[1] if len(a) == 2 else 0.0)
        case "scale":
            return Affine.scale(a[0], a[1] if len(a) == 2 else None)
        case "rotate":
            return Affine.rotate(a[0], (a[1], a[2]) if len(a) == 3 else None)
        case "skewX":
            return Affine.skew_x(a[0])
        case _:
            return Affine.skew_y(a[0])
