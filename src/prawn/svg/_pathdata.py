"""Internal: the SVG path data grammar (SVG 2, section 9.3.9).

``parse_path_data`` returns absolute segments as ``(command, args)`` pairs
ready for ``prawn.Path``. It accepts relative commands, implicit repeated
commands (pairs after ``M`` are ``L``), numbers without separators
(``"M-1-2"``, ``".5.5"``) and arc flags without separators
(``"a1 1 0 00 1 1"``). On the first syntax error it stops and returns the
segments read so far together with an error message, because SVG renders a
path up to its first error. The segment limit is enforced while reading.
"""

import math

from prawn.svg._values import NUMBER, WSP, BadValue, to_float

_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
_COMMANDS = frozenset("MLHVCSQTAZmlhvcsqtaz")
_NUMBER_START = frozenset("0123456789+-.")

type Segments = list[tuple[str, tuple[float, ...]]]


class SegmentLimit(Exception):
    """More segments than ``max_path_segments``."""


class _Scanner:
    __slots__ = ("i", "n", "s")

    def __init__(self, s: str) -> None:
        self.s = s
        self.n = len(s)
        self.i = 0

    def wsp(self) -> None:
        s, n, i = self.s, self.n, self.i
        while i < n and s[i] in WSP:
            i += 1
        self.i = i

    def comma_wsp(self) -> bool:
        """Skip whitespace and at most one comma; return whether a comma was seen."""
        self.wsp()
        if self.i < self.n and self.s[self.i] == ",":
            self.i += 1
            self.wsp()
            return True
        return False

    def number(self) -> float:
        m = NUMBER.match(self.s, self.i)
        if m is None:
            raise BadValue(f"expected a number at offset {self.i}")
        self.i = m.end()
        return to_float(m.group())

    def flag(self) -> float:
        if self.i < self.n and self.s[self.i] in "01":
            self.i += 1
            return float(self.s[self.i - 1])
        raise BadValue(f"expected an arc flag (0 or 1) at offset {self.i}")


def parse_path_data(data: str, max_segments: int) -> tuple[Segments, str | None]:
    """Absolute segments and ``None``, or the valid prefix and an error message."""
    out: Segments = []
    try:
        _parse(data, max_segments, out)
    except BadValue as err:
        return out, str(err)
    return out, None


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise BadValue("coordinate out of range")
    return value


def _parse(data: str, max_segments: int, out: Segments) -> None:
    sc = _Scanner(data)
    sc.wsp()
    if sc.i >= sc.n:
        return
    cx = cy = 0.0  # current point
    sx = sy = 0.0  # start of the current subpath
    cmd = ""
    while True:
        sc.wsp()
        if sc.i >= sc.n:
            return
        ch = data[sc.i]
        if ch in _COMMANDS:
            cmd = ch
            sc.i += 1
            sc.wsp()
        elif not cmd:
            raise BadValue("path data must start with a moveto command")
        elif cmd in "Zz" or ch not in _NUMBER_START:
            raise BadValue(f"unexpected {ch!r} at offset {sc.i}")
        elif cmd == "M":
            cmd = "L"  # implicit lineto after moveto
        elif cmd == "m":
            cmd = "l"
        if not out and cmd not in "Mm":
            raise BadValue("path data must start with a moveto command")
        if len(out) >= max_segments:
            raise SegmentLimit
        upper = cmd.upper()
        rel = cmd != upper and bool(out)  # a leading relative m is absolute
        if upper == "Z":
            out.append(("Z", ()))
            cx, cy = sx, sy
            continue
        args = _read_args(sc, upper)
        if rel:
            args = _absolute(upper, args, cx, cy)
        match upper:
            case "H":
                cx = args[0]
            case "V":
                cy = args[0]
            case "A":
                args = (abs(args[0]), abs(args[1]), *args[2:])
                cx, cy = args[5], args[6]
            case _:
                cx, cy = args[-2], args[-1]
        if upper == "M":
            sx, sy = cx, cy
        out.append((upper, args))
        # One comma may separate argument groups, but not end the data or precede a command.
        if sc.comma_wsp() and (sc.i >= sc.n or data[sc.i] in _COMMANDS):
            raise BadValue(f"unexpected comma before offset {sc.i}")


def _read_args(sc: _Scanner, upper: str) -> tuple[float, ...]:
    if upper == "A":
        values = [sc.number()]
        for k in range(1, 7):
            sc.comma_wsp()
            values.append(sc.flag() if k in (3, 4) else sc.number())
        return tuple(values)
    k = _ARITY[upper]
    values = [sc.number()]
    for _ in range(k - 1):
        sc.comma_wsp()
        values.append(sc.number())
    return tuple(values)


def _absolute(upper: str, a: tuple[float, ...], cx: float, cy: float) -> tuple[float, ...]:
    match upper:
        case "H":
            return (_finite(a[0] + cx),)
        case "V":
            return (_finite(a[0] + cy),)
        case "A":
            return (*a[:5], _finite(a[5] + cx), _finite(a[6] + cy))
        case _:
            return tuple(_finite(v + (cx if j % 2 == 0 else cy)) for j, v in enumerate(a))
