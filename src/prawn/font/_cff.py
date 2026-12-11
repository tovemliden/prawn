"""Internal: CFF (version 1) outlines with Type 2 charstrings.

Supports name-keyed and CID-keyed fonts (FDArray / FDSelect formats 0 and
3), local and global subroutines, hints (skipped: prawn does not hint) and
the flex operators. Subroutine nesting is limited to ``MAX_SUBR_DEPTH``
(the Type 2 limit), the argument stack to 48 entries, and the work per
glyph to ``MAX_OPS`` operators, so hostile charstrings cannot recurse or
loop without bound. The deprecated arithmetic operators and ``seac``
accents are not supported and raise ``FontError``.
"""

import math

from prawn.font._binary import Buf, FontError
from prawn.font._outline import Outline, Seg

MAX_SUBR_DEPTH = 10
MAX_STACK = 48
MAX_OPS = 200_000

# DICT operators (escaped operators are 1200 + second byte).
_CHARSTRINGS = 17
_PRIVATE = 18
_SUBRS = 19
_CHARSTRING_TYPE = 1206
_ROS = 1230
_FDARRAY = 1236
_FDSELECT = 1237


class Index:
    """A CFF INDEX: ``count`` byte strings located by an offset array.

    Construction is O(1): it checks the header, the first and last offsets
    and that the data fits. Each item's offsets are checked when the item is
    read, so hostile fonts with many large INDEXes cost nothing until used.
    """

    __slots__ = ("_buf", "_count", "_data", "_last", "_offsets", "_size", "end")

    def __init__(self, buf: Buf, pos: int) -> None:
        self._buf = buf
        count = buf.u16(pos)
        self._count = count
        if count == 0:
            self._size = 1
            self._offsets = self._data = pos + 2
            self._last = 1
            self.end = pos + 2
            return
        size = buf.u8(pos + 2)
        if not 1 <= size <= 4:
            raise buf.fail(f"INDEX offSize must be 1..4, got {size}")
        self._size = size
        self._offsets = pos + 3
        buf.need(self._offsets, (count + 1) * size)
        if self._offset(0) != 1:
            raise buf.fail("INDEX offsets must start at 1")
        self._last = self._offset(count)
        self._data = pos + 3 + (count + 1) * size - 1
        buf.need(self._data + 1, self._last - 1)
        self.end = self._data + self._last

    def _offset(self, i: int) -> int:
        return int.from_bytes(self._buf.raw(self._offsets + i * self._size, self._size))

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, i: int) -> Buf:
        if not 0 <= i < self._count:
            raise self._buf.fail(f"INDEX item {i} out of range ({self._count} items)")
        start, end = self._offset(i), self._offset(i + 1)
        if not 1 <= start <= end <= self._last:
            raise self._buf.fail("INDEX offsets must not decrease")
        return self._buf.sub(self._data + start, end - start)


def _parse_dict(d: Buf) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    operands: list[float] = []
    p = 0
    n = len(d)
    while p < n:
        b0 = d.u8(p)
        p += 1
        if b0 <= 21:
            op = b0
            if b0 == 12:
                op = 1200 + d.u8(p)
                p += 1
            out[op] = operands
            operands = []
            continue
        if b0 == 28:
            v: float = d.i16(p)
            p += 2
        elif b0 == 29:
            v = d.i32(p)
            p += 4
        elif b0 == 30:
            text = ""
            while True:
                byte = d.u8(p)
                p += 1
                hi, lo = byte >> 4, byte & 15
                done = False
                for nib in (hi, lo):
                    if nib == 15:
                        done = True
                        break
                    text += "0123456789.E?-?-"[nib] if nib != 12 else "E-"
                if done:
                    break
                if len(text) > 64:
                    raise d.fail("real number is too long")
            try:
                v = float(text)
            except ValueError:
                raise d.fail(f"bad real number {text!r}") from None
        elif 32 <= b0 <= 246:
            v = b0 - 139
        elif 247 <= b0 <= 250:
            v = (b0 - 247) * 256 + d.u8(p) + 108
            p += 1
        elif 251 <= b0 <= 254:
            v = -(b0 - 251) * 256 - d.u8(p) - 108
            p += 1
        else:
            raise d.fail(f"reserved DICT byte {b0}")
        operands.append(v)
        if len(operands) > MAX_STACK:
            raise d.fail("too many DICT operands")
    return out


def _int_operand(d: dict[int, list[float]], op: int, buf: Buf, index: int = 0) -> int:
    values = d.get(op)
    if values is None or len(values) <= index:
        raise buf.fail(f"DICT operator {op} is missing an operand")
    v = values[index]
    if not math.isfinite(v) or v != int(v) or v < 0:
        raise buf.fail(f"DICT operator {op} needs a non-negative integer, got {v}")
    return int(v)


def _local_subrs(t: Buf, top: dict[int, list[float]]) -> Index | None:
    if _PRIVATE not in top:
        return None
    size = _int_operand(top, _PRIVATE, t, 0)
    offset = _int_operand(top, _PRIVATE, t, 1)
    private = _parse_dict(t.sub(offset, size))
    if _SUBRS not in private:
        return None
    return Index(t, offset + _int_operand(private, _SUBRS, t))


class Cff:
    """Charstrings and subroutines of a CFF table."""

    __slots__ = ("_charstrings", "_fd_of", "_fdarray", "_global", "_locals", "_t")

    def __init__(self, t: Buf, num_glyphs: int) -> None:
        if len(t) < 4:
            raise t.fail("table is too short")
        if t.u8(0) != 1:
            raise t.fail(f"unsupported CFF major version {t.u8(0)}")
        names = Index(t, t.u8(2))
        tops = Index(t, names.end)
        strings = Index(t, tops.end)
        self._global = Index(t, strings.end)
        if len(tops) < 1:
            raise t.fail("no Top DICT")
        top = _parse_dict(tops[0])
        if top.get(_CHARSTRING_TYPE, [2]) != [2]:
            raise t.fail("only Type 2 charstrings are supported")
        self._charstrings = Index(t, _int_operand(top, _CHARSTRINGS, t))
        if len(self._charstrings) != num_glyphs:
            raise t.fail(f"{len(self._charstrings)} charstrings, but maxp says {num_glyphs} glyphs")
        self._t = t
        # Local subroutines per Font DICT, parsed when a glyph first needs
        # them (a CID font may list 65535 Font DICTs sharing one Private DICT).
        self._locals: dict[int, Index | None] = {}
        if _ROS in top:  # CID-keyed
            self._fdarray: Index | None = Index(t, _int_operand(top, _FDARRAY, t))
            self._fd_of = _fd_select(
                t, _int_operand(top, _FDSELECT, t), num_glyphs, len(self._fdarray)
            )
        else:
            self._fdarray = None
            self._fd_of = None
            self._locals[0] = _local_subrs(t, top)

    def _local(self, fd: int) -> Index | None:
        if fd in self._locals:
            return self._locals[fd]
        fdarray = self._fdarray
        if fdarray is None:  # pragma: no cover - name-keyed fonts fill _locals[0]
            raise FontError("CFF: no Font DICT array")
        local = _local_subrs(self._t, _parse_dict(fdarray[fd]))
        self._locals[fd] = local  # benign race: every thread computes the same value
        return local

    def outline(self, gid: int) -> Outline:
        local = self._local(self._fd_of[gid] if self._fd_of is not None else 0)
        return _Interpreter(gid, self._global, local).run(self._charstrings[gid])


def _fd_select(t: Buf, pos: int, num_glyphs: int, num_fds: int) -> tuple[int, ...]:
    fmt = t.u8(pos)
    if fmt == 0:
        fds = tuple(t.raw(pos + 1, num_glyphs))
    elif fmt == 3:
        n = t.u16(pos + 1)
        if n == 0:
            raise t.fail("FDSelect has no ranges")
        out: list[int] = []
        for i in range(n):
            first = t.u16(pos + 3 + 3 * i)
            fd = t.u8(pos + 5 + 3 * i)
            nxt = t.u16(pos + 6 + 3 * i)  # next range's first, or the sentinel
            if first != len(out) or nxt < first:
                raise t.fail("FDSelect ranges must be sorted and start at glyph 0")
            out.extend([fd] * (nxt - first))
        if len(out) < num_glyphs:
            raise t.fail("FDSelect does not cover every glyph")
        fds = tuple(out[:num_glyphs])
    else:
        raise t.fail(f"unsupported FDSelect format {fmt}")
    if any(fd >= num_fds for fd in fds):
        raise t.fail("FDSelect refers to a missing Font DICT")
    return fds


def _bias(count: int) -> int:
    return 107 if count < 1240 else 1131 if count < 33900 else 32768


class _Interpreter:
    """Runs one glyph's Type 2 charstring into M/L/C/Z segments."""

    def __init__(self, gid: int, gsubrs: Index, lsubrs: Index | None) -> None:
        self.gid = gid
        self.gsubrs = gsubrs
        self.lsubrs = lsubrs
        self.stack: list[float] = []
        self.nstems = 0
        self.x = 0.0
        self.y = 0.0
        self.out: list[Seg] = []
        self.open = False
        self.ops = 0
        self.ended = False

    def fail(self, message: str) -> FontError:
        return FontError(f"CFF: glyph {self.gid}: charstring: {message}")

    def run(self, code: Buf) -> Outline:
        self.execute(code, 0)
        if not self.ended:
            raise self.fail("ends without endchar")
        return tuple(self.out)

    # --- drawing ---

    def move(self, dx: float, dy: float) -> None:
        if self.open:
            self.out.append(("Z",))
            self.open = False
        self.x += dx
        self.y += dy

    def _start(self) -> None:
        if not self.open:
            self.out.append(("M", self.x, self.y))
            self.open = True

    def line(self, dx: float, dy: float) -> None:
        self._start()
        self.x += dx
        self.y += dy
        self.out.append(("L", self.x, self.y))

    def curve(self, dx1: float, dy1: float, dx2: float, dy2: float, dx3: float, dy3: float) -> None:
        self._start()
        x1, y1 = self.x + dx1, self.y + dy1
        x2, y2 = x1 + dx2, y1 + dy2
        self.x, self.y = x2 + dx3, y2 + dy3
        self.out.append(("C", x1, y1, x2, y2, self.x, self.y))

    # --- interpreter ---

    def args(self, name: str, ok: bool) -> list[float]:
        if not ok:
            raise self.fail(f"wrong number of arguments ({len(self.stack)}) for {name}")
        a = self.stack
        self.stack = []
        return a

    def execute(self, code: Buf, depth: int) -> None:
        # Read in place (no copy): a subroutine may be called many times.
        data = code.data
        p = code.start
        n = code.end
        stack = self.stack
        while p < n:
            self.ops += 1
            if self.ops > MAX_OPS:
                raise self.fail(f"more than {MAX_OPS} operations")
            b0 = data[p]
            p += 1
            # --- operands ---
            if b0 >= 32 or b0 == 28:
                if b0 <= 246 and b0 != 28:
                    v: float = b0 - 139
                elif b0 == 28:
                    if p + 2 > n:
                        raise self.fail("truncated number")
                    v = int.from_bytes(data[p : p + 2], signed=True)
                    p += 2
                elif b0 <= 250:
                    if p >= n:
                        raise self.fail("truncated number")
                    v = (b0 - 247) * 256 + data[p] + 108
                    p += 1
                elif b0 <= 254:
                    if p >= n:
                        raise self.fail("truncated number")
                    v = -(b0 - 251) * 256 - data[p] - 108
                    p += 1
                else:
                    if p + 4 > n:
                        raise self.fail("truncated number")
                    v = int.from_bytes(data[p : p + 4], signed=True) / 65536
                    p += 4
                stack = self.stack
                if len(stack) >= MAX_STACK:
                    raise self.fail(f"argument stack overflow (more than {MAX_STACK})")
                stack.append(v)
                continue
            stack = self.stack
            k = len(stack)
            # --- operators ---
            if b0 in (1, 3, 18, 23):  # hstem vstem hstemhm vstemhm
                self.nstems += k // 2
                self.stack = []
            elif b0 in (19, 20):  # hintmask cntrmask
                self.nstems += k // 2  # implicit vstem
                self.stack = []
                p += (self.nstems + 7) // 8
                if p > n:
                    raise self.fail("hintmask runs past the end")
            elif b0 == 21:  # rmoveto
                a = self.args("rmoveto", k >= 2)
                self.move(a[-2], a[-1])
            elif b0 == 22:  # hmoveto
                a = self.args("hmoveto", k >= 1)
                self.move(a[-1], 0)
            elif b0 == 4:  # vmoveto
                a = self.args("vmoveto", k >= 1)
                self.move(0, a[-1])
            elif b0 == 5:  # rlineto
                a = self.args("rlineto", k >= 2 and k % 2 == 0)
                for i in range(0, k, 2):
                    self.line(a[i], a[i + 1])
            elif b0 in (6, 7):  # hlineto vlineto
                a = self.args("hlineto/vlineto", k >= 1)
                horizontal = b0 == 6
                for v in a:
                    if horizontal:
                        self.line(v, 0)
                    else:
                        self.line(0, v)
                    horizontal = not horizontal
            elif b0 == 8:  # rrcurveto
                a = self.args("rrcurveto", k >= 6 and k % 6 == 0)
                for i in range(0, k, 6):
                    self.curve(*a[i : i + 6])
            elif b0 == 27:  # hhcurveto
                a = self.args("hhcurveto", k >= 4 and k % 4 in (0, 1))
                dy1, i = (a[0], 1) if k % 2 else (0.0, 0)
                while i < k:
                    self.curve(a[i], dy1, a[i + 1], a[i + 2], a[i + 3], 0)
                    dy1 = 0.0
                    i += 4
            elif b0 == 26:  # vvcurveto
                a = self.args("vvcurveto", k >= 4 and k % 4 in (0, 1))
                dx1, i = (a[0], 1) if k % 2 else (0.0, 0)
                while i < k:
                    self.curve(dx1, a[i], a[i + 1], a[i + 2], 0, a[i + 3])
                    dx1 = 0.0
                    i += 4
            elif b0 in (30, 31):  # vhcurveto hvcurveto
                a = self.args("hvcurveto/vhcurveto", k >= 4 and k % 4 in (0, 1))
                horizontal = b0 == 31
                i = 0
                while i + 4 <= k:
                    last = a[i + 4] if k - i == 5 else 0.0
                    if horizontal:
                        self.curve(a[i], 0, a[i + 1], a[i + 2], last, a[i + 3])
                    else:
                        self.curve(0, a[i], a[i + 1], a[i + 2], a[i + 3], last)
                    horizontal = not horizontal
                    i += 4
            elif b0 == 24:  # rcurveline
                a = self.args("rcurveline", k >= 8 and (k - 2) % 6 == 0)
                for i in range(0, k - 2, 6):
                    self.curve(*a[i : i + 6])
                self.line(a[-2], a[-1])
            elif b0 == 25:  # rlinecurve
                a = self.args("rlinecurve", k >= 8 and (k - 6) % 2 == 0)
                for i in range(0, k - 6, 2):
                    self.line(a[i], a[i + 1])
                self.curve(*a[-6:])
            elif b0 in (10, 29):  # callsubr callgsubr
                subrs = self.lsubrs if b0 == 10 else self.gsubrs
                name = "callsubr" if b0 == 10 else "callgsubr"
                if k < 1:
                    raise self.fail(f"{name} needs an argument")
                if subrs is None or len(subrs) == 0:
                    raise self.fail(f"{name} but the font has no such subroutines")
                raw = stack.pop()
                index = int(raw) + _bias(len(subrs))
                if raw != int(raw) or not 0 <= index < len(subrs):
                    raise self.fail(f"subroutine index {index} out of range ({len(subrs)})")
                if depth + 1 > MAX_SUBR_DEPTH:
                    raise self.fail(f"subroutine nesting deeper than {MAX_SUBR_DEPTH}")
                self.execute(subrs[index], depth + 1)
                if self.ended:
                    return
            elif b0 == 11:  # return
                if depth == 0:
                    raise self.fail("return outside a subroutine")
                return
            elif b0 == 14:  # endchar
                if k >= 4:
                    raise self.fail("endchar with seac accent arguments is not supported")
                self.stack = []
                if self.open:
                    self.out.append(("Z",))
                    self.open = False
                self.ended = True
                return
            elif b0 == 12:  # escape
                if p >= n:
                    raise self.fail("truncated escape operator")
                b1 = data[p]
                p += 1
                self.flex(b1)
            else:
                raise self.fail(f"unsupported operator {b0}")

    def flex(self, op: int) -> None:
        k = len(self.stack)
        if op == 35:  # flex
            a = self.args("flex", k == 13)
            self.curve(*a[0:6])
            self.curve(*a[6:12])
        elif op == 34:  # hflex
            a = self.args("hflex", k == 7)
            y0 = self.y
            self.curve(a[0], 0, a[1], a[2], a[3], 0)
            self.curve(a[4], 0, a[5], y0 - self.y, a[6], 0)
        elif op == 36:  # hflex1
            a = self.args("hflex1", k == 9)
            y0 = self.y
            self.curve(a[0], a[1], a[2], a[3], a[4], 0)
            dy5 = a[7]
            self.curve(a[5], 0, a[6], dy5, a[8], y0 - (self.y + dy5))
        elif op == 37:  # flex1
            a = self.args("flex1", k == 11)
            x0, y0 = self.x, self.y
            dx = sum(a[0:10:2])
            dy = sum(a[1:10:2])
            self.curve(*a[0:6])
            x_mid, y_mid = self.x, self.y
            x5 = x_mid + a[6] + a[8]
            y5 = y_mid + a[7] + a[9]
            if abs(dx) > abs(dy):
                self.curve(a[6], a[7], a[8], a[9], a[10], y0 - y5)
            else:
                self.curve(a[6], a[7], a[8], a[9], x0 - x5, a[10])
        else:
            raise self.fail(f"unsupported operator 12 {op}")
