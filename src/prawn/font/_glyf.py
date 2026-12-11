"""Internal: TrueType outlines from the ``loca`` and ``glyf`` tables.

Simple glyphs and composite glyphs (with offsets, point matching and
scale / x-y scale / 2x2 transforms). Composite nesting is limited to
``MAX_DEPTH`` levels, cycles are rejected, and the total work per glyph
(points plus components visited) is capped by ``MAX_WORK`` so that a
small hostile font cannot expand into an enormous outline.
"""

from prawn.font._binary import Buf, FontError
from prawn.font._outline import Point

MAX_DEPTH = 16
MAX_WORK = 1 << 18

_ON_CURVE = 0x01
_X_SHORT = 0x02
_Y_SHORT = 0x04
_REPEAT = 0x08
_X_SAME = 0x10
_Y_SAME = 0x20

_ARG_WORDS = 0x0001
_ARGS_XY = 0x0002
_HAVE_SCALE = 0x0008
_MORE = 0x0020
_HAVE_XY_SCALE = 0x0040
_HAVE_2X2 = 0x0080
_SCALED_OFFSET = 0x0800
_UNSCALED_OFFSET = 0x1000


class Glyf:
    """Random access to the glyph records of a TrueType font."""

    __slots__ = ("_glyf", "_num_glyphs", "_offsets")

    def __init__(self, glyf: Buf, loca: Buf, long_loca: bool, num_glyphs: int) -> None:
        n = num_glyphs + 1
        if long_loca:
            if len(loca) < 4 * n:
                raise loca.fail(f"table is too short for {num_glyphs} glyphs")
            self._offsets = loca.u32s(0, n)
        else:
            if len(loca) < 2 * n:
                raise loca.fail(f"table is too short for {num_glyphs} glyphs")
            self._offsets = tuple(2 * v for v in loca.u16s(0, n))
        self._glyf = glyf
        self._num_glyphs = num_glyphs

    def _record(self, gid: int) -> Buf | None:
        start, end = self._offsets[gid], self._offsets[gid + 1]
        if end < start:
            raise FontError(f"loca: glyph {gid} has a negative length ({start} > {end})")
        if end > len(self._glyf):
            raise FontError(
                f"loca: glyph {gid} ends at {end}, past the end of glyf ({len(self._glyf)} bytes)"
            )
        if end == start:
            return None
        return self._glyf.sub(start, end - start, f"glyf: glyph {gid}")

    def contours(self, gid: int) -> list[list[Point]]:
        """The glyph's contours in font units (composites fully resolved)."""
        return self._contours(gid, 0, (), [MAX_WORK])

    def _contours(
        self, gid: int, depth: int, stack: tuple[int, ...], budget: list[int]
    ) -> list[list[Point]]:
        rec = self._record(gid)
        if rec is None:
            return []
        if len(rec) < 10:
            raise rec.fail(f"record is too short ({len(rec)} bytes)")
        n = rec.i16(0)
        if n >= 0:
            return _simple(rec, n, budget)
        return self._composite(rec, gid, depth, (*stack, gid), budget)

    def _composite(
        self, rec: Buf, gid: int, depth: int, stack: tuple[int, ...], budget: list[int]
    ) -> list[list[Point]]:
        out: list[list[Point]] = []
        flat: list[Point] = []  # every point so far, for point matching
        pos = 10
        while True:
            budget[0] -= 1
            if budget[0] < 0:
                raise rec.fail(f"composite expands to more than {MAX_WORK} points and components")
            flags = rec.u16(pos)
            child = rec.u16(pos + 2)
            pos += 4
            xy = bool(flags & _ARGS_XY)
            if flags & _ARG_WORDS:
                a1, a2 = (
                    (rec.i16(pos), rec.i16(pos + 2)) if xy else (rec.u16(pos), rec.u16(pos + 2))
                )
                pos += 4
            else:
                b1, b2 = rec.u8(pos), rec.u8(pos + 1)
                a1, a2 = (b1 - 256 * (b1 > 127), b2 - 256 * (b2 > 127)) if xy else (b1, b2)
                pos += 2
            a, b, c, d = 1.0, 0.0, 0.0, 1.0
            if flags & _HAVE_SCALE:
                a = d = rec.i16(pos) / 16384
                pos += 2
            elif flags & _HAVE_XY_SCALE:
                a, d = rec.i16(pos) / 16384, rec.i16(pos + 2) / 16384
                pos += 4
            elif flags & _HAVE_2X2:
                a, b = rec.i16(pos) / 16384, rec.i16(pos + 2) / 16384
                c, d = rec.i16(pos + 4) / 16384, rec.i16(pos + 6) / 16384
                pos += 8
            if child >= self._num_glyphs:
                raise rec.fail(
                    f"component glyph {child} is out of range ({self._num_glyphs} glyphs)"
                )
            if child in stack:
                raise rec.fail(f"composite glyph cycle through glyph {child}")
            if depth + 1 > MAX_DEPTH:
                raise rec.fail(f"composite nesting depth exceeds {MAX_DEPTH}")
            parts = self._contours(child, depth + 1, stack, budget)
            identity = a == 1.0 and b == 0.0 and c == 0.0 and d == 1.0
            if not identity:
                parts = [[(a * x + c * y, b * x + d * y, on) for x, y, on in ct] for ct in parts]
            if xy:
                dx, dy = float(a1), float(a2)
                if not identity and flags & _SCALED_OFFSET and not flags & _UNSCALED_OFFSET:
                    dx, dy = a * a1 + c * a2, b * a1 + d * a2
            else:
                child_flat = [p for ct in parts for p in ct]
                if a1 >= len(flat) or a2 >= len(child_flat):
                    raise rec.fail(
                        f"component point match {a1} -> {a2} is out of range "
                        f"({len(flat)} parent points, {len(child_flat)} component points)"
                    )
                dx = flat[a1][0] - child_flat[a2][0]
                dy = flat[a1][1] - child_flat[a2][1]
            if dx or dy:
                parts = [[(x + dx, y + dy, on) for x, y, on in ct] for ct in parts]
            for ct in parts:
                budget[0] -= len(ct)
                flat.extend(ct)
            if budget[0] < 0:
                raise rec.fail(f"composite expands to more than {MAX_WORK} points and components")
            out.extend(parts)
            if not flags & _MORE:
                return out


def _simple(rec: Buf, n: int, budget: list[int]) -> list[list[Point]]:
    ends = rec.u16s(10, n)
    prev = -1
    for e in ends:
        if e <= prev:
            raise rec.fail("contour end points must increase")
        prev = e
    npts = prev + 1
    budget[0] -= npts
    if budget[0] < 0:
        raise rec.fail(f"glyph has more than {MAX_WORK} points")
    ilen = rec.u16(10 + 2 * n)
    pos = 12 + 2 * n + ilen
    rec.need(pos, 0)
    data = rec.raw(pos, len(rec) - pos)
    size = len(data)
    # Flags, with repeats.
    flags: list[int] = []
    p = 0
    while len(flags) < npts:
        if p >= size:
            raise rec.fail(f"flags end after {len(flags)} of {npts} points")
        f = data[p]
        p += 1
        flags.append(f)
        if f & _REPEAT:
            if p >= size:
                raise rec.fail("flag repeat count is missing")
            count = data[p]
            p += 1
            if len(flags) + count > npts:
                raise rec.fail("flag repeat runs past the last point")
            flags.extend([f] * count)
    xs, p = _coords(rec, data, p, flags, _X_SHORT, _X_SAME)
    ys, p = _coords(rec, data, p, flags, _Y_SHORT, _Y_SAME)
    out: list[list[Point]] = []
    start = 0
    for e in ends:
        out.append(
            [(float(xs[k]), float(ys[k]), bool(flags[k] & _ON_CURVE)) for k in range(start, e + 1)]
        )
        start = e + 1
    return out


def _coords(
    rec: Buf, data: bytes, p: int, flags: list[int], short: int, same: int
) -> tuple[list[int], int]:
    size = len(data)
    out: list[int] = []
    v = 0
    for f in flags:
        if f & short:
            if p >= size:
                raise rec.fail("coordinates end early")
            v += data[p] if f & same else -data[p]
            p += 1
        elif not f & same:
            if p + 2 > size:
                raise rec.fail("coordinates end early")
            d = (data[p] << 8) | data[p + 1]
            v += d - 0x10000 if d & 0x8000 else d
            p += 2
        out.append(v)
    return out, p
