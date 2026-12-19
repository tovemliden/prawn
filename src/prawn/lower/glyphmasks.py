"""Filled labels as glyph masks: the ``Glyphs`` op (DESIGN.md 4.6, DISPLAYLIST.md 4).

A label's glyphs are placed on a 1/16 px grid in device space (each glyph
origin moves by at most 1/32 px, within the 0.1 px tolerance), so a glyph
is drawn from one of 256 coverage masks per outline, which backends compute
once per render and blend at integer offsets. What is cached here, per
``lower()`` call:

* ``MaskGlyph``: a glyph outline at one scale and device linear transform
  (a *face*), flattened in device space relative to the glyph origin at the
  device tolerance, translated into its mask's frame (``u = x - floor(min
  x)``, rounded to float32) and sized so that every subpixel offset fits
  (``w = ceil(max u + 15/16)``). Every mask glyph of the call has a serial
  number: its index in the call's one outline table, which every
  ``Glyphs`` op of the list shares (so backends share masks across ops).
* ``MaskLayout``: a shaped string in one face: its glyphs' serials and
  offsets from the pen origin in 1/16 px (mask corners included), and
  whether it may use masks at all.

A label's coverage in a ``Glyphs`` op is the clamped *sum* of its glyph
masks, which is the coverage of the union only where glyphs do not overlap.
A flattened glyph lies in the convex hull of its outline's control points,
so within the box of its control points in font units; a linear map keeps
disjoint sets disjoint, and moves points at least ``|s| * sigma_min`` apart
per font unit apart (``sigma_min``: the smallest singular value of the
device linear transform). So a layout uses masks only if no two of its
glyphs' control boxes, placed in font units, come within ``Face.gap`` of
each other along x or y: the font-unit length of ``_GAP`` (the largest
relative snapping shift of two glyphs, sqrt(2)/16 px, plus a margin for
float32 rounding) in device space. That holds for rotated and skewed text
too. Every mask must also fit ``MAX_GLYPH_MASK``, and a label have at most
``_MAX_GLYPHS`` glyphs; other labels keep the exact route
(``prawn.lower.glyphs``). Labels so far out that 1/16 px positions would
not fit int32 keep it too.

Placing a label is then ``floor(16 * origin + 0.5 + offset)`` per glyph and
coordinate (one list comprehension each): the integer is the glyph's mask
corner in 1/16 px. For a backend without ``Glyphs`` the same glyphs become
one ``FillPolygons`` item per label, with the vertices the op describes
(``float32(X + (u + fx))``), so the fallback draws the same shapes.
"""

import array
import math
from collections.abc import Callable, Sequence
from functools import partial
from operator import add, itemgetter, mul
from typing import Any, Final, NamedTuple, cast

from prawn.font import Font
from prawn.font._font import Run
from prawn.lower.displaylist import GLYPH_SLACK, MAX_GLYPH_MASK, Builder, GlyphTable
from prawn.lower.flatten import flatten_path
from prawn.lower.memo import TEXT

__all__ = [
    "MASK_POSITION_LIMIT",
    "MaskCache",
    "MaskGlyph",
    "MaskLayout",
    "polygons",
]

MASK_POSITION_LIMIT: Final = 2.0**26
"""Labels whose masks reach this far from the device origin keep the exact route
(their 1/16 px positions would not fit int32)."""

_GAP: Final = math.sqrt(2) / 16 + 2.0**-10
"""Glyphs must be this far apart in device space (px) to use masks."""

_MAX_GLYPHS: Final = 4096  # glyphs per label that may use masks
_MAX_MASKS: Final = 1 << 16  # mask glyphs cached per lower() call
_MAX_MASK_VALUES: Final = 1 << 22  # coordinates they hold
_MAX_LAYOUTS: Final = 1 << 16  # mask layouts cached per lower() call
# estimated bytes of shared (``memo.TEXT``) entries: a mask glyph and per
# float32 value of its outline; a layout and per glyph of it
_GLYPH_COST: Final = 600
_VALUE_COST: Final = 40
_LAYOUT_COST: Final = 500
_GLYPH_VALUES_COST: Final = 100
_INF: Final = math.inf


class MaskGlyph(NamedTuple):
    """One glyph outline in its mask's frame (see the module doc)."""

    serial: int  # index in the call's outline table
    w: int
    h: int
    counts: tuple[int, ...]  # vertices per contour (each >= 3)
    xy: array.array[float]  # float32 (u, v) interleaved
    us: tuple[float, ...]  # the same values, as Python floats: u ...
    vs: tuple[float, ...]  # ... and v
    x16: int  # mask corner = glyph origin + (xlo, ylo) px, as 16 * xlo ...
    y16: int  # ... and 16 * ylo
    box: tuple[float, float, float, float]  # control box (x0, x1, y0, y1), font units


class MaskLayout(NamedTuple):
    """A shaped string in one face, as glyph masks (see the module doc)."""

    ok: bool  # may use masks
    get: Callable[[dict[int, MaskGlyph]], tuple[MaskGlyph, ...]]  # its glyphs, from the face
    glyphs: tuple[MaskGlyph, ...] | None  # (or these, past the face's cache budget)
    ids: tuple[int, ...]  # serials of every glyph (an empty one for blanks), in order
    gx: tuple[float, ...]  # 16 * (glyph origin offset) + 16 * xlo, device
    gy: tuple[float, ...]
    reach: float  # its masks lie within this of the pen origin (device, per axis)

    def masks(self, face: Face) -> tuple[MaskGlyph, ...]:
        """The layout's glyphs."""
        return self.glyphs if self.glyphs is not None else self.get(face.glyphs)


_EMPTY_BOX: Final = (_INF, -_INF, _INF, -_INF)
EMPTY: Final = MaskGlyph(0, 1, 1, (), array.array("f"), (), (), 0, 0, _EMPTY_BOX)
"""Serial 0: the glyph that draws nothing (a blank), a 1 x 1 mask without contours."""

_BIG: Final = MaskGlyph(-1, 0, 0, (), array.array("f"), (), (), 0, 0, _EMPTY_BOX)
"""Marks a glyph whose mask would be too large (or not finite): exact route."""

type Linear = tuple[float, float, float, float]


def _mask_glyph(
    outline: Sequence[tuple], s: float, m: Linear, tol: float, serial: int
) -> MaskGlyph:
    """Flatten and frame one glyph outline; ``EMPTY`` if it draws nothing, ``_BIG`` if it cannot."""
    if not outline:
        return EMPTY
    a, b, c, d = m
    commands: list[str] = []
    coords: list[float] = []
    fxs: list[float] = []
    fys: list[float] = []
    for seg in outline:
        commands.append(seg[0])
        vals = seg[1:]
        fxs += vals[0::2]
        fys += vals[1::2]
        for i in range(0, len(vals), 2):
            ux = vals[i] * s
            uy = -(vals[i + 1] * s)
            coords.append(a * ux + c * uy)
            coords.append(b * ux + d * uy)
    contours = [sub.xy for sub in flatten_path("".join(commands), coords, tol) if len(sub.xy) >= 6]
    if not contours:
        return EMPTY
    flat = [v for xy in contours for v in xy]
    xs = flat[0::2]
    ys = flat[1::2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if not (math.isfinite(x1 - x0) and math.isfinite(y1 - y0)):
        return _BIG
    if x1 - x0 > MAX_GLYPH_MASK or y1 - y0 > MAX_GLYPH_MASK:
        return _BIG
    xlo, ylo = math.floor(x0), math.floor(y0)
    flat[0::2] = [x - xlo for x in xs]
    flat[1::2] = [y - ylo for y in ys]
    xy = array.array("f", flat)  # x >= xlo, so u >= 0 also after rounding
    us = tuple(xy[0::2])
    vs = tuple(xy[1::2])
    w = math.ceil(max(us) + GLYPH_SLACK)
    h = math.ceil(max(vs) + GLYPH_SLACK)
    if w > MAX_GLYPH_MASK or h > MAX_GLYPH_MASK:
        return _BIG
    counts = tuple(len(xy) // 2 for xy in contours)
    box = (min(fxs), max(fxs), min(fys), max(fys))
    return MaskGlyph(serial, w, h, counts, xy, us, vs, 16 * xlo, 16 * ylo, box)


def _disjoint(boxes: Sequence[tuple[float, float, float, float]], gap: float) -> bool:
    """True if no two boxes come within ``gap`` of each other along both x and y."""
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    for n, i in enumerate(order):
        bi = boxes[i]
        hi = bi[1] + gap
        for j in order[n + 1 :]:
            bj = boxes[j]
            if bj[0] >= hi:
                break  # sorted by start: no later box reaches back
            if bj[2] < bi[3] + gap and bi[2] < bj[3] + gap:
                return False
    return True


def _sigma_min(m: Linear) -> float:
    """The smallest singular value of the 2 x 2 matrix ``m`` (a, b, c, d), rounded down."""
    a, b, c, d = m
    t = a * a + b * b + c * c + d * d
    det = abs(a * d - b * c)
    big = math.sqrt((t + math.sqrt(max(0.0, t * t - 4 * det * det))) / 2)
    if not big > 0.0 or not math.isfinite(big):
        return 0.0
    return det / big * (1 - 2.0**-30)


class Face:
    """The mask glyphs of one font at one scale, linear transform and tolerance.

    Besides the glyphs, per-glyph columns as dicts (so that a string's
    values come out of one ``itemgetter`` call), and the layouts made so far.
    """

    __slots__ = (
        "b0",
        "b1",
        "big",
        "font",
        "gap",
        "glyphs",
        "ids",
        "key",
        "layouts",
        "m",
        "rad",
        "s",
        "tol",
        "x16",
        "y16",
    )

    def __init__(self, font: Font, s: float, m: Linear, tol: float, key: tuple) -> None:
        self.key = key  # in the shared cache (``memo.TEXT``)
        self.font = font
        self.s = s
        self.m = m
        self.tol = tol
        self.glyphs: dict[int, MaskGlyph] = {}
        self.ids: dict[int, int] = {}
        self.x16: dict[int, int] = {}
        self.y16: dict[int, int] = {}
        self.b0: dict[int, float] = {}  # control box start and end along x, font units
        self.b1: dict[int, float] = {}
        # glyphs this far apart (font units) are apart in device space after snapping
        scale = abs(s) * _sigma_min(m)
        self.gap = _GAP / scale if scale > 0.0 else _INF
        self.rad: dict[int, float] = {}  # the glyph's mask lies within this of its origin
        self.big: set[int] = set()  # glyphs whose masks would be too large
        self.layouts: dict[str, MaskLayout] = {}


class MaskCache:
    """Mask glyphs and layouts of one ``lower()`` call (no locking needed).

    ``table`` lists every mask glyph made, by serial: the outline table of
    the call's ``Glyphs`` ops. Serials are given in the order of first use
    in the call. What does not depend on them (a glyph's geometry; a
    layout's offsets, reach and overlap test) also goes to the shared
    ``memo.TEXT``, keyed by the face's exact floats (``float.hex``, so 0.0
    and -0.0 differ), and is taken from there by later calls, which run
    the same steps otherwise; so a call's display list does not depend on
    what earlier calls cached.
    """

    __slots__ = ("faces", "table", "values")

    def __init__(self) -> None:
        self.faces: dict[tuple[object, ...], Face] = {}
        self.table: list[MaskGlyph] = [EMPTY]
        self.values = 0

    def write(self, builder: Builder) -> GlyphTable:
        """Append the outline table (every mask glyph, by serial) to ``builder``'s pools."""
        table = self.table
        xy: array.array[float] = array.array("f")
        for mg in table:
            xy.extend(mg.xy)
        return builder.glyph_table(
            array.array("I", [mg.w for mg in table]),
            array.array("I", [mg.h for mg in table]),
            array.array("I", [len(mg.counts) for mg in table]),
            array.array("I", [n for mg in table for n in mg.counts]),
            xy,
        )

    def face(self, font: Font, s: float, m: Linear, tol: float) -> Face:
        """The mask glyphs and layouts of one font, scale, linear transform and tolerance."""
        key = (font, *(float(v).hex() for v in (s, *m, tol)))
        face = self.faces.get(key)
        if face is None:
            face = self.faces[key] = Face(font, s, m, tol, key)
        return face

    def _add(self, face: Face, g: int) -> MaskGlyph | None:
        """Make glyph ``g`` of ``face``; cache it unless over budget (then return it)."""
        key = ("mask glyph", face.key, g)
        shape = cast(MaskGlyph | None, TEXT.get(key))
        if shape is None:
            shape = _mask_glyph(face.font._outline(g), face.s, face.m, face.tol, 0)
            TEXT.put(key, shape, _GLYPH_COST + _VALUE_COST * len(shape.xy))
        if shape is _BIG:
            face.big.add(g)
            return None
        mg = shape
        if mg is not EMPTY:
            mg = shape._replace(serial=len(self.table))
            self.table.append(mg)
            self.values += len(mg.xy)
        if len(face.glyphs) >= _MAX_MASKS or self.values > _MAX_MASK_VALUES:
            return mg  # over the cache budget: made again on every use
        face.glyphs[g] = mg
        face.ids[g] = mg.serial
        face.x16[g] = mg.x16
        face.y16[g] = mg.y16
        face.b0[g], face.b1[g] = mg.box[0], mg.box[1]
        face.rad[g] = max(abs(mg.x16) / 16 + mg.w, abs(mg.y16) / 16 + mg.h)
        return None

    def layout(self, face: Face, content: str, run: Run) -> MaskLayout:
        """The layout of a shaped string in ``face`` (cached per face)."""
        lay = face.layouts.get(content)
        if lay is not None:
            return lay
        glyphs = run.glyphs
        big = face.big
        if not glyphs or len(glyphs) > _MAX_GLYPHS or (big and not big.isdisjoint(glyphs)):
            lay = _REFUSED
        else:
            key = ("mask layout", face.key, content)
            shared = TEXT.get(key)
            get: Callable[[Any], Any] = (
                shared.get if isinstance(shared, MaskLayout) else _getter(glyphs)
            )
            ids: tuple[int, ...] | None = None
            lay = _REFUSED
            try:
                ids = get(face.ids)
            except KeyError:  # glyphs not made yet in this call
                uncached = {}
                for g in dict.fromkeys(glyphs):
                    if g not in face.glyphs:
                        mg = self._add(face, g)
                        if mg is not None:
                            uncached[g] = mg
                if face.big and not face.big.isdisjoint(glyphs):
                    lay = _REFUSED
                elif uncached:
                    lay = _slow(face, run, uncached)
                else:
                    ids = get(face.ids)
            if ids is not None:
                if not isinstance(shared, MaskLayout):
                    shared = _layout(face, run, get)
                    TEXT.put(key, shared, _LAYOUT_COST + _GLYPH_VALUES_COST * len(glyphs))
                lay = shared._replace(ids=ids)
        if len(face.layouts) < _MAX_LAYOUTS:
            face.layouts[content] = lay
        return lay


def _getter(glyphs: tuple[int, ...]) -> Callable[[Any], Any]:
    """The values of ``glyphs`` in a per-glyph dict, as a tuple."""
    return itemgetter(*glyphs) if len(glyphs) > 1 else _single(glyphs[0])


def _layout(face: Face, run: Run, get: Callable[[Any], Any]) -> MaskLayout:
    """A layout whose glyphs are all in the face's cache, without serials (``ids``)."""
    glyphs = run.glyphs
    x16s: tuple[int, ...] = get(face.x16)
    a, b, c, d = face.m
    s = face.s
    ka, kb = a * s, b * s
    offsets = run.offsets
    rises = run.rises
    if kb == 0.0 and not any(rises):  # axis-aligned, no y offsets: the common case
        scale: Any = partial(mul, ka)  # (keeps the type checker out of map's overloads)
        scale16: Any = partial(mul, 16.0 * ka)
        ox = list(map(scale, offsets))
        gx = tuple(map(add, map(scale16, offsets), x16s, strict=False))
        gy: tuple[float, ...] = get(face.y16)
        reach = max(map(abs, ox))
    else:
        kc, kd = c * s, d * s
        ox = [ka * o - kc * r for o, r in zip(offsets, rises, strict=True)]
        oy = [kb * o - kd * r for o, r in zip(offsets, rises, strict=True)]
        gx = tuple([16.0 * x + v for x, v in zip(ox, x16s, strict=True)])
        gy = tuple([16.0 * y + v for y, v in zip(oy, get(face.y16), strict=True)])
        reach = max(max(map(abs, ox)), max(map(abs, oy)))
    reach += max(get(face.rad))
    ok = math.isfinite(reach)
    if ok and len(glyphs) > 1 and not _chained(offsets, get(face.b0), get(face.b1), face.gap):
        ok = _disjoint(_boxes(get(face.glyphs), offsets, rises), face.gap)
    return MaskLayout(ok, get, None, (), gx, gy, reach)


def _single(g: int) -> Callable[[Any], Any]:
    def get(d: dict[int, Any]) -> tuple[Any]:
        return (d[g],)

    return get


def _slow(face: Face, run: Run, uncached: dict[int, MaskGlyph]) -> MaskLayout:
    """A layout with glyphs over the cache budget (made just for it)."""
    mgs = tuple(face.glyphs[g] if g in face.glyphs else uncached[g] for g in run.glyphs)
    a, b, c, d = face.m
    s = face.s
    ox = [a * s * o - c * s * r for o, r in zip(run.offsets, run.rises, strict=True)]
    oy = [b * s * o - d * s * r for o, r in zip(run.offsets, run.rises, strict=True)]
    gx = tuple(16.0 * x + mg.x16 for x, mg in zip(ox, mgs, strict=True))
    gy = tuple(16.0 * y + mg.y16 for y, mg in zip(oy, mgs, strict=True))
    reach = max(map(abs, ox + oy)) + max(
        max(abs(mg.x16) / 16 + mg.w, abs(mg.y16) / 16 + mg.h) for mg in mgs
    )
    ok = math.isfinite(reach) and _disjoint(_boxes(mgs, run.offsets, run.rises), face.gap)
    ids = tuple(mg.serial for mg in mgs)
    return MaskLayout(ok, _single(0), mgs, ids, gx, gy, reach)


_REFUSED: Final = MaskLayout(False, _single(0), (), (), (), (), _INF)


def _chained(
    along: Sequence[float], b0: tuple[float, ...], b1: tuple[float, ...], gap: float
) -> bool:
    """True if every glyph box (``along + b0`` to ``along + b1``) starts past the
    end of all earlier ones (or, right to left, ends before the start of all
    earlier ones), by more than ``gap``."""
    hi = -_INF
    for o, s, e in zip(along, b0, b1, strict=True):
        if o + s <= hi:
            break
        e += o + gap
        if e > hi:
            hi = e
    else:
        return True
    lo = _INF
    for o, s, e in zip(along, b0, b1, strict=True):
        if o + e >= lo:
            return False
        s += o - gap
        if s < lo:
            lo = s
    return True


def _boxes(
    mgs: Sequence[MaskGlyph], ox: Sequence[float], oy: Sequence[float]
) -> list[tuple[float, float, float, float]]:
    """The control boxes of the glyphs that draw something, placed (font units)."""
    return [
        (x + mg.box[0], x + mg.box[1], y + mg.box[2], y + mg.box[3])
        for x, y, mg in zip(ox, oy, mgs, strict=True)
        if mg is not EMPTY
    ]


def polygons(
    glyphs: Sequence[MaskGlyph], x16: Sequence[int], y16: Sequence[int]
) -> tuple[list[int], list[float]]:
    """The device contours that ``Glyphs`` draws for these glyphs (the fallback).

    Vertex (u, v) of a glyph at (x16, y16) is at ``X + (u + fx)``,
    ``Y + (v + fy)`` (DISPLAYLIST.md 4, "Glyphs"), rounded to float32 by
    the caller's ``FillBatch``.
    """
    counts: list[int] = []
    xy: list[float] = []
    for mg, px, py in zip(glyphs, x16, y16, strict=True):
        if not mg.counts:
            continue
        gx, fx = px >> 4, (px & 15) / 16
        gy, fy = py >> 4, (py & 15) / 16
        out = [0.0] * len(mg.xy)
        out[0::2] = [gx + (u + fx) for u in mg.us]
        out[1::2] = [gy + (v + fy) for v in mg.vs]
        xy += out
        counts += mg.counts
    return counts, xy
