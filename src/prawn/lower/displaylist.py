"""The display list: a flat, versioned, binary-friendly op stream (DESIGN.md 5.2).

The exact format is specified in ``docs/DISPLAYLIST.md``; keep the two in
sync. In short, a display list is a 64-byte header followed by four
sections:

* ``ops``: the op stream, uint32 words. Each op is ``[opcode, nwords,
  fields...]``; float fields are IEEE-754 float32 bit patterns.
* ``f32``: a float32 pool (coordinates and per-item lengths).
* ``u32``: a uint32 pool (counts).
* ``u8``: a byte pool (RGBA8 colors, fill rules).

Ops refer to pool ranges by element offset. Everything is little-endian
when serialized; in memory the arrays are in native byte order, so native
backends can take ``ops``, ``f32``, ``u32`` and ``u8`` as buffers without
copying, after validating them exactly as ``DisplayList.validate`` does.

This module is internal; the format is not public API.
"""

import array
import math
import struct
import sys
from collections.abc import Buffer, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import ClassVar, Final, NamedTuple

from prawn.color import Color
from prawn.errors import PrawnError

__all__ = [
    "FORMAT_VERSION",
    "HEADER",
    "MAGIC",
    "MAX_GLYPH_MASK",
    "MAX_LAYER_DEPTH",
    "OPCODES",
    "OP_NAMES",
    "Builder",
    "Circles",
    "DisplayList",
    "DisplayListError",
    "FillBatch",
    "FillPolygons",
    "GlyphTable",
    "Glyphs",
    "LayerBegin",
    "LayerEnd",
    "Lines",
    "Op",
    "PaintColumn",
    "Polylines",
    "Rects",
]

MAGIC: Final = b"PRAWNDL\x00"
FORMAT_VERSION: Final = 1
HEADER: Final = struct.Struct("<8sHHIdd4sIIIII8x")
"""magic, version, flags, header_size, width, height, background RGBA8,
n_ops, ops_words, f32_len, u32_len, u8_len, 8 reserved zero bytes."""
if HEADER.size != 64:  # pragma: no cover - a layout bug
    raise RuntimeError("display list header must be 64 bytes")

FLAG_BACKGROUND: Final = 1
MAX_LAYER_DEPTH: Final = 1024
MAX_GLYPH_MASK: Final = 256
"""The largest glyph mask width or height, in pixels (``Glyphs`` op)."""
GLYPH_SLACK: Final = 15 / 16
"""Room a glyph outline leaves in its mask for the largest subpixel offset."""
_U32_LIMIT: Final = 1 << 32

# opcodes and the exact op record length in words (including opcode and nwords)
OP_LAYER_BEGIN: Final = 1
OP_LAYER_END: Final = 2
OP_FILL_POLYGONS: Final = 3
OP_CIRCLES: Final = 4
OP_LINES: Final = 5
OP_RECTS: Final = 6
OP_POLYLINES: Final = 7
OP_GLYPHS: Final = 8

_NWORDS: Final = {
    OP_LAYER_BEGIN: 3,
    OP_LAYER_END: 2,
    OP_FILL_POLYGONS: 10,
    OP_CIRCLES: 11,
    OP_LINES: 13,
    OP_RECTS: 13,
    OP_POLYLINES: 14,
    OP_GLYPHS: 15,
}

OPCODES: Final = {
    "LayerBegin": OP_LAYER_BEGIN,
    "LayerEnd": OP_LAYER_END,
    "FillPolygons": OP_FILL_POLYGONS,
    "Circles": OP_CIRCLES,
    "Lines": OP_LINES,
    "Rects": OP_RECTS,
    "Polylines": OP_POLYLINES,
    "Glyphs": OP_GLYPHS,
}
OP_NAMES: Final = {v: k for k, v in OPCODES.items()}

# enum encodings
PAINT_NONE: Final = 0
PAINT_SHARED: Final = 1
PAINT_PER_ITEM: Final = 2
RULES: Final = ("nonzero", "evenodd")
CAPS: Final = ("butt", "round", "square")
JOINS: Final = ("miter", "round", "bevel")

_F32 = struct.Struct("<f")
_U32 = struct.Struct("<I")


class DisplayListError(PrawnError, ValueError):
    """A malformed display list, or one that cannot be encoded (sizes, float32 range)."""


def _f32_bits(value: float) -> int:
    try:
        packed = _F32.pack(value)
    except OverflowError:
        raise DisplayListError(f"value {value!r} is out of float32 range") from None
    if not math.isfinite(value):
        raise DisplayListError(f"value {value!r} is not finite")
    return _U32.unpack(packed)[0]


def _bits_f32(word: int) -> float:
    return _F32.unpack(_U32.pack(word))[0]


def _all_finite(values: Sequence[float]) -> bool:
    # A float32 sum in float64 cannot overflow (|x| < 3.5e38, n < 2^32), so it is
    # finite exactly when every value is.
    return math.isfinite(sum(values))


def _check_section(name: str, section: object, formats: tuple[str, ...], itemsize: int) -> None:
    """A section must export a contiguous buffer of the documented element type.

    Native backends read the sections through the buffer protocol, so a
    section of another element type (an ``array('d')`` for ``f32``, say)
    would be misread even if every count checked out.
    """
    if not isinstance(section, Buffer):
        raise DisplayListError(f"{name} section is a {type(section).__name__}, not a buffer")
    mv = memoryview(section)
    with mv:
        fmt = mv.format.lstrip("@=<")
        if fmt not in formats or mv.itemsize != itemsize or mv.ndim != 1 or not mv.c_contiguous:
            raise DisplayListError(
                f"{name} section has element format {mv.format!r} ({mv.itemsize} bytes),"
                f" expected {formats[0]!r} ({itemsize} bytes)"
            )


# --- paint columns ---


class PaintColumn(NamedTuple):
    """Colors for the items of a batch op: none, one shared RGBA8, or one per item.

    Colors are sRGB RGBA8 with *straight* (non-premultiplied) alpha; all
    opacities (fill/stroke opacity and folded group opacity) are already
    multiplied into alpha.
    """

    mode: int
    rgba: bytes | memoryview

    @classmethod
    def none(cls) -> PaintColumn:
        return cls(PAINT_NONE, b"")

    @classmethod
    def shared(cls, rgba: bytes) -> PaintColumn:
        return cls(PAINT_SHARED, bytes(rgba))

    @classmethod
    def per_item(cls, rgba: bytes | bytearray) -> PaintColumn:
        return cls(PAINT_PER_ITEM, bytes(rgba))

    def color(self, i: int) -> bytes | None:
        """RGBA8 of item ``i``, or None for no paint."""
        if self.mode == PAINT_NONE:
            return None
        if self.mode == PAINT_SHARED:
            return bytes(self.rgba[0:4])
        return bytes(self.rgba[4 * i : 4 * i + 4])


# --- decoded ops (views into the pools, one Python object per op) ---


@dataclass(frozen=True, slots=True)
class LayerBegin:
    """Start an offscreen layer; it is composited with ``opacity`` at the matching end."""

    name: ClassVar[str] = "LayerBegin"
    opacity: float


@dataclass(frozen=True, slots=True)
class LayerEnd:
    name: ClassVar[str] = "LayerEnd"


@dataclass(frozen=True, slots=True)
class FillPolygons:
    """Items filled in order; each item is a set of contours with one color and rule.

    ``item_contours[i]`` contours belong to item i; ``contour_counts[k]``
    vertices to contour k; ``xy`` holds interleaved device-space vertices.
    """

    name: ClassVar[str] = "FillPolygons"
    colors: memoryview
    rules: memoryview
    item_contours: memoryview
    contour_counts: memoryview
    xy: memoryview

    def __len__(self) -> int:
        return len(self.rules)

    def items(self) -> Iterator[tuple[bytes, str, list[memoryview]]]:
        """(RGBA8, fill rule, contours as flat xy views) per item."""
        k = 0
        v = 0
        for i in range(len(self.rules)):
            contours = []
            for _ in range(self.item_contours[i]):
                n = self.contour_counts[k]
                contours.append(self.xy[2 * v : 2 * (v + n)])
                v += n
                k += 1
            yield bytes(self.colors[4 * i : 4 * i + 4]), RULES[self.rules[i]], contours


@dataclass(frozen=True, slots=True)
class Circles:
    """Discs (fill) and rings (stroke, centered on the circle), item by item."""

    name: ClassVar[str] = "Circles"
    cx: memoryview
    cy: memoryview
    r: memoryview
    fill: PaintColumn
    stroke: PaintColumn
    stroke_width: float

    def __len__(self) -> int:
        return len(self.cx)


@dataclass(frozen=True, slots=True)
class Lines:
    """Stroked line segments with a shared width and cap."""

    name: ClassVar[str] = "Lines"
    x1: memoryview
    y1: memoryview
    x2: memoryview
    y2: memoryview
    stroke: PaintColumn
    width: float
    cap: str
    ux: float
    uy: float

    def __len__(self) -> int:
        return len(self.x1)


@dataclass(frozen=True, slots=True)
class Rects:
    """Axis-aligned rectangles: fill, then a mitered frame stroke, item by item."""

    name: ClassVar[str] = "Rects"
    x: memoryview
    y: memoryview
    w: memoryview
    h: memoryview
    fill: PaintColumn
    stroke: PaintColumn
    stroke_wx: float
    stroke_wy: float

    def __len__(self) -> int:
        return len(self.x)


@dataclass(frozen=True, slots=True)
class Polylines:
    """Stroked open polylines with shared width, cap, join and miter limit."""

    name: ClassVar[str] = "Polylines"
    counts: memoryview
    xy: memoryview
    stroke: PaintColumn
    width: float
    cap: str
    join: str
    miter_limit: float
    ux: float
    uy: float

    def __len__(self) -> int:
        return len(self.counts)


@dataclass(frozen=True, slots=True)
class Glyphs:
    """Labels of filled glyphs, drawn from cached coverage masks (DISPLAYLIST.md 4).

    Label i paints the next ``label_glyphs[i]`` glyphs as one paint. Glyph
    g uses outline ``outline[g]`` of this op's table, with its mask's
    top-left corner at (``x16[g]``, ``y16[g]``) / 16 px. Outline k is a
    ``widths[k]`` x ``heights[k]`` mask holding ``contours[k]`` contours.
    ``table`` identifies the outline table by its pool ranges: ops with the
    same ``table`` share outlines, so masks can be cached across them.
    """

    name: ClassVar[str] = "Glyphs"
    colors: PaintColumn
    rule: str
    label_glyphs: memoryview
    outline: memoryview
    x16: memoryview
    y16: memoryview
    widths: memoryview
    heights: memoryview
    contours: memoryview
    contour_counts: memoryview
    xy: memoryview
    table: tuple[int, int, int, int, int, int]

    def __len__(self) -> int:
        return len(self.label_glyphs)

    def outline_starts(self) -> list[tuple[int, int]]:
        """(index of the first contour, index of the first vertex) of every outline."""
        out: list[tuple[int, int]] = []
        counts = self.contour_counts
        k = v = 0
        for n in self.contours:
            out.append((k, v))
            v += sum(counts[k : k + n])
            k += n
        return out


type Op = LayerBegin | LayerEnd | FillPolygons | Circles | Lines | Rects | Polylines | Glyphs


# --- the display list ---


class DisplayList:
    """A lowered scene: header values plus the four sections as arrays.

    Build one with ``Builder`` (or ``prawn.lower.lower``); read it with
    ``decode()``; serialize with ``to_bytes()`` / ``from_bytes()``.
    """

    __slots__ = ("background", "f32", "height", "n_ops", "ops", "u8", "u32", "width")

    width: float
    height: float
    background: Color | None
    n_ops: int
    ops: array.array[int]
    f32: array.array[float]
    u32: array.array[int]
    u8: bytearray

    def __init__(
        self,
        width: float,
        height: float,
        background: Color | None,
        n_ops: int,
        ops: array.array[int],
        f32: array.array[float],
        u32: array.array[int],
        u8: bytearray,
    ) -> None:
        self.width = width
        self.height = height
        self.background = background
        self.n_ops = n_ops
        self.ops = ops
        self.f32 = f32
        self.u32 = u32
        self.u8 = u8

    # --- serialization ---

    def to_bytes(self) -> bytes:
        bg = self.background
        flags = FLAG_BACKGROUND if bg is not None else 0
        rgba = bytes((bg.r, bg.g, bg.b, bg.a)) if bg is not None else b"\0\0\0\0"
        for name, n in (
            ("ops", len(self.ops)),
            ("f32", len(self.f32)),
            ("u32", len(self.u32)),
            ("u8", len(self.u8)),
        ):
            if n >= _U32_LIMIT:
                raise DisplayListError(f"{name} section has {n} elements, more than 2^32 - 1")
        header = HEADER.pack(
            MAGIC,
            FORMAT_VERSION,
            flags,
            HEADER.size,
            self.width,
            self.height,
            rgba,
            self.n_ops,
            len(self.ops),
            len(self.f32),
            len(self.u32),
            len(self.u8),
        )
        parts = [header]
        for arr in (self.ops, self.f32, self.u32):
            if sys.byteorder == "big":  # pragma: no cover - little-endian hosts in CI
                arr = array.array(arr.typecode, arr)
                arr.byteswap()
            parts.append(arr.tobytes())
        parts.append(bytes(self.u8))
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: Buffer) -> DisplayList:
        """Parse and fully validate a serialized display list."""
        mv = memoryview(data).cast("B")
        if len(mv) < HEADER.size:
            raise DisplayListError(f"truncated: {len(mv)} bytes, the header needs {HEADER.size}")
        (
            magic,
            version,
            flags,
            header_size,
            width,
            height,
            rgba,
            n_ops,
            ops_words,
            f32_len,
            u32_len,
            u8_len,
        ) = HEADER.unpack_from(mv, 0)
        if magic != MAGIC:
            raise DisplayListError("bad magic: not a prawn display list")
        if version != FORMAT_VERSION:
            raise DisplayListError(f"unsupported format version {version}")
        if header_size != HEADER.size:
            raise DisplayListError(f"bad header size {header_size}")
        if bytes(mv[HEADER.size - 8 : HEADER.size]) != bytes(8):
            raise DisplayListError("reserved header bytes must be zero")
        if flags & ~FLAG_BACKGROUND:
            raise DisplayListError(f"unknown header flags {flags:#x}")
        if not flags & FLAG_BACKGROUND and rgba != b"\0\0\0\0":
            raise DisplayListError("background bytes must be zero without the background flag")
        expected = HEADER.size + 4 * ops_words + 4 * f32_len + 4 * u32_len + u8_len
        if expected != len(mv):
            raise DisplayListError(f"size mismatch: sections need {expected} bytes, got {len(mv)}")
        pos = HEADER.size
        sections: list[array.array] = []
        for code, n in (("I", ops_words), ("f", f32_len), ("I", u32_len)):
            arr = array.array(code)
            arr.frombytes(mv[pos : pos + 4 * n])
            if sys.byteorder == "big":  # pragma: no cover
                arr.byteswap()
            sections.append(arr)
            pos += 4 * n
        u8 = bytearray(mv[pos : pos + u8_len])
        bg = Color(*rgba) if flags & FLAG_BACKGROUND else None
        dl = cls(width, height, bg, n_ops, sections[0], sections[1], sections[2], u8)
        dl.validate()
        return dl

    # --- validation and decoding ---

    def validate(self) -> None:
        """Check every invariant of the format; raise DisplayListError on the first violation."""
        self._walk()

    def decode(self) -> list[Op]:
        """Validate, then return the ops as objects holding views into the pools."""
        return self._walk()

    def __iter__(self) -> Iterator[Op]:
        return iter(self.decode())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DisplayList):
            return NotImplemented
        return self.to_bytes() == other.to_bytes()

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"DisplayList({self.width!r}x{self.height!r}, {self.n_ops} ops, "
            f"f32={len(self.f32)}, u32={len(self.u32)}, u8={len(self.u8)})"
        )

    def _walk(self) -> list[Op]:
        w, h = self.width, self.height
        if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0):
            raise DisplayListError(f"bad size {w!r} x {h!r}")
        ops, f32, u32, u8 = self.ops, self.f32, self.u32, self.u8
        _check_section("ops", ops, ("I", "L"), 4)
        _check_section("f32", f32, ("f",), 4)
        _check_section("u32", u32, ("I", "L"), 4)
        _check_section("u8", u8, ("B",), 1)
        for name, n in (("ops", len(ops)), ("f32", len(f32)), ("u32", len(u32)), ("u8", len(u8))):
            if n >= _U32_LIMIT:
                raise DisplayListError(f"{name} section has {n} elements, more than 2^32 - 1")
        if not _all_finite(f32):
            raise DisplayListError("f32 pool contains a non-finite value")
        fv = memoryview(f32)
        uv = memoryview(u32)
        bv = memoryview(u8)
        nf, nu, nb = len(f32), len(u32), len(u8)

        def rng(pool: str, size: int, off: int, count: int) -> slice:
            if off + count > size:  # Python ints: no overflow
                raise DisplayListError(
                    f"op {len(out)}: {pool} range [{off}, {off + count}) exceeds the pool ({size})"
                )
            return slice(off, off + count)

        def fparam(word: int, what: str, lo: float = -math.inf, hi: float = math.inf) -> float:
            v = _bits_f32(word)
            if not (math.isfinite(v) and lo <= v <= hi):
                raise DisplayListError(f"op {len(out)}: {what} {v!r} out of range")
            return v

        def enum(v: int, names: tuple[str, ...], what: str) -> str:
            if v >= len(names):
                raise DisplayListError(f"op {len(out)}: bad {what} {v}")
            return names[v]

        def paint(mode: int, off: int, n: int) -> PaintColumn:
            if mode == PAINT_NONE:
                if off != 0:
                    raise DisplayListError(f"op {len(out)}: paint offset must be 0 for no paint")
                return PaintColumn(PAINT_NONE, b"")
            if mode == PAINT_SHARED:
                return PaintColumn(PAINT_SHARED, bv[rng("u8", nb, off, 4)])
            if mode == PAINT_PER_ITEM:
                return PaintColumn(PAINT_PER_ITEM, bv[rng("u8", nb, off, 4 * n)])
            raise DisplayListError(f"op {len(out)}: bad paint mode {mode}")

        out: list[Op] = []
        depth = 0
        pos = 0
        end = len(ops)
        while pos < end:
            if pos + 2 > end:
                raise DisplayListError(f"op {len(out)}: truncated op header")
            code, nwords = ops[pos], ops[pos + 1]
            want = _NWORDS.get(code)
            if want is None:
                raise DisplayListError(f"op {len(out)}: unknown opcode {code}")
            if nwords != want:
                raise DisplayListError(
                    f"op {len(out)}: opcode {code} needs {want} words, got {nwords}"
                )
            if pos + nwords > end:
                raise DisplayListError(f"op {len(out)}: truncated op record")
            a = ops[pos + 2 : pos + nwords]
            pos += nwords
            op: Op
            if code == OP_LAYER_BEGIN:
                depth += 1
                if depth > MAX_LAYER_DEPTH:
                    raise DisplayListError(f"layers nested deeper than {MAX_LAYER_DEPTH}")
                op = LayerBegin(fparam(a[0], "opacity", 0.0, 1.0))
            elif code == OP_LAYER_END:
                depth -= 1
                if depth < 0:
                    raise DisplayListError(f"op {len(out)}: LayerEnd without LayerBegin")
                op = LayerEnd()
            elif code == OP_FILL_POLYGONS:
                n_items, c_off, r_off, ic_off, n_contours, cc_off, n_vertices, xy_off = a
                colors = bv[rng("u8", nb, c_off, 4 * n_items)]
                rules = bv[rng("u8", nb, r_off, n_items)]
                if n_items and max(rules) > 1:
                    raise DisplayListError(f"op {len(out)}: bad fill rule {max(rules)}")
                item_contours = uv[rng("u32", nu, ic_off, n_items)]
                if sum(item_contours) != n_contours:
                    raise DisplayListError(
                        f"op {len(out)}: item contour counts do not sum to {n_contours}"
                    )
                contour_counts = uv[rng("u32", nu, cc_off, n_contours)]
                if sum(contour_counts) != n_vertices:
                    raise DisplayListError(
                        f"op {len(out)}: contour vertex counts do not sum to {n_vertices}"
                    )
                xy = fv[rng("f32", nf, xy_off, 2 * n_vertices)]
                op = FillPolygons(colors, rules, item_contours, contour_counts, xy)
            elif code == OP_CIRCLES:
                n, cx, cy, r, fm, fo, sm, so, sw = a
                radii = fv[rng("f32", nf, r, n)]
                if n and min(radii) < 0.0:
                    raise DisplayListError(f"op {len(out)}: negative radius")
                op = Circles(
                    fv[rng("f32", nf, cx, n)],
                    fv[rng("f32", nf, cy, n)],
                    radii,
                    paint(fm, fo, n),
                    paint(sm, so, n),
                    fparam(sw, "stroke width", 0.0),
                )
            elif code == OP_LINES:
                n, x1, y1, x2, y2, sm, so, sw, cap, ux, uy = a
                op = Lines(
                    fv[rng("f32", nf, x1, n)],
                    fv[rng("f32", nf, y1, n)],
                    fv[rng("f32", nf, x2, n)],
                    fv[rng("f32", nf, y2, n)],
                    paint(sm, so, n),
                    fparam(sw, "stroke width", 0.0),
                    enum(cap, CAPS, "cap"),
                    fparam(ux, "ux"),
                    fparam(uy, "uy"),
                )
            elif code == OP_RECTS:
                n, x, y, rw, rh, fm, fo, sm, so, wx, wy = a
                widths = fv[rng("f32", nf, rw, n)]
                heights = fv[rng("f32", nf, rh, n)]
                if n and (min(widths) < 0.0 or min(heights) < 0.0):
                    raise DisplayListError(f"op {len(out)}: negative rectangle size")
                op = Rects(
                    fv[rng("f32", nf, x, n)],
                    fv[rng("f32", nf, y, n)],
                    widths,
                    heights,
                    paint(fm, fo, n),
                    paint(sm, so, n),
                    fparam(wx, "stroke width x", 0.0),
                    fparam(wy, "stroke width y", 0.0),
                )
            elif code == OP_GLYPHS:
                op = self._glyphs(a, len(out), fv, uv, nf, nu, rng, paint, enum)
            else:  # OP_POLYLINES
                n, c_off, n_vertices, xy_off, sm, so, sw, cap, join, ml, ux, uy = a
                counts = uv[rng("u32", nu, c_off, n)]
                if sum(counts) != n_vertices:
                    raise DisplayListError(
                        f"op {len(out)}: polyline counts do not sum to {n_vertices}"
                    )
                op = Polylines(
                    counts,
                    fv[rng("f32", nf, xy_off, 2 * n_vertices)],
                    paint(sm, so, n),
                    fparam(sw, "stroke width", 0.0),
                    enum(cap, CAPS, "cap"),
                    enum(join, JOINS, "join"),
                    fparam(ml, "miter limit", 1.0),
                    fparam(ux, "ux"),
                    fparam(uy, "uy"),
                )
            out.append(op)
        if depth != 0:
            raise DisplayListError(f"{depth} unclosed layer(s)")
        if len(out) != self.n_ops:
            raise DisplayListError(f"header says {self.n_ops} ops, found {len(out)}")
        return out

    @staticmethod
    def _glyphs(
        a: Sequence[int],
        index: int,
        fv: memoryview,
        uv: memoryview,
        nf: int,
        nu: int,
        rng: Callable[[str, int, int, int], slice],
        paint: Callable[[int, int, int], PaintColumn],
        enum: Callable[[int, tuple[str, ...], str], str],
    ) -> Glyphs:
        """Validate and decode a Glyphs record (DISPLAYLIST.md 5, in its order)."""
        n_labels, mode, c_off, rule, lg_off, n_glyphs, g_off = a[:7]
        n_outlines, o_off, n_contours, cc_off, n_vertices, xy_off = a[7:]
        if mode not in (PAINT_SHARED, PAINT_PER_ITEM):
            raise DisplayListError(f"op {index}: bad paint mode {mode}")
        colors = paint(mode, c_off, n_labels)
        rule_name = enum(rule, RULES, "fill rule")
        label_glyphs = uv[rng("u32", nu, lg_off, n_labels)]
        if sum(label_glyphs) != n_glyphs:
            raise DisplayListError(f"op {index}: label glyph counts do not sum to {n_glyphs}")
        glyphs = uv[rng("u32", nu, g_off, 3 * n_glyphs)]
        outline = glyphs[:n_glyphs]
        if n_glyphs and max(outline) >= n_outlines:
            raise DisplayListError(
                f"op {index}: glyph outline index {max(outline)} out of range ({n_outlines})"
            )
        table = uv[rng("u32", nu, o_off, 3 * n_outlines)]
        widths = table[:n_outlines]
        heights = table[n_outlines : 2 * n_outlines]
        contours = table[2 * n_outlines :]
        if n_outlines and not (
            min(widths) >= 1
            and max(widths) <= MAX_GLYPH_MASK
            and min(heights) >= 1
            and max(heights) <= MAX_GLYPH_MASK
        ):
            raise DisplayListError(f"op {index}: glyph mask size out of [1, {MAX_GLYPH_MASK}]")
        if sum(contours) != n_contours:
            raise DisplayListError(f"op {index}: outline contour counts do not sum to {n_contours}")
        counts = uv[rng("u32", nu, cc_off, n_contours)]
        if sum(counts) != n_vertices:
            raise DisplayListError(f"op {index}: contour vertex counts do not sum to {n_vertices}")
        xy = fv[rng("f32", nf, xy_off, 2 * n_vertices)]
        k = v = 0
        for w, h, nc in zip(widths, heights, contours, strict=True):
            nv = sum(counts[k : k + nc])
            k += nc
            if nv:
                xs = xy[2 * v : 2 * (v + nv) : 2]
                ys = xy[2 * v + 1 : 2 * (v + nv) : 2]
                if (
                    min(xs) < 0.0
                    or max(xs) + GLYPH_SLACK > w
                    or min(ys) < 0.0
                    or max(ys) + GLYPH_SLACK > h
                ):
                    raise DisplayListError(f"op {index}: glyph vertex outside its mask")
            v += nv
        return Glyphs(
            colors,
            rule_name,
            label_glyphs,
            outline,
            glyphs[n_glyphs : 2 * n_glyphs].cast("B").cast("i"),
            glyphs[2 * n_glyphs :].cast("B").cast("i"),
            widths,
            heights,
            contours,
            counts,
            xy,
            (o_off, n_outlines, cc_off, n_contours, xy_off, n_vertices),
        )


# --- building ---


class GlyphTable(NamedTuple):
    """Where a glyph outline table sits in the pools (``Builder.glyph_table``)."""

    n_outlines: int
    outlines: int
    n_contours: int
    contour_counts: int
    n_vertices: int
    xy: int


class FillBatch:
    """Accumulates the items of one FillPolygons op."""

    __slots__ = ("colors", "contour_counts", "item_contours", "rules", "xy")

    def __init__(self) -> None:
        self.colors = bytearray()
        self.rules = bytearray()
        self.item_contours: array.array[int] = array.array("I")
        self.contour_counts: array.array[int] = array.array("I")
        self.xy: array.array[float] = array.array("f")

    def __len__(self) -> int:
        return len(self.rules)

    def add(self, rgba: bytes, rule: int, contours: Iterable[Sequence[float]]) -> None:
        """Add one item: device-space contours (flat xy), filled with ``rule`` (0 or 1).

        Contours with fewer than 3 vertices are dropped; an item without
        contours is dropped too.
        """
        k = 0
        for c in contours:
            n = len(c) // 2
            if n < 3:
                continue
            self.contour_counts.append(n)
            self.xy.extend(c)
            k += 1
        if k:
            self.colors += rgba
            self.rules.append(rule)
            self.item_contours.append(k)

    def add_flat(self, rgba: bytes, rule: int, counts: Sequence[int], xy: Sequence[float]) -> None:
        """Add one item from vertex counts (each >= 3) and the contours' concatenated xy.

        The same as ``add`` with those contours; an item without contours is dropped.
        """
        if counts:
            self.contour_counts.extend(counts)
            try:  # struct converts a list to float32 three times faster than array.extend
                self.xy.frombytes(struct.pack(f"{len(xy)}f", *xy))
            except OverflowError:  # beyond float32: array stores inf, as add does
                self.xy.extend(xy)
            self.colors += rgba
            self.rules.append(rule)
            self.item_contours.append(len(counts))


class Builder:
    """Appends ops to a display list under construction."""

    def __init__(self, width: float, height: float, background: Color | None) -> None:
        self._width = width
        self._height = height
        self._background = background
        self._ops: array.array[int] = array.array("I")
        self._f32: array.array[float] = array.array("f")
        self._u32: array.array[int] = array.array("I")
        self._u8 = bytearray()
        self._n_ops = 0
        self._depth = 0
        self._pending: list[int] = []  # ops words where Glyphs ops await their table

    # pool helpers: return the element offset of what was appended
    def _floats(self, values: Iterable[float] | array.array[float]) -> int:
        off = len(self._f32)
        self._f32.extend(values)
        return off

    def _u32s(self, values: Iterable[int] | array.array[int]) -> int:
        off = len(self._u32)
        self._u32.extend(values)
        return off

    def _bytes(self, data: bytes | bytearray | memoryview) -> int:
        off = len(self._u8)
        self._u8 += data
        return off

    def _paint(self, p: PaintColumn, n: int) -> tuple[int, int]:
        if p.mode == PAINT_NONE:
            return PAINT_NONE, 0
        size = 4 if p.mode == PAINT_SHARED else 4 * n
        if len(p.rgba) != size:
            raise DisplayListError(f"paint column has {len(p.rgba)} bytes, expected {size}")
        return p.mode, self._bytes(p.rgba)

    def _op(self, code: int, *fields: int) -> None:
        if any(f >= _U32_LIMIT for f in fields):
            raise DisplayListError("display list too large: an offset or count exceeds 2^32 - 1")
        self._ops.append(code)
        self._ops.append(2 + len(fields))
        self._ops.extend(fields)
        self._n_ops += 1

    @property
    def depth(self) -> int:
        return self._depth

    def layer_begin(self, opacity: float) -> None:
        if self._depth >= MAX_LAYER_DEPTH:
            raise DisplayListError(f"layers nested deeper than {MAX_LAYER_DEPTH}")
        self._op(OP_LAYER_BEGIN, _f32_bits(opacity))
        self._depth += 1

    def layer_end(self) -> None:
        if self._depth == 0:
            raise DisplayListError("layer_end without layer_begin")
        self._depth -= 1
        self._op(OP_LAYER_END)

    def fill_polygons(self, batch: FillBatch) -> None:
        if not len(batch):
            return
        self._op(
            OP_FILL_POLYGONS,
            len(batch),
            self._bytes(batch.colors),
            self._bytes(batch.rules),
            self._u32s(batch.item_contours),
            len(batch.contour_counts),
            self._u32s(batch.contour_counts),
            len(batch.xy) // 2,
            self._floats(batch.xy),
        )

    def circles(
        self,
        cx: array.array[float],
        cy: array.array[float],
        r: array.array[float],
        fill: PaintColumn,
        stroke: PaintColumn,
        stroke_width: float,
    ) -> None:
        n = len(cx)
        fm, fo = self._paint(fill, n)
        sm, so = self._paint(stroke, n)
        self._op(
            OP_CIRCLES,
            n,
            self._floats(cx),
            self._floats(cy),
            self._floats(r),
            fm,
            fo,
            sm,
            so,
            _f32_bits(stroke_width),
        )

    def lines(
        self,
        x1: array.array[float],
        y1: array.array[float],
        x2: array.array[float],
        y2: array.array[float],
        stroke: PaintColumn,
        width: float,
        cap: str,
        ux: float,
        uy: float,
    ) -> None:
        n = len(x1)
        sm, so = self._paint(stroke, n)
        self._op(
            OP_LINES,
            n,
            self._floats(x1),
            self._floats(y1),
            self._floats(x2),
            self._floats(y2),
            sm,
            so,
            _f32_bits(width),
            CAPS.index(cap),
            _f32_bits(ux),
            _f32_bits(uy),
        )

    def rects(
        self,
        x: array.array[float],
        y: array.array[float],
        w: array.array[float],
        h: array.array[float],
        fill: PaintColumn,
        stroke: PaintColumn,
        stroke_wx: float,
        stroke_wy: float,
    ) -> None:
        n = len(x)
        fm, fo = self._paint(fill, n)
        sm, so = self._paint(stroke, n)
        self._op(
            OP_RECTS,
            n,
            self._floats(x),
            self._floats(y),
            self._floats(w),
            self._floats(h),
            fm,
            fo,
            sm,
            so,
            _f32_bits(stroke_wx),
            _f32_bits(stroke_wy),
        )

    def polylines(
        self,
        counts: array.array[int],
        xy: array.array[float],
        stroke: PaintColumn,
        width: float,
        cap: str,
        join: str,
        miter_limit: float,
        ux: float,
        uy: float,
    ) -> None:
        n = len(counts)
        sm, so = self._paint(stroke, n)
        self._op(
            OP_POLYLINES,
            n,
            self._u32s(counts),
            len(xy) // 2,
            self._floats(xy),
            sm,
            so,
            _f32_bits(width),
            CAPS.index(cap),
            JOINS.index(join),
            _f32_bits(miter_limit),
            _f32_bits(ux),
            _f32_bits(uy),
        )

    def glyph_table(
        self,
        widths: array.array[int],
        heights: array.array[int],
        contours: array.array[int],
        contour_counts: array.array[int],
        xy: array.array[float],
    ) -> GlyphTable:
        """Append a glyph outline table (columns of ``Glyphs``) that ops can share."""
        n = len(widths)
        if len(heights) != n or len(contours) != n:
            raise DisplayListError("glyph table columns differ in length")
        off = len(self._u32)
        self._u32.extend(widths)
        self._u32.extend(heights)
        self._u32.extend(contours)
        return GlyphTable(
            n,
            off,
            len(contour_counts),
            self._u32s(contour_counts),
            len(xy) // 2,
            self._floats(xy),
        )

    def glyphs(
        self,
        table: GlyphTable | None,
        colors: PaintColumn,
        rule: int,
        label_glyphs: array.array[int],
        outline: array.array[int],
        x16: array.array[int],
        y16: array.array[int],
    ) -> None:
        """A Glyphs op: labels of glyphs (outline indices and 1/16 px positions).

        With ``table=None`` the op refers to the table that ``set_glyph_table``
        appends later (one table shared by every such op).
        """
        n = len(outline)
        if len(x16) != n or len(y16) != n:
            raise DisplayListError("glyph columns differ in length")
        if colors.mode == PAINT_NONE:
            raise DisplayListError("a Glyphs op needs a paint")
        mode, c_off = self._paint(colors, len(label_glyphs))
        lg_off = self._u32s(label_glyphs)
        g_off = len(self._u32)
        self._u32.extend(outline)
        self._u32.frombytes(x16.tobytes())
        self._u32.frombytes(y16.tobytes())
        if table is None:
            self._pending.append(len(self._ops) + 9)
            table = GlyphTable(0, 0, 0, 0, 0, 0)
        self._op(OP_GLYPHS, len(label_glyphs), mode, c_off, rule, lg_off, n, g_off, *table)

    @property
    def awaits_glyph_table(self) -> bool:
        """True if some Glyphs op was added without a table."""
        return bool(self._pending)

    def set_glyph_table(self, table: GlyphTable) -> None:
        """Point every Glyphs op added without a table at ``table``."""
        if any(f >= _U32_LIMIT for f in table):
            raise DisplayListError("display list too large: an offset or count exceeds 2^32 - 1")
        for pos in self._pending:
            self._ops[pos : pos + 6] = array.array("I", table)
        self._pending.clear()

    def finish(self) -> DisplayList:
        """The finished display list; raises DisplayListError if it cannot be encoded."""
        if self._depth:
            raise DisplayListError(f"{self._depth} unclosed layer(s)")
        if self._pending:
            raise DisplayListError("Glyphs ops without an outline table")
        if not _all_finite(self._f32):
            raise DisplayListError(
                "geometry does not fit float32 device space"
                " (a coordinate overflows or is not finite)"
            )
        for name, n in (
            ("ops", len(self._ops)),
            ("f32", len(self._f32)),
            ("u32", len(self._u32)),
            ("u8", len(self._u8)),
        ):
            if n >= _U32_LIMIT:
                raise DisplayListError(f"display list too large: {name} needs {n} elements")
        return DisplayList(
            self._width,
            self._height,
            self._background,
            self._n_ops,
            self._ops,
            self._f32,
            self._u32,
            self._u8,
        )
