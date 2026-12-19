"""The reference backend: walks a display list and paints it (docs/DISPLAYLIST.md 4)."""

import array
import dataclasses
from concurrent.futures import ThreadPoolExecutor
from typing import cast

from prawn._validate import describe
from prawn.backends.reference import circle, rect, scanline
from prawn.backends.reference.composite import Surface
from prawn.color import Color
from prawn.errors import ValidationError
from prawn.lower.displaylist import (
    Circles,
    DisplayList,
    DisplayListError,
    FillPolygons,
    Glyphs,
    LayerBegin,
    LayerEnd,
    Op,
    PaintColumn,
    Rects,
)
from prawn.raster.image import Image

__all__ = ["ReferenceBackend"]

_NATIVE = frozenset({"FillPolygons", "Circles", "Rects", "Glyphs"})
_FALLBACK_ONLY = frozenset({"FillPolygons"})


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationError(
            f"expected an int >= 1, got {describe(value)}", f"ReferenceBackend.{name}"
        )
    return value


class ReferenceBackend:
    """Pure Python rasterizer; always available.

    Coverage is the exact area of each shape in each pixel (DESIGN.md 7.2).
    ``threads`` > 1 renders horizontal
    bands of the image on that many threads (useful on free-threaded
    Python); the result is identical to ``threads=1``. ``native_ops=False``
    renders everything through ``FillPolygons`` (for testing the fallback).
    """

    name = "reference"

    __slots__ = ("_native", "threads")

    def __init__(self, *, threads: int = 1, native_ops: bool = True) -> None:
        self.threads = _positive_int(threads, "threads")
        if not isinstance(native_ops, bool):
            raise ValidationError(
                f"expected a bool, got {describe(native_ops)}", "ReferenceBackend.native_ops"
            )
        self._native = native_ops

    @property
    def supported_ops(self) -> frozenset[str]:
        """``FillPolygons``, ``Circles``, ``Rects`` and ``Glyphs`` (only ``FillPolygons``
        if not native_ops)."""
        return _NATIVE if self._native else _FALLBACK_ONLY

    def available(self) -> bool:
        """Always True: the reference backend is pure Python."""
        return True

    def __repr__(self) -> str:
        return f"ReferenceBackend(threads={self.threads}, native_ops={self._native})"

    def render(self, display_list: DisplayList, target: Image, *, antialias: bool = True) -> None:
        """Composite ``display_list`` onto ``target`` (validates the list first)."""
        ops = display_list.decode()
        job = _Job(ops, display_list, antialias)
        width, height = target.width, target.height
        stride = 4 * width
        bands = min(self.threads, height)
        if bands <= 1:
            job.run(target.data, width, 0, height)
            return
        bounds = [height * k // bands for k in range(bands + 1)]
        data = target.data
        job.ops = detach(ops)

        def band(lo: int, hi: int) -> bytearray:
            buf = bytearray(data[lo * stride : hi * stride])
            job.run(buf, width, lo, hi)
            return buf

        with ThreadPoolExecutor(max_workers=bands) as pool:
            results = list(pool.map(band, bounds[:-1], bounds[1:]))
        for lo, hi, buf in zip(bounds[:-1], bounds[1:], results, strict=True):
            data[lo * stride : hi * stride] = buf


def _copy(value: object) -> object:
    if isinstance(value, memoryview):
        if value.format == "B":
            return bytes(value)
        out = array.array(value.format.lstrip("@=<"))
        out.frombytes(value.tobytes())
        return out
    if isinstance(value, PaintColumn) and isinstance(value.rgba, memoryview):
        return value._replace(rgba=bytes(value.rgba))
    return value


def detach(ops: list[Op]) -> list[Op]:
    """Copies of ``ops`` that hold bytes and arrays instead of memoryviews.

    The bands of a threaded render share the ops. On free-threaded Python,
    slicing one memoryview from several threads races on the export count
    of its buffer (CPython does not synchronize it), which can release the
    buffer under a live view; bytes and arrays are safe to slice
    concurrently. The copy is made once, before the threads start, and
    costs one pass over the pools.
    """
    out: list[Op] = []
    for op in ops:
        changes = {}
        for f in dataclasses.fields(op):
            value = getattr(op, f.name)
            copied = _copy(value)
            if copied is not value:
                changes[f.name] = copied
        out.append(dataclasses.replace(op, **changes) if changes else op)  # type: ignore[arg-type]
    return out


class _Job:
    """One render: the decoded ops and settings, run on one band of rows at a time."""

    __slots__ = ("antialias", "background", "height", "ops", "width")

    def __init__(self, ops: list[Op], dl: DisplayList, antialias: bool) -> None:
        self.ops = ops
        self.background: Color | None = dl.background
        self.width = dl.width
        self.height = dl.height
        self.antialias = antialias

    def run(self, buf: bytearray, width: int, lo: int, hi: int) -> None:
        """Paint rows [lo, hi) into ``buf``, which holds exactly those rows."""
        aa = self.antialias
        target = Surface(buf, width, lo, lo, hi)
        bg = self.background
        if bg is not None:
            painter = target.painter(bytes((bg.r, bg.g, bg.b, bg.a)))
            rect.fill_rect(painter, 0.0, 0.0, self.width, self.height, antialias=aa)
        stack = [target]
        opacities: list[float] = []
        masks: dict[tuple[object, ...], list[tuple[int, int, float]]] = {}  # this band's
        for op in self.ops:
            surface = stack[-1]
            if isinstance(op, FillPolygons):
                for rgba, rule, contours in op.items():
                    if rgba[3]:
                        scanline.fill_polygon(
                            surface.painter(rgba),
                            contours,
                            scanline.EVENODD if rule == "evenodd" else scanline.NONZERO,
                            antialias=aa,
                        )
            elif isinstance(op, Circles):
                _circles(surface, op, aa)
            elif isinstance(op, Rects):
                _rects(surface, op, aa)
            elif isinstance(op, Glyphs):
                _glyphs(surface, op, aa, masks)
            elif isinstance(op, LayerBegin):
                stack.append(surface.new_layer())
                opacities.append(op.opacity)
            elif isinstance(op, LayerEnd):
                layer = stack.pop()
                stack[-1].composite(layer, opacities.pop())
            else:
                raise DisplayListError(f"the reference backend does not render {op.name} ops")


def _circles(surface: Surface, op: Circles, aa: bool) -> None:
    hw = op.stroke_width / 2
    fill, stroke = op.fill, op.stroke
    cxs, cys, rs = op.cx, op.cy, op.r
    for i in range(len(op)):
        cx, cy, r = cxs[i], cys[i], rs[i]
        fc = fill.color(i)
        if fc is not None and fc[3] and r > 0.0:
            circle.fill_disc(surface.painter(fc), cx, cy, r, antialias=aa)
        sc = stroke.color(i)
        if sc is not None and sc[3] and hw > 0.0:
            circle.fill_ring(surface.painter(sc), cx, cy, r - hw, r + hw, antialias=aa)


def _rects(surface: Surface, op: Rects, aa: bool) -> None:
    hx, hy = op.stroke_wx / 2, op.stroke_wy / 2
    fill, stroke = op.fill, op.stroke
    for i in range(len(op)):
        x, y, w, h = op.x[i], op.y[i], op.w[i], op.h[i]
        fc = fill.color(i)
        if fc is not None and fc[3]:
            rect.fill_rect(surface.painter(fc), x, y, x + w, y + h, antialias=aa)
        sc = stroke.color(i)
        if sc is not None and sc[3] and (hx > 0.0 or hy > 0.0):
            rect.fill_frame(
                surface.painter(sc),
                (x - hx, y - hy, x + w + hx, y + h + hy),
                (x + hx, y + hy, x + w - hx, y + h - hy),
                antialias=aa,
            )


class _MaskSink:
    """A span sink that records the nonzero coverage of a glyph mask, row-major."""

    __slots__ = ("cells", "width", "y_hi", "y_lo")

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.y_lo = 0
        self.y_hi = height
        self.cells: list[tuple[int, int, float]] = []  # (column, row, coverage)

    def span(self, y: int, x0: int, x1: int, coverage: float) -> None:
        # The rasterizer passes coverage already clamped (> COVERAGE_EPS, snapped to 1).
        self.cells.extend((x, y, coverage) for x in range(x0, x1))


def _mask(op: Glyphs, k: int, start: tuple[int, int], sub: int, aa: bool) -> list:
    """The mask of outline ``k`` at subpixel offset ``sub`` (DISPLAYLIST.md 4, "Glyphs")."""
    fx = (sub & 15) / 16
    fy = (sub >> 4) / 16
    c, v = start
    contours = []
    for n in op.contour_counts[c : c + op.contours[k]]:
        xy = cast(list[float], op.xy[2 * v : 2 * (v + n)].tolist())
        xy[0::2] = [x + fx for x in xy[0::2]]
        xy[1::2] = [y + fy for y in xy[1::2]]
        contours.append(xy)
        v += n
    sink = _MaskSink(op.widths[k], op.heights[k])
    rule = scanline.EVENODD if op.rule == "evenodd" else scanline.NONZERO
    scanline.fill_polygon(sink, contours, rule, antialias=aa)
    return sink.cells


def _glyphs(surface: Surface, op: Glyphs, aa: bool, masks: dict[tuple[object, ...], list]) -> None:
    """Each label: the clamped sum of its glyph masks, blended once."""
    width, y_lo, y_hi = surface.width, surface.y_lo, surface.y_hi
    starts: list[tuple[int, int]] | None = None
    outline, x16s, y16s, widths, heights = op.outline, op.x16, op.y16, op.widths, op.heights
    g = 0
    for i, n in enumerate(op.label_glyphs):
        first = g
        g += n
        rgba = op.colors.color(i)
        if rgba is None or not rgba[3]:
            continue
        acc: dict[tuple[int, int], float] = {}
        for j in range(first, g):
            k, x16, y16 = outline[j], x16s[j], y16s[j]
            gx, gy = x16 >> 4, y16 >> 4
            if gy >= y_hi or gy + heights[k] <= y_lo or gx >= width or gx + widths[k] <= 0:
                continue
            sub = (x16 & 15) | (y16 & 15) << 4
            key = (op.table, k, sub, op.rule)
            cells = masks.get(key)
            if cells is None:
                if starts is None:
                    starts = op.outline_starts()
                cells = masks[key] = _mask(op, k, starts[k], sub, aa)
            for cx, cy, cov in cells:
                x, y = gx + cx, gy + cy
                if 0 <= x < width and y_lo <= y < y_hi:
                    acc[(x, y)] = acc.get((x, y), 0.0) + cov
        painter = surface.painter(rgba)
        for (x, y), cov in acc.items():
            painter.span(y, x, x + 1, cov if cov < 1.0 else 1.0)
