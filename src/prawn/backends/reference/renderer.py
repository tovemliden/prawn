"""The reference backend: walks a display list and paints it (docs/DISPLAYLIST.md 4)."""

from concurrent.futures import ThreadPoolExecutor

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
    LayerBegin,
    LayerEnd,
    Op,
    Rects,
)
from prawn.raster.image import Image

__all__ = ["ReferenceBackend"]

_NATIVE = frozenset({"FillPolygons", "Circles", "Rects"})
_FALLBACK_ONLY = frozenset({"FillPolygons"})


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationError(
            f"expected an int >= 1, got {describe(value)}", f"ReferenceBackend.{name}"
        )
    return value


class ReferenceBackend:
    """Pure Python rasterizer; always available.

    ``subsamples`` is S, the number of sub-scanlines per pixel row used where
    polygon edges cross (DESIGN.md 7.2). ``threads`` > 1 renders horizontal
    bands of the image on that many threads (useful on free-threaded
    Python); the result is identical to ``threads=1``. ``native_ops=False``
    renders everything through ``FillPolygons`` (for testing the fallback).
    """

    name = "reference"

    __slots__ = ("_native", "subsamples", "threads")

    def __init__(self, *, subsamples: int = 16, threads: int = 1, native_ops: bool = True) -> None:
        self.subsamples = _positive_int(subsamples, "subsamples")
        self.threads = _positive_int(threads, "threads")
        if not isinstance(native_ops, bool):
            raise ValidationError(
                f"expected a bool, got {describe(native_ops)}", "ReferenceBackend.native_ops"
            )
        self._native = native_ops

    @property
    def supported_ops(self) -> frozenset[str]:
        return _NATIVE if self._native else _FALLBACK_ONLY

    def available(self) -> bool:
        return True

    def __repr__(self) -> str:
        return (
            f"ReferenceBackend(subsamples={self.subsamples}, threads={self.threads},"
            f" native_ops={self._native})"
        )

    def render(self, display_list: DisplayList, target: Image, *, antialias: bool = True) -> None:
        """Composite ``display_list`` onto ``target`` (validates the list first)."""
        ops = display_list.decode()
        job = _Job(ops, display_list, antialias, self.subsamples)
        width, height = target.width, target.height
        stride = 4 * width
        bands = min(self.threads, height)
        if bands <= 1:
            job.run(target.data, width, 0, height)
            return
        bounds = [height * k // bands for k in range(bands + 1)]
        data = target.data

        def band(lo: int, hi: int) -> bytearray:
            buf = bytearray(data[lo * stride : hi * stride])
            job.run(buf, width, lo, hi)
            return buf

        with ThreadPoolExecutor(max_workers=bands) as pool:
            results = list(pool.map(band, bounds[:-1], bounds[1:]))
        for lo, hi, buf in zip(bounds[:-1], bounds[1:], results, strict=True):
            data[lo * stride : hi * stride] = buf


class _Job:
    """One render: the decoded ops and settings, run on one band of rows at a time."""

    __slots__ = ("antialias", "background", "height", "ops", "subsamples", "width")

    def __init__(self, ops: list[Op], dl: DisplayList, antialias: bool, subsamples: int) -> None:
        self.ops = ops
        self.background: Color | None = dl.background
        self.width = dl.width
        self.height = dl.height
        self.antialias = antialias
        self.subsamples = subsamples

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
                            subsamples=self.subsamples,
                        )
            elif isinstance(op, Circles):
                _circles(surface, op, aa)
            elif isinstance(op, Rects):
                _rects(surface, op, aa)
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
