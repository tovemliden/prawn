"""The lowering pass: model -> display list (DESIGN.md 5 and 6).

``lower(document)`` walks the model once, resolving style and transforms,
and emits ops. Geometry is flattened and stroked in user space, then
transformed to device space (see ``flatten`` and ``stroke``). Long
straight-segment polylines (polylines, polygons, ``Polylines`` batches,
paths without curves) are simplified first, within the flattening share
of the tolerance they do not need (see ``simplify``).

Opacity (DESIGN.md 6): an opacity below 1 is *folded* into the colors of
the only thing it applies to, or, when it applies to several overlapping
things, rendered through an offscreen layer (``LayerBegin`` /
``LayerEnd``). Several things means: a group with more than one child, a
batch with more than one item, or a shape (or batch item) with both a
visible fill and a visible stroke. Opacities of nested single-child groups
multiply.

Batch nodes become batch ops (``Circles``, ``Lines``, ``Rects``,
``Polylines``) when the backend supports the op and the op can represent
the batch exactly in device space; otherwise they fall back to one
``FillPolygons`` op that describes the same shapes (DESIGN.md 5.1):

* ``Circles``, ``Lines``, ``Polylines``: the transform must be a
  similarity (circles stay circles, stroke widths stay uniform);
* ``Rects``: the transform must keep rectangles axis-aligned, and a stroke
  must have miter joins that do not hit the miter limit;
* ``Polylines``: no visible fill (the op only strokes);
* no dashed strokes on any batch op.

Within a batch, items are painted in order, each fill then its stroke, as
SVG paints the equivalent ``<g>`` of elements.
"""

import array
import math
import numbers
import operator
from collections.abc import Callable, Iterable, Sequence

from prawn.color import Color
from prawn.errors import ValidationError
from prawn.geometry import Affine
from prawn.limits import Limits
from prawn.lower.budget import vertex_budget
from prawn.lower.displaylist import Builder, DisplayList, DisplayListError, FillBatch, PaintColumn
from prawn.lower.flatten import Subpath, ellipse, flatten_path, rect
from prawn.lower.glyphmasks import MaskCache
from prawn.lower.resolve import (
    ROOT,
    Resolved,
    StrokeGeometry,
    axis_aligned,
    document_transform,
    finite,
    resolve,
    scale_alpha,
    similarity_scale,
    singular,
    user_tolerance,
)
from prawn.lower.simplify import (
    MIN_VERTICES,
    Simplifier,
    fill_simplifier,
    simplify_xy,
    simplify_xy_columns,
    sparse,
    stroke_simplifier,
)
from prawn.lower.stroke import stroke_subpaths
from prawn.lower.text import TextCache, lower_text
from prawn.model.batches import CircleBatch, LineBatch, PolylineBatch, RectBatch, TextBatch
from prawn.model.nodes import (
    Circle,
    Document,
    Ellipse,
    Group,
    Line,
    Node,
    PathShape,
    Polygon,
    Polyline,
    Rect,
    Text,
)
from prawn.model.path import Path
from prawn.model.style import LineJoin, Style

__all__ = ["ALL_OPS", "Lowerer", "lower"]

CIRCLE_FALLBACK_TOLERANCE = 0.25
"""Circle batches that fall back to ``FillPolygons`` are flattened at this
fraction of the tolerance. The fallback must match the exact ``Circles`` op
within the conformance tolerance (DESIGN.md 5.1, 9.2), and at the full
0.1 px the polygon's edge pixels differ from the exact disc by up to 9/255
in up to 8% of the pixels of a circle-heavy scene; at 0.025 px they agree
within 2/255 almost everywhere, for twice the vertices."""

ALL_OPS: frozenset[str] = frozenset(
    {"FillPolygons", "Circles", "Lines", "Rects", "Polylines", "Glyphs"}
)
"""Every drawing op lowering can emit. ``FillPolygons`` is mandatory for backends;
``LayerBegin`` / ``LayerEnd`` are structural and always emitted when needed."""

type Geometry = Callable[[float, bool], list[Subpath]]
"""Flattens a shape at a tolerance; the flag says whether it is for a stroke's centerline."""
"""User-space subpaths of one element, flattened at the given user-space tolerance."""

_NONZERO = 0
_EVENODD = 1
_SQRT2 = math.sqrt(2.0)


def lower(
    document: Document,
    *,
    supported_ops: frozenset[str] | set[str] = ALL_OPS,
    tolerance: float = 0.1,
    glyph_masks: bool = True,
) -> DisplayList:
    """Lower a document to a display list for a backend that handles ``supported_ops``.

    ``tolerance`` is the maximum distance, in device pixels, between a
    curve (or an ideal stroke outline) and its polygonal approximation.
    Raises ``ValidationError`` for bad arguments and ``DisplayListError``
    when the geometry cannot be encoded (coordinates beyond float32 range,
    more than 2^32 - 1 elements in a pool) or flattening and stroking would
    make more than ``Limits.max_lowered_vertices`` vertices.

    ``glyph_masks=False`` lowers filled text exactly as its outline paths
    (no 1/16 px snapping, no ``Glyphs`` op; DESIGN.md 4.6), for tests and
    comparisons.
    """
    if not isinstance(document, Document):
        raise ValidationError(f"expected a Document, got {type(document).__name__}", "document")
    if type(tolerance) is float:  # the common case, without the ABC checks below
        tol = tolerance
    elif isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Real):
        raise ValidationError(f"must be a finite number > 0, got {tolerance!r}", "tolerance")
    else:
        try:
            tol = float(tolerance)
        except OverflowError, ValueError, TypeError:
            tol = math.nan
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValidationError(f"must be a finite number > 0, got {tolerance!r}", "tolerance")
    if type(supported_ops) is frozenset:  # backends' supported_ops
        ops = supported_ops
    elif isinstance(supported_ops, (str, bytes)) or not isinstance(supported_ops, Iterable):
        raise ValidationError(
            f"expected a set of op names, got {type(supported_ops).__name__}", "supported_ops"
        )
    else:
        try:
            ops = frozenset(supported_ops)
        except TypeError:
            raise ValidationError("expected a set of op names (strings)", "supported_ops") from None
    if not isinstance(glyph_masks, bool):
        raise ValidationError(f"expected a bool, got {type(glyph_masks).__name__}", "glyph_masks")
    if "FillPolygons" not in ops:
        raise ValidationError(
            "must include 'FillPolygons', which every backend supports", "supported_ops"
        )
    builder = Builder(float(document.width), float(document.height), document.background)
    with vertex_budget(Limits.current().max_lowered_vertices):
        lowerer = Lowerer(builder, ops, tol, glyph_masks=glyph_masks)
        lowerer.run(document)
        if builder.awaits_glyph_table:
            builder.set_glyph_table(lowerer.mask_cache.write(builder))
    return builder.finish()


# --- helpers ---


def _device(m: Affine, xy: Sequence[float]) -> list[float]:
    """Transform flat user-space coordinates to device space."""
    a, b, c, d, e, f = m.a, m.b, m.c, m.d, m.e, m.f
    out = [0.0] * len(xy)
    for i in range(0, len(xy), 2):
        x, y = xy[i], xy[i + 1]
        out[i] = a * x + c * y + e
        out[i + 1] = b * x + d * y + f
    return out


def _f32(values: Sequence[float]) -> array.array[float]:
    """A float32 column (an ``array('f', ...)`` from a list converts fastest)."""
    return array.array("f", values.tolist() if isinstance(values, memoryview) else values)


def _columns(
    m: Affine, xs: Sequence[float], ys: Sequence[float]
) -> tuple[array.array[float], array.array[float]]:
    """Transform x and y columns to device-space float32 columns."""
    a, b, c, d, e, f = m.a, m.b, m.c, m.d, m.e, m.f
    if b == 0.0 and c == 0.0:
        dx = _f32(xs) if a == 1.0 and e == 0.0 else array.array("f", [a * x + e for x in xs])
        dy = _f32(ys) if d == 1.0 and f == 0.0 else array.array("f", [d * y + f for y in ys])
        return dx, dy
    return (
        array.array("f", [a * x + c * y + e for x, y in zip(xs, ys, strict=True)]),
        array.array("f", [b * x + d * y + f for x, y in zip(xs, ys, strict=True)]),
    )


def _rgba(c: Color, k: float) -> bytes:
    return bytes((c.r, c.g, c.b, scale_alpha(c.a, k)))


def _scale_colors(colors: bytes, k: float) -> bytes:
    """Per-item RGBA8 colors with alpha multiplied by k (a byte-table lookup, C speed)."""
    if k >= 1.0:
        return colors
    table = bytes(scale_alpha(a, k) for a in range(256))
    out = bytearray(colors)
    out[3::4] = out[3::4].translate(table)
    return bytes(out)


class _Paint:
    """A resolved paint for a shape or batch: per-item colors or one color, alpha scaled."""

    __slots__ = ("per_item", "shared")

    def __init__(self, shared: bytes | None, per_item: bytes | None) -> None:
        self.shared = shared
        self.per_item = per_item

    @property
    def visible(self) -> bool:
        return self.per_item is not None or self.shared is not None

    def column(self) -> PaintColumn:
        if self.per_item is not None:
            return PaintColumn.per_item(self.per_item)
        if self.shared is not None:
            return PaintColumn.shared(self.shared)
        return PaintColumn.none()

    def subset(self, keep: list[int]) -> _Paint:
        """The paint for the kept items only."""
        if self.per_item is None:
            return self
        p = self.per_item
        return _Paint(None, b"".join(p[4 * i : 4 * i + 4] for i in keep))

    def color(self, i: int) -> bytes | None:
        if self.per_item is not None:
            c = self.per_item[4 * i : 4 * i + 4]
            return c if c[3] else None
        return self.shared


def _paint(color: Color | None, per_item: bytes | None, k: float) -> _Paint:
    if k <= 0.0:
        return _Paint(None, None)
    if per_item is not None:
        return _Paint(None, _scale_colors(per_item, k))
    if color is None:
        return _Paint(None, None)
    rgba = _rgba(color, k)
    return _Paint(rgba if rgba[3] else None, None)


# --- the pass ---


class Lowerer:
    """One lowering run. ``paint_path`` is the entry point for text lowering (see ``text``)."""

    def __init__(
        self, builder: Builder, ops: frozenset[str], tolerance: float, *, glyph_masks: bool = True
    ) -> None:
        self.builder = builder
        self.ops = ops
        self.tolerance = tolerance
        self.text_cache = TextCache()  # glyph plans of this call (see ``text``)
        self.glyph_masks = glyph_masks  # filled labels as glyph masks (``glyphmasks``)
        self.mask_cache = MaskCache()
        self.simplifiers: dict[tuple[StrokeGeometry | None, float], Simplifier | None] = {}

    def run(self, document: Document) -> None:
        # An explicit stack instead of recursion: nesting depth is bounded by
        # Limits.max_depth, which may exceed Python's recursion limit.
        try:
            ctm = document_transform(document)
        except ValidationError:
            raise DisplayListError("the viewBox transform overflows float64") from None
        stack: list[tuple[Node, Affine, Resolved, float] | None] = [
            (child, ctm, ROOT, 1.0) for child in reversed(document.children)
        ]
        while stack:
            item = stack.pop()
            if item is None:
                self.builder.layer_end()
                continue
            node, ctm, parent, alpha = item
            if isinstance(node, Group):
                eff = alpha * node.style.opacity
                child_ctm = _compose(ctm, node.transform)
                if eff <= 0.0 or not node.children or singular(child_ctm):
                    continue
                res = resolve(parent, node.style)
                if eff < 1.0 and len(node.children) > 1:
                    self.builder.layer_begin(eff)
                    stack.append(None)
                    eff = 1.0
                stack.extend((child, child_ctm, res, eff) for child in reversed(node.children))
            else:
                self.node(node, ctm, parent, alpha)

    def node(self, node: Node, ctm: Affine, parent: Resolved, alpha: float) -> None:
        """Lower one non-group node."""
        if not self._drawable(ctm):
            return  # everything collapses to zero area
        match node:
            case Text() | TextBatch():
                lower_text(self, node, ctm, parent, alpha)
            case CircleBatch():
                self._circles(node, ctm, parent, alpha)
            case LineBatch():
                self._lines(node, ctm, parent, alpha)
            case RectBatch():
                self._rects(node, ctm, parent, alpha)
            case PolylineBatch():
                self._polylines(node, ctm, parent, alpha)
            case _:
                geometry, has_area = _shape_geometry(node)
                if geometry is not None:
                    self._paint(geometry, ctm, parent, node.style, alpha, has_area)

    @staticmethod
    def _drawable(ctm: Affine) -> bool:
        """False for a singular transform; raises for one that overflowed.

        A non-finite transform (nested scales whose product overflows) would
        make every coordinate non-finite, and the device tolerance zero or
        NaN, so flattening would hit its segment cap for every curve before
        the builder rejected the result: fail early instead.
        """
        if not finite(ctm):
            raise DisplayListError(f"transform {ctm!r} overflows float64 (not finite)")
        return not singular(ctm)

    # --- single shapes ---

    def paint_path(
        self, path: Path, ctm: Affine, parent: Resolved, style: Style, alpha: float
    ) -> None:
        """Fill and stroke ``path`` (user space under ``ctm``) with ``style``, as a ``<path>``."""
        if not self._drawable(ctm):
            return
        commands, coords = path.commands, path.coords
        self._paint(lambda t, _: flatten_path(commands, coords, t), ctm, parent, style, alpha, True)

    def paint_paths(self, items: Iterable[tuple[Path, Resolved]], ctm: Affine) -> None:
        """Paint paths as one ``FillPolygons`` op: per path its fill, then its stroke.

        Each path comes with its fully resolved style; there is no opacity to
        fold or layer here (the caller handles a batch's opacity).
        """
        if not self._drawable(ctm):
            return
        tol = user_tolerance(ctm, self.tolerance)
        batch = FillBatch()
        for path, res in items:
            commands, coords = path.commands, path.coords

            def geometry(
                t: float, _: bool, commands: str = commands, coords: Sequence[float] = coords
            ) -> list[Subpath]:
                return flatten_path(commands, coords, t)

            fill = _paint(res.fill, None, res.fill_opacity)
            if fill.shared is not None:
                rule = _EVENODD if res.fill_rule == "evenodd" else _NONZERO
                batch.add(fill.shared, rule, self._fill_contours(geometry, ctm, tol))
            if res.stroke.width > 0.0:
                stroke = _paint(res.stroke_paint, None, res.stroke_opacity)
                if stroke.shared is not None:
                    batch.add(
                        stroke.shared,
                        _NONZERO,
                        self._stroke_contours(geometry, ctm, res.stroke, tol),
                    )
        if len(batch):
            self.builder.fill_polygons(batch)

    def _paint(
        self,
        geometry: Geometry,
        ctm: Affine,
        parent: Resolved,
        style: Style,
        alpha: float,
        has_area: bool,
    ) -> None:
        """Fill and stroke the geometry of one element."""
        a = alpha * style.opacity
        if a <= 0.0:
            return
        res = resolve(parent, style)
        g = res.stroke
        fill_color = res.fill if has_area else None
        stroke_color = res.stroke_paint if g.width > 0.0 else None
        fill = _paint(fill_color, None, res.fill_opacity)
        stroke = _paint(stroke_color, None, res.stroke_opacity)
        if not (fill.visible or stroke.visible):
            return
        layer = a < 1.0 and fill.visible and stroke.visible
        if not layer and a < 1.0:  # fold the opacity into the one visible paint
            fill = _paint(fill_color, None, res.fill_opacity * a)
            stroke = _paint(stroke_color, None, res.stroke_opacity * a)
        batch = FillBatch()
        tol = user_tolerance(ctm, self.tolerance)
        if fill.shared is not None:
            rule = _EVENODD if res.fill_rule == "evenodd" else _NONZERO
            batch.add(fill.shared, rule, self._fill_contours(geometry, ctm, tol))
        if stroke.shared is not None:
            batch.add(stroke.shared, _NONZERO, self._stroke_contours(geometry, ctm, g, tol))
        self._emit(batch, a if layer else 1.0)

    def _simplifier(self, g: StrokeGeometry | None, budget: float) -> Simplifier | None:
        """The simplifier for a fill (``g`` None) or a stroke, made once per lowering call."""
        key = (g, budget)
        try:
            return self.simplifiers[key]
        except KeyError:
            simp = fill_simplifier(budget) if g is None else stroke_simplifier(g, budget)
            self.simplifiers[key] = simp
            return simp

    def _fill_contours(self, geometry: Geometry, ctm: Affine, tol: float) -> list[list[float]]:
        subs = geometry(tol, False)
        if isinstance(geometry, _Straight):
            # No flattening error: half the tolerance goes to simplification.
            simp = self._simplifier(None, tol / 2.0)
            if simp is not None:
                return [_device(ctm, simplify_xy(s.xy, True, simp)) for s in subs]
        return [_device(ctm, s.xy) for s in subs]

    def _stroke_contours(
        self, geometry: Geometry, ctm: Affine, g: StrokeGeometry, tol: float
    ) -> list[list[float]]:
        # Half the tolerance for flattening and half for the round pieces, so
        # the stroke outline is within the tolerance of the ideal one.
        # Straight geometry has no flattening error: that half goes to
        # simplification instead (``simplify``).
        half = tol / 2.0
        subs = geometry(half, True)
        if isinstance(geometry, _Straight):
            simp = self._simplifier(g, half)
            if simp is not None:
                subs = [
                    Subpath(simplify_xy(s.xy, s.closed, simp), s.closed) if s.smooth is None else s
                    for s in subs
                ]
        return [_device(ctm, c) for c in stroke_subpaths(subs, g, half)]

    def _emit(self, batch: FillBatch, layer_opacity: float) -> None:
        if not len(batch):
            return
        if layer_opacity < 1.0:
            self.builder.layer_begin(layer_opacity)
            self.builder.fill_polygons(batch)
            self.builder.layer_end()
        else:
            self.builder.fill_polygons(batch)

    # --- batches ---

    def _batch_paints(
        self,
        node: CircleBatch | LineBatch | RectBatch | PolylineBatch,
        n: int,
        parent: Resolved,
        alpha: float,
        has_area: bool,
    ) -> tuple[Resolved, _Paint, _Paint, float] | None:
        """Resolve a batch's paints. Returns (style, fill, stroke, layer opacity) or None."""
        a = alpha * node.style.opacity
        if a <= 0.0 or n == 0:
            return None
        res = resolve(parent, node.style)
        g = res.stroke
        fill_color = res.fill if has_area else None
        fill_items = node.fill_colors if has_area else None
        stroke_on = g.width > 0.0
        stroke_color = res.stroke_paint if stroke_on else None
        stroke_items = node.stroke_colors if stroke_on else None
        fill = _paint(fill_color, fill_items, res.fill_opacity)
        stroke = _paint(stroke_color, stroke_items, res.stroke_opacity)
        if not (fill.visible or stroke.visible):
            return None
        layer = a < 1.0 and (n > 1 or (fill.visible and stroke.visible))
        if not layer and a < 1.0:
            fill = _paint(fill_color, fill_items, res.fill_opacity * a)
            stroke = _paint(stroke_color, stroke_items, res.stroke_opacity * a)
            if not (fill.visible or stroke.visible):
                return None
        return res, fill, stroke, (a if layer else 1.0)

    def _layered(self, layer_opacity: float) -> bool:
        if layer_opacity < 1.0:
            self.builder.layer_begin(layer_opacity)
            return True
        return False

    def _fallback(
        self,
        n: int,
        shapes: Iterable[tuple[int, Geometry]],
        ctm: Affine,
        res: Resolved,
        fill: _Paint,
        stroke: _Paint,
    ) -> None:
        """One FillPolygons op: per item, its fill then its stroke."""
        tol = user_tolerance(ctm, self.tolerance)
        rule = _EVENODD if res.fill_rule == "evenodd" else _NONZERO
        batch = FillBatch()
        for i, geometry in shapes:
            fc = fill.color(i)
            if fc is not None:
                batch.add(fc, rule, self._fill_contours(geometry, ctm, tol))
            sc = stroke.color(i)
            if sc is not None:
                batch.add(sc, _NONZERO, self._stroke_contours(geometry, ctm, res.stroke, tol))
        self.builder.fill_polygons(batch)

    def _circles(self, node: CircleBatch, ctm: Affine, parent: Resolved, alpha: float) -> None:
        n = len(node)
        paints = self._batch_paints(node, n, parent, alpha, True)
        if paints is None:
            return
        res, fill, stroke, layer = paints
        s = similarity_scale(ctm)
        native = (
            "Circles" in self.ops and s is not None and not (stroke.visible and res.stroke.dash)
        )
        opened = self._layered(layer)
        if native and s is not None:
            ccx, ccy, cr = node.cx, node.cy, node.r
            if min(cr) == 0.0:  # SVG does not render circles with r = 0: drop them
                keep = [i for i in range(n) if cr[i] > 0.0]
                ccx, ccy, cr = ([col[i] for i in keep] for col in (ccx, ccy, cr))
                fill, stroke = fill.subset(keep), stroke.subset(keep)
            cx, cy = _columns(ctm, ccx, ccy)
            r = array.array("f", cr) if s == 1.0 else array.array("f", [v * s for v in cr])
            width = res.stroke.width * s if stroke.visible else 0.0
            if len(r):
                self.builder.circles(cx, cy, r, fill.column(), stroke.column(), width)
        else:
            ccx, ccy, cr = node.cx, node.cy, node.r

            def circle(x: float, y: float, r: float) -> Geometry:
                return lambda t, stroke: [
                    ellipse(x, y, r, r, t * CIRCLE_FALLBACK_TOLERANCE, stroke=stroke)
                ]

            shapes = ((i, circle(ccx[i], ccy[i], cr[i])) for i in range(n) if cr[i] > 0.0)
            self._fallback(n, shapes, ctm, res, fill, stroke)
        if opened:
            self.builder.layer_end()

    def _lines(self, node: LineBatch, ctm: Affine, parent: Resolved, alpha: float) -> None:
        n = len(node)
        paints = self._batch_paints(node, n, parent, alpha, False)
        if paints is None:
            return
        res, fill, stroke, layer = paints
        s = similarity_scale(ctm)
        native = "Lines" in self.ops and s is not None and not res.stroke.dash
        opened = self._layered(layer)
        if native and s is not None:
            x1, y1 = _columns(ctm, node.x1, node.y1)
            x2, y2 = _columns(ctm, node.x2, node.y2)
            h = math.hypot(ctm.a, ctm.b)
            self.builder.lines(
                x1,
                y1,
                x2,
                y2,
                stroke.column(),
                res.stroke.width * s,
                res.stroke.cap.value,
                ctm.a / h,
                ctm.b / h,
            )
        else:
            a1, b1, a2, b2 = node.x1, node.y1, node.x2, node.y2
            shapes = ((i, _fixed([Subpath([a1[i], b1[i], a2[i], b2[i]], False)])) for i in range(n))
            self._fallback(n, shapes, ctm, res, fill, stroke)
        if opened:
            self.builder.layer_end()

    def _rects(self, node: RectBatch, ctm: Affine, parent: Resolved, alpha: float) -> None:
        n = len(node)
        paints = self._batch_paints(node, n, parent, alpha, True)
        if paints is None:
            return
        res, fill, stroke, layer = paints
        g = res.stroke
        stroke_ok = not stroke.visible or (
            not g.dash and g.join is LineJoin.MITER and g.miter_limit >= _SQRT2
        )
        native = "Rects" in self.ops and axis_aligned(ctm) and stroke_ok
        opened = self._layered(layer)
        if native:
            xs, ys, ws, hs = node.x, node.y, node.w, node.h
            if min(ws) == 0.0 or min(hs) == 0.0:  # SVG does not render these: drop them
                keep = [i for i in range(n) if ws[i] > 0.0 and hs[i] > 0.0]
                xs, ys, ws, hs = ([col[i] for i in keep] for col in (xs, ys, ws, hs))
                fill, stroke = fill.subset(keep), stroke.subset(keep)
            x0, y0 = _columns(ctm, xs, ys)
            x1, y1 = _columns(
                ctm,
                list(map(operator.add, xs, ws, strict=True)),
                list(map(operator.add, ys, hs, strict=True)),
            )
            # min(a, b) and abs(b - a) per item. Scaling by a positive factor
            # and rounding to float32 are monotone, so with ctm.a, ctm.d > 0
            # (w, h >= 0) x1 >= x0 and y1 >= y0: the same values, cheaper.
            if ctm.a > 0.0 and ctm.d > 0.0 and ctm.b == 0.0 and ctm.c == 0.0:
                rx, ry = x0, y0
                rw = array.array("f", map(operator.sub, x1, x0, strict=True))
                rh = array.array("f", map(operator.sub, y1, y0, strict=True))
            else:
                rx = array.array("f", map(min, x0, x1, strict=True))
                ry = array.array("f", map(min, y0, y1, strict=True))
                rw = array.array("f", map(abs, map(operator.sub, x1, x0, strict=True)))
                rh = array.array("f", map(abs, map(operator.sub, y1, y0, strict=True)))
            wx = g.width * (abs(ctm.a) + abs(ctm.c)) if stroke.visible else 0.0
            wy = g.width * (abs(ctm.b) + abs(ctm.d)) if stroke.visible else 0.0
            if len(rx):
                self.builder.rects(rx, ry, rw, rh, fill.column(), stroke.column(), wx, wy)
        else:
            xs, ys, ws, hs = node.x, node.y, node.w, node.h
            shapes = (
                (i, _fixed([rect(xs[i], ys[i], ws[i], hs[i], 0.0, 0.0, 1.0)]))
                for i in range(n)
                if ws[i] > 0.0 and hs[i] > 0.0
            )
            self._fallback(n, shapes, ctm, res, fill, stroke)
        if opened:
            self.builder.layer_end()

    def _polylines(self, node: PolylineBatch, ctm: Affine, parent: Resolved, alpha: float) -> None:
        n = len(node)
        paints = self._batch_paints(node, n, parent, alpha, True)
        if paints is None:
            return
        res, fill, stroke, layer = paints
        s = similarity_scale(ctm)
        g = res.stroke
        native = "Polylines" in self.ops and s is not None and not fill.visible and not g.dash
        opened = self._layered(layer)
        if native and s is not None:
            px, py, pcounts = node.x, node.y, node.counts
            if stroke.visible and max(pcounts) >= MIN_VERTICES:
                simp = stroke_simplifier(g, user_tolerance(ctm, self.tolerance) / 2.0)
                if simp is not None:
                    px, py, pcounts = _simplify_polylines(px, py, pcounts, simp)
            dx, dy = _columns(ctm, px, py)
            xy = array.array("f", bytes(8 * len(dx)))
            xy[0::2] = dx
            xy[1::2] = dy
            try:
                counts = array.array("I", pcounts)
            except OverflowError:
                raise DisplayListError("a polyline has more than 2^32 - 1 vertices") from None
            h = math.hypot(ctm.a, ctm.b)
            self.builder.polylines(
                counts,
                xy,
                stroke.column(),
                g.width * s,
                g.cap.value,
                g.join.value,
                g.miter_limit,
                ctm.a / h,
                ctm.b / h,
            )
        else:
            xs, ys, counts = node.x, node.y, node.counts

            def shapes() -> Iterable[tuple[int, Geometry]]:
                start = 0
                for i in range(n):
                    k = counts[i]
                    if k >= 2:
                        pts = [0.0] * (2 * k)
                        pts[0::2] = xs[start : start + k]
                        pts[1::2] = ys[start : start + k]
                        yield i, _Straight([Subpath(pts, False)])
                    start += k

            self._fallback(n, shapes(), ctm, res, fill, stroke)
        if opened:
            self.builder.layer_end()


def _compose(ctm: Affine, t: Affine) -> Affine:
    """``ctm @ t``; a product that overflows is a DisplayListError, not a model error."""
    try:
        return ctm @ t
    except ValidationError:
        raise DisplayListError(
            "the combined transform overflows float64 (nested transforms scale too much)"
        ) from None


def _fixed(subs: list[Subpath]) -> Geometry:
    """Geometry without curves: the same subpaths at any tolerance."""
    return lambda _tol, _stroke: subs


class _Straight:
    """Straight-segment geometry (polylines, polygons, paths without curves).

    Like ``_fixed``, the same subpaths at any tolerance; lowering simplifies
    them (``simplify``), since they have no flattening error. Rects and
    lines are not marked: they have no vertices to drop.
    """

    __slots__ = ("subs",)

    def __init__(self, subs: list[Subpath]) -> None:
        self.subs = subs

    def __call__(self, tol: float, stroke: bool, /) -> list[Subpath]:
        return self.subs


class _StraightPath(_Straight):
    """A path with only straight commands, flattened on first use."""

    __slots__ = ("commands", "coords")

    def __init__(self, commands: str, coords: Sequence[float]) -> None:
        super().__init__([])
        self.commands = commands
        self.coords = coords

    def __call__(self, tol: float, stroke: bool, /) -> list[Subpath]:
        if not self.subs:
            self.subs = flatten_path(self.commands, self.coords, tol)
        return self.subs


_STRAIGHT_COMMANDS = frozenset("MLHVZ")


def _simplify_polylines(
    xs: Sequence[float], ys: Sequence[float], counts: Sequence[int], simp: Simplifier
) -> tuple[Sequence[float], Sequence[float], Sequence[int]]:
    """Simplify the long polylines of a batch (columns in user space).

    Returns the inputs themselves when nothing changed. Every polyline keeps
    its place (and at least two vertices if it had two), so per-item colors
    stay aligned.
    """
    out_x: list[float] = []
    out_y: list[float] = []
    out_counts: list[int] | None = None  # set once a polyline changed
    done = 0  # vertices of xs / ys already copied to out_x / out_y
    start = 0
    for i, k in enumerate(counts):
        if k >= MIN_VERTICES and not sparse(xs[start : start + k], ys[start : start + k], simp):
            res = simplify_xy_columns(
                list(xs[start : start + k]), list(ys[start : start + k]), False, simp
            )
            if res is not None:
                if out_counts is None:
                    out_counts = list(counts[:i])
                qx, qy = res
                out_x += xs[done:start]
                out_y += ys[done:start]
                out_x += qx
                out_y += qy
                out_counts.append(len(qx))
                start += k
                done = start
                continue
        if out_counts is not None:
            out_counts.append(k)
        start += k
    if out_counts is None:
        return xs, ys, counts
    out_x += xs[done:]
    out_y += ys[done:]
    return out_x, out_y, out_counts


def _shape_geometry(node: Node) -> tuple[Geometry | None, bool]:
    """The geometry of a single shape (None if it draws nothing) and whether its fill has area."""
    match node:
        case Rect():
            if node.w == 0.0 or node.h == 0.0:
                return None, True
            x, y, w, h, rx, ry = node.x, node.y, node.w, node.h, node.rx, node.ry
            return (lambda t, _: [rect(x, y, w, h, rx, ry, t)]), True
        case Circle():
            if node.r == 0.0:
                return None, True
            cx, cy, r = node.cx, node.cy, node.r
            return (lambda t, stroke: [ellipse(cx, cy, r, r, t, stroke=stroke)]), True
        case Ellipse():
            if node.rx == 0.0 or node.ry == 0.0:
                return None, True
            cx, cy, rx, ry = node.cx, node.cy, node.rx, node.ry
            return (lambda t, stroke: [ellipse(cx, cy, rx, ry, t, stroke=stroke)]), True
        case Line():
            return _fixed([Subpath([node.x1, node.y1, node.x2, node.y2], False)]), False
        case Polyline() | Polygon():
            if len(node.points) < 2:
                return None, True
            xy = [v for p in node.points for v in (p.x, p.y)]
            return _Straight([Subpath(xy, isinstance(node, Polygon))]), True
        case PathShape():
            if len(node.path) == 0:
                return None, True
            commands, coords = node.path.commands, node.path.coords
            if _STRAIGHT_COMMANDS.issuperset(commands):
                return _StraightPath(commands, coords), True
            return (lambda t, _: flatten_path(commands, coords, t)), True
        case _:  # pragma: no cover - every node type is handled by the caller
            raise TypeError(f"cannot lower {type(node).__name__}")
