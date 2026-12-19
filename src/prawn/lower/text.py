"""Text lowering (DESIGN.md 4.6, pipeline step 3).

Text never reaches a backend as text. For each label the font is resolved
from ``font_family`` through the ``prawn.font`` registry (an unknown family
raises ``prawn.font.FontError``), the string is shaped, placed by its
``anchor`` and ``baseline`` and its glyph outlines are painted exactly as a
``<path>`` holding ``Font.text_path`` of the label, with the node's style,
would be (``Lowerer.paint_path``): fill, stroke, opacity folding and layers
follow the same rules, and the result is ``FillPolygons``.

A ``TextBatch`` behaves like a group of such paths: its opacity applies to
the batch as a whole (a layer when more than one label draws something; all
labels go into one ``FillPolygons`` op), and per-item ``fill_colors`` /
``stroke_colors`` replace the fill and stroke paint of each label, with the
stroke geometry resolved from the batch's style.

Filled text without a visible stroke (the common case: labels) takes a fast
route with the same output, bit for bit: shaped strings come from the
font's cache (``Font._run``), and each glyph is flattened from a *plan*
(``prawn.lower.glyphs``) made once per glyph, scale and tolerance, with no
``Path`` built and no per-segment Python loop. Plans and label layouts are
cached per ``lower()`` call (``TextCache``, owned by the ``Lowerer``), so
they need no locking and are freed with the call; both caches are bounded.
Stroked text goes the general way (``text_path`` and ``paint_path``).

Like the old route, a batch shapes, checks and places every label first
(missing-glyph warnings, ``max_path_segments``, finite coordinates) and
flattens afterwards, so errors come in the same order.
"""

import array
import math
from dataclasses import replace
from functools import partial
from operator import add
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from prawn.color import Color
from prawn.errors import ValidationError
from prawn.font import Font
from prawn.font import get as get_font
from prawn.font._font import Run
from prawn.font._outline import Outline
from prawn.geometry import Affine
from prawn.limits import Limits
from prawn.lower.budget import charge
from prawn.lower.displaylist import FillBatch, PaintColumn
from prawn.lower.flatten import flatten_path
from prawn.lower.glyphmasks import MASK_POSITION_LIMIT, Face, polygons
from prawn.lower.glyphs import (
    GlyphPlan,
    charge_plan,
    compile_plan,
    emit,
    exact_glyph,
    plain_identity,
)
from prawn.lower.memo import TEXT
from prawn.lower.resolve import Resolved, resolve, scale_alpha, user_tolerance
from prawn.model.batches import TextBatch
from prawn.model.nodes import Text
from prawn.model.path import Path
from prawn.model.style import Style, TextAnchor, TextBaseline

if TYPE_CHECKING:
    from prawn.lower.lowering import Lowerer

__all__ = ["TextCache", "lower_text"]

_PLAIN = Style()  # every property inherited, opacity 1
_NONZERO = 0
_EVENODD = 1

_MAX_PLANS = 1 << 16  # glyphs (plans, or refusals) cached per lower() call
_MAX_PLAN_VALUES = 1 << 22  # coordinates and indices held by those plans
_MAX_LAYOUTS = 1 << 16  # label layouts cached per lower() call
_FINITE = 2.0**1000  # placements below this magnitude cannot overflow


type _Glyph = tuple[GlyphPlan | None, Outline, float]


class _Layout(NamedTuple):
    """A shaped string at one scale and tolerance: its glyphs' plans and offsets."""

    plans: tuple[GlyphPlan | None, ...]
    outlines: tuple[Outline, ...]
    ps: tuple[float, ...]  # pen + x offset, times s
    dys: tuple[float, ...]  # y offset, times s
    segments: int  # outline segments in total (0: the label draws nothing)
    radius: float  # every placed coordinate is within this of the pen origin
    reach: float  # all plans hold while max(|x0|, |y0|) < reach (-inf: not all planned)
    charge: int
    counts: tuple[int, ...]  # vertices per contour of all planned glyphs


class TextCache:
    """Glyph plans and label layouts of one ``lower()`` call (no locking needed)."""

    __slots__ = ("glyphs", "layouts", "outlines", "plan_values", "runs")

    def __init__(self) -> None:
        # (plan or None, outline, radius) per glyph, scale and tolerance
        self.glyphs: dict[tuple[Font, int, float, float], _Glyph] = {}
        self.plan_values = 0
        self.layouts: dict[tuple[Font, str, float, float], _Layout] = {}
        # (outline segments, largest coordinate magnitude in font units) per string
        self.runs: dict[tuple[Font, str], tuple[int, float]] = {}
        # the same per glyph: segments, largest coordinate magnitude
        self.outlines: dict[Font, tuple[dict[int, int], dict[int, float]]] = {}

    def run_info(self, font: Font, content: str, run: Run, limit: int) -> tuple[int, float]:
        """Outline segments of a shaped string, checked against ``limit``
        (``max_path_segments``) as ``text_path`` checks them, and a bound on
        its coordinates in font units (relative to the pen origin).
        """
        info = self.runs.get((font, content))
        if info is None:
            info = self._run_info(font, content, run)
            if len(self.runs) < _MAX_LAYOUTS:
                self.runs[(font, content)] = info
        if info[0] > limit:
            raise ValidationError(
                f"text outlines have more than max_path_segments={limit} segments", "text"
            )
        return info

    def _run_info(self, font: Font, content: str, run: Run) -> tuple[int, float]:
        # also kept across calls (memo.TEXT): it depends on the font and string alone
        key = ("run info", font, content)
        info = TEXT.get(key)
        if info is None:
            per = self.outlines.get(font)
            if per is None:
                per = self.outlines[font] = ({}, {})
            sizes, radii = per
            glyphs = run.glyphs
            for g in glyphs:
                if g not in sizes:
                    outline = font._outline(g)
                    sizes[g] = len(outline)
                    radii[g] = max((abs(v) for seg in outline for v in seg[1:]), default=0.0)
            extent = max(map(radii.__getitem__, glyphs), default=0.0)
            extent += max(map(abs, run.offsets), default=0.0)
            extent += max(map(abs, run.rises), default=0.0)
            info = (sum(map(sizes.__getitem__, glyphs)), extent)
            TEXT.put(key, info, 200 + len(content))
        return cast(tuple[int, float], info)

    def _glyph(self, font: Font, gid: int, s: float, tol: float) -> _Glyph:
        outline = font._outline(gid)
        plan = None
        if len(self.glyphs) < _MAX_PLANS and self.plan_values < _MAX_PLAN_VALUES:
            plan = compile_plan(outline, s, tol)
        if plan is not None:
            self.plan_values += 3 * len(plan.sx) + 4 * sum(plan.counts)
            radius = plan.radius
        else:  # the old route; over the cache budget, such glyphs are not cached
            radius = max((abs(v) for seg in outline for v in seg[1:]), default=0.0) * s
        glyph = (plan, outline, radius)
        if len(self.glyphs) < _MAX_PLANS:
            self.glyphs[(font, gid, s, tol)] = glyph
        return glyph

    def layout(self, font: Font, content: str, run: Run, s: float, tol: float) -> _Layout:
        key = (font, content, s, tol)
        lay = self.layouts.get(key)
        if lay is not None:
            return lay
        # Outlines in order, with the segment check of ``Font._place``.
        limit = Limits.current().max_path_segments
        glyphs = self.glyphs
        plans: list[GlyphPlan | None] = []
        outlines: list[Outline] = []
        ps: list[float] = []
        dys: list[float] = []
        counts: list[int] = []
        total = budget = 0
        radius = 0.0
        reach = math.inf
        for g, offset, rise in zip(run.glyphs, run.offsets, run.rises, strict=True):
            glyph = glyphs.get((font, g, s, tol))
            if glyph is None:
                glyph = self._glyph(font, g, s, tol)
            plan, outline, r = glyph
            total += len(outline)
            if total > limit:
                raise ValidationError(
                    f"text outlines have more than max_path_segments={limit} segments", "text"
                )
            p = offset * s
            q = rise * s
            shift = max(abs(p), abs(q))
            radius = max(radius, shift + r)
            if plan is None:
                reach = -math.inf
            elif plan.charge or plan.get is not None:
                reach = min(reach, plan.reach - shift)
                budget += plan.charge
                counts += plan.counts
            plans.append(plan)
            outlines.append(outline)
            ps.append(p)
            dys.append(q)
        lay = _Layout(
            tuple(plans),
            tuple(outlines),
            tuple(ps),
            tuple(dys),
            total,
            radius,
            reach,
            budget,
            tuple(counts),
        )
        if len(self.layouts) < _MAX_LAYOUTS:
            self.layouts[key] = lay
        return lay


class _Placer:
    """Shapes, checks and places labels of one font under one transform."""

    __slots__ = ("cache", "ctm", "font", "m", "tol")

    def __init__(self, lowerer: Lowerer, font: Font, ctm: Affine) -> None:
        self.cache: TextCache = lowerer.text_cache
        self.font = font
        self.ctm = ctm
        self.m = None if plain_identity(ctm) else ctm
        self.tol = user_tolerance(ctm, lowerer.tolerance)

    def place(
        self,
        content: str,
        size: float,
        x: float,
        y: float,
        anchor: TextAnchor,
        baseline: TextBaseline,
    ) -> tuple[_Layout | Path, float, float, float] | None:
        """Shape and place one label, as ``text_path`` would, raising what it raises.

        Returns None when the label has no outline segments, else the
        layout (or, near the float range, the validated ``Path``), the
        scale and the pen origin.
        """
        font = self.font
        run = font._run(content, True, True, 3)
        s, x0, y0 = font._origin(run, size, x, y, anchor, baseline)
        lay = self.cache.layout(font, content, run, s, self.tol)
        if not lay.segments:
            return None
        if not max(abs(x0), abs(y0)) + lay.radius < _FINITE:  # also NaN
            return font._place(run, s, x0, y0), s, x0, y0  # validates like text_path
        return lay, s, x0, y0

    def contours(
        self, lay: _Layout | Path, s: float, x0: float, y0: float
    ) -> tuple[list[int] | tuple[int, ...], list[float]]:
        """The device contours of a placed label: vertex counts and flat xy."""
        xy: list[float] = []
        m = self.m
        if isinstance(lay, Path):
            return self._path_contours(lay, xy)
        if max(abs(x0), abs(y0)) < lay.reach:  # every glyph planned and its plan holds
            if lay.charge:
                charge(lay.charge)
            for plan, p, q in zip(lay.plans, lay.ps, lay.dys, strict=True):
                if plan is not None:  # always, here
                    emit(plan, x0 + p, y0 - q, m, xy)
            return lay.counts, xy
        counts: list[int] = []
        for plan, outline, p, q in zip(lay.plans, lay.outlines, lay.ps, lay.dys, strict=True):
            ox = x0 + p
            oy = y0 - q
            if plan is not None and max(abs(ox), abs(oy)) < plan.reach:
                charge_plan(plan)
                emit(plan, ox, oy, m, xy)
                counts += plan.counts
            else:
                exact_glyph(outline, s, ox, oy, self.ctm, self.tol, counts, xy)
        return counts, xy

    def _path_contours(self, path: Path, xy: list[float]) -> tuple[list[int], list[float]]:
        c = self.ctm
        counts: list[int] = []
        for sub in flatten_path(path.commands, path.coords, self.tol):
            pts = sub.xy
            if len(pts) < 6:
                continue
            for i in range(0, len(pts), 2):
                x, y = pts[i], pts[i + 1]
                xy.append(c.a * x + c.c * y + c.e)
                xy.append(c.b * x + c.d * y + c.f)
            counts.append(len(pts) // 2)
        return counts, xy


def lower_text(
    lowerer: Lowerer, node: Text | TextBatch, ctm: Affine, parent: Resolved, alpha: float
) -> None:
    """Lower a ``Text`` or ``TextBatch`` node as filled and stroked glyph outlines."""
    if isinstance(node, Text):
        a = alpha * node.style.opacity
        if a <= 0.0 or not node.content or node.size == 0.0:
            return
        res = resolve(parent, node.style)
        if not _visible(res, None, None):
            return  # nothing to paint: do not even resolve the font
        font = get_font(node.font_family)
        if _stroke_visible(res, None):
            path = font.text_path(
                node.content, node.size, node.x, node.y, anchor=node.anchor, baseline=node.baseline
            )
            if path.segments:
                lowerer.paint_path(path, ctm, parent, node.style, alpha)
            return
        if lowerer.glyph_masks:
            labels = _Labels(lowerer, font, ctm, res)
            entry = labels.place(
                node.content, node.size, node.x, node.y, node.anchor, node.baseline
            )
            if entry is None or _fill_rgba(res.fill, res.fill_opacity) is None:
                return
            # fill only: the opacity folds into it (as in Lowerer._paint)
            labels.add(entry, _fill_rgba(res.fill, res.fill_opacity * a))
            labels.finish()
            return
        placer = _Placer(lowerer, font, ctm)
        placed = placer.place(node.content, node.size, node.x, node.y, node.anchor, node.baseline)
        if placed is None or _fill_rgba(res.fill, res.fill_opacity) is None:
            return
        # fill only: the opacity folds into it (as in Lowerer._paint)
        _emit_one(lowerer, placer, *placed, _fill_rgba(res.fill, res.fill_opacity * a), res)
        return
    _lower_batch(lowerer, node, ctm, parent, alpha)


type _Entry = tuple[str, Run, float, float, float, Path | None]
"""A placed label: content, shaped run, scale, pen origin, and (near the float
range only) its validated outline ``Path``."""


class _Labels:
    """The filled labels of one node, in order: glyph masks or the exact route.

    ``place`` (pass 1) shapes and checks a label as ``text_path`` would;
    ``add`` (pass 2) routes it: a label whose layout may use masks
    (``glyphmasks``) becomes glyphs of a ``Glyphs`` op, or, for a backend
    without that op, the same glyphs as one ``FillPolygons`` item; any
    other label takes the exact route (``prawn.lower.glyphs``) into a
    ``FillPolygons`` item. ``finish`` emits the ops, consecutive labels of
    one route sharing an op.
    """

    __slots__ = (
        "colors",
        "counts",
        "ctm",
        "face",
        "face_s",
        "font",
        "ids",
        "limit",
        "lowerer",
        "m",
        "native",
        "open",
        "placer",
        "rule",
        "segments",
        "tol",
        "xs",
        "ys",
    )

    def __init__(self, lowerer: Lowerer, font: Font, ctm: Affine, res: Resolved) -> None:
        self.lowerer = lowerer
        self.font = font
        self.ctm = ctm
        self.placer = _Placer(lowerer, font, ctm)
        self.rule = _EVENODD if res.fill_rule == "evenodd" else _NONZERO
        self.native = "Glyphs" in lowerer.ops
        self.m = (ctm.a, ctm.b, ctm.c, ctm.d)
        self.tol = lowerer.tolerance
        self.face_s = math.nan
        self.face: Face | None = None
        # ops in order: a FillBatch, or [first label, first glyph] of a run of
        # labels in the glyph columns below
        self.segments: list[FillBatch | list[int]] = []
        self.counts: array.array[int] = array.array("I")  # glyphs per label
        self.colors = bytearray()  # per label
        self.ids: array.array[int] = array.array("I")  # outline serial per glyph
        self.xs: list[float] = []  # mask corner per glyph, 1/16 px, before flooring
        self.ys: list[float] = []
        self.open = False  # the last segment is a run of glyph labels
        self.limit = Limits.current().max_path_segments

    def place(
        self,
        content: str,
        size: float,
        x: float,
        y: float,
        anchor: TextAnchor,
        baseline: TextBaseline,
    ) -> _Entry | None:
        """Shape, check and place one label (pass 1); None if it has no outline segments."""
        font = self.font
        run = font._run(content, True, True, 3)
        s, x0, y0 = font._origin(run, size, x, y, anchor, baseline)
        segments, extent = self.placer.cache.run_info(font, content, run, self.limit)
        if not segments:
            return None
        if not max(abs(x0), abs(y0)) + extent * abs(s) < _FINITE:  # also NaN
            return content, run, s, x0, y0, font._place(run, s, x0, y0)  # validates
        return content, run, s, x0, y0, None

    def _fill(self) -> FillBatch:
        seg = self.segments[-1] if self.segments else None
        if isinstance(seg, FillBatch):
            return seg
        batch = FillBatch()
        self.segments.append(batch)
        self.open = False
        return batch

    def add(self, entry: _Entry, rgba: bytes | None) -> None:
        """Route one placed label (pass 2), painted with ``rgba`` (None: skipped)."""
        if rgba is None:
            return
        content, run, s, x0, y0, path = entry
        if path is None:
            face = self.face
            if face is None or s != self.face_s:
                face = self.face = self.lowerer.mask_cache.face(self.font, s, self.m, self.tol)
                self.face_s = s
            lay = face.layouts.get(content)
            if lay is None:
                lay = self.lowerer.mask_cache.layout(face, content, run)
            if lay.ok:
                c = self.ctm
                ox = c.a * x0 + c.c * y0 + c.e
                oy = c.b * x0 + c.d * y0 + c.f
                r = lay.reach
                if abs(ox) + r < MASK_POSITION_LIMIT and abs(oy) + r < MASK_POSITION_LIMIT:
                    # mask corners in 1/16 px: floor(16 * origin + 0.5 + offset), floored
                    # when the op is emitted
                    shift: Any = partial(add, 16.0 * ox + 0.5)
                    xs = map(shift, lay.gx)
                    shift_y: Any = partial(add, 16.0 * oy + 0.5)
                    ys = map(shift_y, lay.gy)
                    if self.native:
                        if not self.open:
                            self.segments.append([len(self.counts), len(self.ids)])
                            self.open = True
                        self.counts.append(len(lay.ids))
                        self.colors += rgba
                        self.ids.extend(lay.ids)
                        self.xs += xs
                        self.ys += ys
                    else:
                        floor = math.floor
                        counts, xy = polygons(
                            lay.masks(face), list(map(floor, xs)), list(map(floor, ys))
                        )
                        self._fill().add_flat(rgba, self.rule, counts, xy)
                    return
        placer = self.placer
        lay_or_path = path
        if lay_or_path is None:
            lay_or_path = placer.cache.layout(self.font, content, run, s, placer.tol)
        counts, xy = placer.contours(lay_or_path, s, x0, y0)
        self._fill().add_flat(rgba, self.rule, counts, xy)

    def finish(self) -> None:
        """Emit the ops of the labels added, in order."""
        builder = self.lowerer.builder
        segments = self.segments
        for n, seg in enumerate(segments):
            if isinstance(seg, FillBatch):
                builder.fill_polygons(seg)
                continue
            lo, g0 = seg
            nxt = next((t for t in segments[n + 1 :] if isinstance(t, list)), None)
            hi, g1 = nxt if nxt is not None else (len(self.counts), len(self.ids))
            colors = bytes(self.colors[4 * lo : 4 * hi])
            paint = (
                PaintColumn.shared(colors[:4])
                if colors == colors[:4] * (hi - lo)
                else PaintColumn.per_item(colors)
            )
            builder.glyphs(
                None,
                paint,
                self.rule,
                self.counts[lo:hi],
                self.ids[g0:g1],
                array.array("i", map(math.floor, self.xs[g0:g1])),
                array.array("i", map(math.floor, self.ys[g0:g1])),
            )


def _emit_one(
    lowerer: Lowerer,
    placer: _Placer,
    lay: _Layout | Path,
    s: float,
    x0: float,
    y0: float,
    rgba: bytes | None,
    res: Resolved,
) -> None:
    """One label as one FillPolygons op (opacity already folded into ``rgba``)."""
    if rgba is None:
        return
    counts, xy = placer.contours(lay, s, x0, y0)
    batch = FillBatch()
    batch.add_flat(rgba, _EVENODD if res.fill_rule == "evenodd" else _NONZERO, counts, xy)
    lowerer.builder.fill_polygons(batch)


def _lower_batch(
    lowerer: Lowerer, node: TextBatch, ctm: Affine, parent: Resolved, alpha: float
) -> None:
    a = alpha * node.style.opacity
    if a <= 0.0 or not node.texts:
        return
    res = resolve(parent, node.style)
    fills, strokes = node.fill_colors, node.stroke_colors
    if not _visible(res, fills, strokes):
        return
    font = get_font(node.font_family)
    if _stroke_visible(res, strokes):
        _lower_stroked_batch(lowerer, node, font, ctm, res, a)
        return
    if lowerer.glyph_masks:
        _lower_masked_batch(lowerer, node, font, ctm, res, a)
        return
    placer = _Placer(lowerer, font, ctm)
    xs, ys, sizes = node.x.tolist(), node.y.tolist(), node.size.tolist()
    anchor, baseline = node.anchor, node.baseline
    # Pass 1, as text_path for every label: shape, check and place.
    index: array.array[int] = array.array("q")
    origins: array.array[float] = array.array("d")
    layouts: list[_Layout | Path] = []
    place = placer.place
    for i, content in enumerate(node.texts):
        if not content or sizes[i] == 0.0:
            continue
        placed = place(content, sizes[i], xs[i], ys[i], anchor, baseline)
        if placed is not None:
            lay, s, x0, y0 = placed
            index.append(i)
            origins.extend((s, x0, y0))
            layouts.append(lay)
    if not layouts:
        return
    rule = _EVENODD if res.fill_rule == "evenodd" else _NONZERO
    k = res.fill_opacity
    shared = _fill_rgba(res.fill, k) if fills is None else None

    def color(i: int, k: float) -> bytes | None:
        if fills is None:
            return shared if k == res.fill_opacity else _fill_rgba(res.fill, k)
        if k <= 0.0:
            return None
        r, g, b, alpha_byte = fills[4 * i : 4 * i + 4]
        rgba = bytes((r, g, b, scale_alpha(alpha_byte, k)))
        return rgba if rgba[3] else None

    # Pass 2: flatten. One label folds the batch opacity, like a one-child group.
    if len(layouts) == 1:
        i = index[0]
        if color(i, k) is not None:
            s, x0, y0 = origins
            _emit_one(lowerer, placer, layouts[0], s, x0, y0, color(i, k * a), res)
        return
    if a < 1.0:
        lowerer.builder.layer_begin(a)
    batch = FillBatch()
    contours = placer.contours
    for n, (i, lay) in enumerate(zip(index, layouts, strict=True)):
        rgba = shared if fills is None else color(i, k)
        if rgba is not None:
            counts, xy = contours(lay, origins[3 * n], origins[3 * n + 1], origins[3 * n + 2])
            batch.add_flat(rgba, rule, counts, xy)
    if len(batch):
        lowerer.builder.fill_polygons(batch)
    if a < 1.0:
        lowerer.builder.layer_end()


def _lower_masked_batch(
    lowerer: Lowerer, node: TextBatch, font: Font, ctm: Affine, res: Resolved, a: float
) -> None:
    """A filled batch through ``_Labels``: the same passes, opacity and colors as
    ``_lower_batch``."""
    fills = node.fill_colors
    labels = _Labels(lowerer, font, ctm, res)
    xs, ys, sizes = node.x.tolist(), node.y.tolist(), node.size.tolist()
    anchor, baseline = node.anchor, node.baseline
    # Pass 1, as text_path for every label: shape, check and place.
    index: list[int] = []
    entries: list[_Entry] = []
    place = labels.place
    for i, content in enumerate(node.texts):
        if not content or sizes[i] == 0.0:
            continue
        entry = place(content, sizes[i], xs[i], ys[i], anchor, baseline)
        if entry is not None:
            index.append(i)
            entries.append(entry)
    if not entries:
        return
    k = res.fill_opacity
    shared = _fill_rgba(res.fill, k) if fills is None else None

    def color(i: int, k: float) -> bytes | None:
        if fills is None:
            return shared if k == res.fill_opacity else _fill_rgba(res.fill, k)
        if k <= 0.0:
            return None
        r, g, b, alpha_byte = fills[4 * i : 4 * i + 4]
        rgba = bytes((r, g, b, scale_alpha(alpha_byte, k)))
        return rgba if rgba[3] else None

    # Pass 2: route and emit. One label folds the batch opacity, like a one-child group.
    if len(entries) == 1:
        i = index[0]
        if color(i, k) is not None:
            labels.add(entries[0], color(i, k * a))
            labels.finish()
        return
    if a < 1.0:
        lowerer.builder.layer_begin(a)
    add = labels.add
    if fills is None:
        if shared is not None:
            for entry in entries:
                add(entry, shared)
    else:
        for i, entry in zip(index, entries, strict=True):
            add(entry, color(i, k))
    labels.finish()
    if a < 1.0:
        lowerer.builder.layer_end()


def _lower_stroked_batch(
    lowerer: Lowerer, node: TextBatch, font: Font, ctm: Affine, res: Resolved, a: float
) -> None:
    """The general route: every label's ``text_path``, painted as a group of paths."""
    fills, strokes = node.fill_colors, node.stroke_colors
    xs, ys, sizes = node.x.tolist(), node.y.tolist(), node.size.tolist()
    paths: list[tuple[int, Path]] = []
    for i, content in enumerate(node.texts):
        if not content or sizes[i] == 0.0:
            continue
        path = font.text_path(
            content, sizes[i], xs[i], ys[i], anchor=node.anchor, baseline=node.baseline
        )
        if path.segments:
            paths.append((i, path))
    if not paths:
        return

    def label(i: int) -> Resolved:
        r = res
        if fills is not None:
            r = replace(r, fill=Color(*fills[4 * i : 4 * i + 4]))
        if strokes is not None:
            r = replace(r, stroke_paint=Color(*strokes[4 * i : 4 * i + 4]))
        return r

    if len(paths) == 1:  # like a single-child group: fold the opacity (or layer fill + stroke)
        i, path = paths[0]
        lowerer.paint_path(path, ctm, label(i), _PLAIN, a)
        return
    if a < 1.0:
        lowerer.builder.layer_begin(a)
    lowerer.paint_paths(((path, label(i)) for i, path in paths), ctm)
    if a < 1.0:
        lowerer.builder.layer_end()


def _fill_rgba(color: Color | None, k: float) -> bytes | None:
    """The fill as ``lowering._paint`` makes it: alpha scaled by k, None if invisible."""
    if k <= 0.0 or color is None:
        return None
    rgba = bytes((color.r, color.g, color.b, scale_alpha(color.a, k)))
    return rgba if rgba[3] else None


def _stroke_visible(res: Resolved, strokes: bytes | None) -> bool:
    """True if some label's stroke can paint (then text takes the general route)."""
    if res.stroke.width <= 0.0:
        return False
    if strokes is not None:
        return True
    return _fill_rgba(res.stroke_paint, res.stroke_opacity) is not None


def _visible(res: Resolved, fills: bytes | None, strokes: bytes | None) -> bool:
    """False if neither the fill nor the stroke can paint anything."""
    fill = (fills is not None or (res.fill is not None and res.fill.a > 0)) and (
        res.fill_opacity > 0.0
    )
    paint = res.stroke_paint
    stroke = (
        res.stroke.width > 0.0
        and res.stroke_opacity > 0.0
        and (strokes is not None or (paint is not None and paint.a > 0))
    )
    return fill or stroke
