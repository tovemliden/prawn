"""Glyph plans: filled glyph outlines flattened once per glyph, size and tolerance.

Lowering a label used to place every glyph outline in user space
(``Font.text_path``), build a validated ``Path`` and flatten it. The output
must stay bit for bit the same, so a plan does not cache *coordinates*
(translating cached vertices would round differently); it caches every
*decision* that flattening makes, which depends only on the glyph, the
scale ``s = size / units_per_em`` and the user-space tolerance:

* the vertex structure: which control points are output, in which order,
  and which contours ``FillBatch`` keeps (at least 3 vertices) or closes by
  dropping a repeated last vertex;
* for each Bézier, the segment count ``n`` and the interpolation weights of
  its interior points, exactly as ``flatten_quad`` / ``flatten_cubic``
  compute them.

Per placed glyph only the float arithmetic of the old route remains, in the
same order: ``ox + v * s`` and ``oy - v * s`` for the control points (``v *
s`` is precomputed, the same product), ``a * x0 + b * x1 + c * x2`` for the
interior points, then the device transform of ``lowering._device``. Those are
list comprehensions and ``operator.itemgetter`` calls instead of a Python
loop per segment.

Exactness of the decisions. ``flatten_path`` computes ``n`` from the placed
coordinates, so it can differ from the plan's ``n`` (computed in font units
times ``s``) when the curve's flatness lies within rounding error of a
boundary ``n^2``, and two different font points can round to the same placed
point (changing the closing-vertex rule) far from the origin. A plan
therefore records its *slack*: the smallest distance from any of its
decisions to such a boundary. The placed coordinates differ from the exact
values by at most a few ulps of ``M``, the largest coordinate magnitude of
the placed glyph, so a plan is used only where ``(M + scale) * 2^-46``, well
above that error, is below the slack (``reach``); elsewhere, and for glyphs
too large to plan, the glyph goes the old way (``flatten_path`` on its
placed outline). Round sizes do put curves exactly on a boundary, where the
old route's ``n`` really does depend on the label's position; those glyphs
always take the old way.
"""

import math
import operator
from collections.abc import Callable, Sequence
from typing import NamedTuple

from prawn.font._outline import Outline
from prawn.geometry import Affine
from prawn.lower.budget import charge
from prawn.lower.flatten import MAX_CURVE_SEGMENTS, flatten_path

__all__ = ["GlyphPlan", "charge_plan", "compile_plan", "emit", "exact_glyph", "plain_identity"]

MAX_PLAN_VERTICES = 4096
"""Glyphs that flatten to more vertices than this are not planned (old route)."""

_ERROR = 2.0**-46
"""Relative bound used for the rounding error of placed coordinates (see module doc)."""


class GlyphPlan(NamedTuple):
    """How one glyph at one scale and tolerance flattens (see the module doc)."""

    sx: tuple[float, ...]  # v * s of each control point's x
    sy: tuple[float, ...]  # v * s of each control point's y (placed y = oy - v * s)
    quads: tuple[tuple[float, float, float, int, int, int], ...]  # interior points
    cubics: tuple[tuple[float, float, float, float, int, int, int, int], ...]
    get: Callable[[Sequence[float]], tuple[float, ...]] | None  # interleaved output
    counts: tuple[int, ...]  # vertices per kept contour
    charge: int  # vertex budget that flattening charges (curve segments)
    reach: float  # the plan holds while max(|ox|, |oy|) < reach
    radius: float  # max |v * s|: placed coordinates lie within radius of (ox, oy)


def _boundary_margin(dd: float, unit: float) -> tuple[int, float, float]:
    """Segments for flatness ``dd`` where ``n = ceil(sqrt(dd / unit))``.

    Returns ``(n, margin, upper)``: the distance from ``dd`` to the nearest
    value where ``n`` changes, and the upper boundary ``unit * n^2``.
    """
    n = max(1, math.ceil(math.sqrt(dd / unit)))
    upper = unit * n * n
    margin = upper - dd
    if n > 1:
        margin = min(margin, dd - unit * (n - 1) * (n - 1))
    return n, margin, upper


def compile_plan(outline: Outline, s: float, tol: float) -> GlyphPlan | None:
    """The plan of a glyph outline (``M L Q C Z``, font units, y up), or None.

    None means: flatten this glyph the old way (too many vertices, or a
    curve near the segment cap). Mirrors ``flatten_path`` for these
    commands, plus ``FillBatch.add``'s rule that contours with fewer than 3
    vertices are dropped.
    """
    if not outline:
        return GlyphPlan((), (), (), (), None, (), 0, math.inf, 0.0)
    if outline[0][0] != "M":  # pragma: no cover - glyph outlines always start with M
        return None
    px: list[float] = []
    py: list[float] = []
    interiors: list[tuple[float, ...]] = []  # (weights..., control indices...)
    subpaths: list[list[int]] = []  # point ids; interior k has id -1 - k
    slack = math.inf
    scale = 0.0
    budget = 0
    vertices = 0
    quad_unit = 4.0 * tol
    cubic_unit = tol / 0.75

    def point(x: float, y: float) -> int:
        px.append(x)
        py.append(y)
        return len(px) - 1

    def coords(i: int) -> tuple[float, float]:
        return px[i], py[i]

    entries: list[int] = []
    drawn = False
    closed_pending = False
    start = cur = 0

    def finish(closed: bool) -> None:
        nonlocal entries, drawn, slack
        if drawn:
            if closed and len(entries) >= 2:
                last, first = entries[-1], entries[0]
                (lx, ly), (fx, fy) = coords(last), coords(first)
                if lx == fx and ly == fy:
                    del entries[-1]
                else:  # placed, they must stay distinct
                    slack = min(slack, max(abs(lx - fx), abs(ly - fy)) * s)
            subpaths.append(entries)
        entries = []
        drawn = False

    for seg in outline:
        cmd = seg[0]
        if cmd == "M":
            finish(False)
            cur = start = point(seg[1], seg[2])
            entries = [cur]
            closed_pending = False
            continue
        if cmd == "Z":
            if closed_pending:
                continue
            drawn = True
            finish(True)
            cur = start
            closed_pending = True
            continue
        if closed_pending:
            entries = [start]
            closed_pending = False
        drawn = True
        if cmd == "L":
            cur = point(seg[1], seg[2])
            entries.append(cur)
            continue
        x0, y0 = coords(cur)
        if cmd == "Q":
            _, x1, y1, x2, y2 = seg
            dd = math.hypot(x0 - 2 * x1 + x2, y0 - 2 * y1 + y2) * s
            if not dd / quad_unit < (MAX_CURVE_SEGMENTS / 4) ** 2:
                return None
            n, margin, upper = _boundary_margin(dd, quad_unit)
            i0, i1, i2 = cur, point(x1, y1), point(x2, y2)
            for i in range(1, n):
                t = i / n
                mt = 1.0 - t
                interiors.append((mt * mt, 2.0 * mt * t, t * t, i0, i1, i2))
                entries.append(-len(interiors))
            cur = i2
        elif cmd == "C":
            _, x1, y1, x2, y2, x3, y3 = seg
            dd = (
                max(
                    math.hypot(x0 - 2 * x1 + x2, y0 - 2 * y1 + y2),
                    math.hypot(x1 - 2 * x2 + x3, y1 - 2 * y2 + y3),
                )
                * s
            )
            if not dd / cubic_unit < (MAX_CURVE_SEGMENTS / 4) ** 2:
                return None
            n, margin, upper = _boundary_margin(dd, cubic_unit)
            i0, i1, i2, i3 = cur, point(x1, y1), point(x2, y2), point(x3, y3)
            for i in range(1, n):
                t = i / n
                mt = 1.0 - t
                w = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t)
                interiors.append((*w, i0, i1, i2, i3))
                entries.append(-len(interiors))
            cur = i3
        else:  # pragma: no cover - glyph outlines use M L Q C Z only
            return None
        entries.append(cur)
        budget += n
        vertices += n
        slack = min(slack, margin)
        scale = max(scale, upper)
        if vertices > MAX_PLAN_VERTICES:
            return None
    if not closed_pending:
        finish(False)

    # Only the points that kept contours output, or that their interior
    # points read, are placed: control points first, then the interior
    # points, quadratic ones first.
    kept = [sub for sub in subpaths if len(sub) >= 3]  # FillBatch drops the others
    used = sorted({-1 - i for sub in kept for i in sub if i < 0})
    sources = {i for sub in kept for i in sub if i >= 0}
    for k in used:
        w = interiors[k]
        sources.update(int(v) for v in w[len(w) // 2 :])
    controls = sorted(sources)
    index = {i: n for n, i in enumerate(controls)}
    quads: list[tuple[float, float, float, int, int, int]] = []
    cubics: list[tuple[float, float, float, float, int, int, int, int]] = []
    for k in used:
        w = interiors[k]
        if len(w) == 6:
            a, b, c, i0, i1, i2 = w
            quads.append((a, b, c, index[int(i0)], index[int(i1)], index[int(i2)]))
        else:
            a, b, c, d, i0, i1, i2, i3 = w
            ids = (index[int(i0)], index[int(i1)], index[int(i2)], index[int(i3)])
            cubics.append((a, b, c, d, *ids))
    nq = 0
    nk = 0
    for k in used:
        if len(interiors[k]) == 6:
            index[-1 - k] = len(controls) + nq
            nq += 1
        else:
            index[-1 - k] = len(controls) + len(quads) + nk
            nk += 1
    total = len(controls) + len(used)  # x of point i at i, its y at total + i
    flat: list[int] = []
    counts: list[int] = []
    for sub in kept:
        counts.append(len(sub))
        for i in sub:
            j = index[i]
            flat.append(j)
            flat.append(total + j)
    # Every point counts for the bounds: the old route places all of them.
    radius = max((abs(v * s) for v in px + py), default=0.0)
    reach = slack / _ERROR - scale - radius if slack < math.inf else math.inf
    sx = tuple(px[i] * s for i in controls)
    sy = tuple(py[i] * s for i in controls)
    return GlyphPlan(
        sx,
        sy,
        tuple(quads),
        tuple(cubics),
        operator.itemgetter(*flat) if flat else None,
        tuple(counts),
        budget,
        reach,
        radius,
    )


def plain_identity(m: Affine) -> bool:
    """True for the identity with +0.0 zeros: ``_device`` then only turns -0.0 into 0.0."""
    return (
        m.a == 1.0
        and m.d == 1.0
        and all(v == 0.0 and math.copysign(1.0, v) > 0.0 for v in (m.b, m.c, m.e, m.f))
    )


def emit(plan: GlyphPlan, ox: float, oy: float, m: Affine | None, xy: list[float]) -> None:
    """Append the device vertices of ``plan`` placed at (ox, oy) to ``xy``.

    ``m`` is the transform, or None for a plain identity (see
    ``plain_identity``). The caller checks ``plan.reach``, charges
    ``plan.charge`` and records ``plan.counts``.
    """
    get = plan.get
    if get is None:
        return
    quads, cubics = plan.quads, plan.cubics
    # Interior points read only control points, so each comprehension is
    # evaluated before its list is extended.
    if m is None:
        # _device under the identity is x + 0.0 (only -0.0 changes); a sum
        # ox + w is -0.0 only when ox is a zero, oy - w only when oy is.
        if ox == 0.0 or oy == 0.0:
            mx = [ox + w + 0.0 for w in plan.sx]
            my = [oy - w + 0.0 for w in plan.sy]
        else:
            mx = [ox + w for w in plan.sx]
            my = [oy - w for w in plan.sy]
        if quads:
            mx += [a * mx[i] + b * mx[j] + c * mx[k] + 0.0 for a, b, c, i, j, k in quads]
            my += [a * my[i] + b * my[j] + c * my[k] + 0.0 for a, b, c, i, j, k in quads]
        if cubics:
            mx += [
                a * mx[i] + b * mx[j] + c * mx[k] + d * mx[h] + 0.0
                for a, b, c, d, i, j, k, h in cubics
            ]
            my += [
                a * my[i] + b * my[j] + c * my[k] + d * my[h] + 0.0
                for a, b, c, d, i, j, k, h in cubics
            ]
        mx += my
        xy += get(mx)
        return
    mx = [ox + w for w in plan.sx]
    my = [oy - w for w in plan.sy]
    if quads:
        mx += [a * mx[i] + b * mx[j] + c * mx[k] for a, b, c, i, j, k in quads]
        my += [a * my[i] + b * my[j] + c * my[k] for a, b, c, i, j, k in quads]
    if cubics:
        mx += [a * mx[i] + b * mx[j] + c * mx[k] + d * mx[h] for a, b, c, d, i, j, k, h in cubics]
        my += [a * my[i] + b * my[j] + c * my[k] + d * my[h] for a, b, c, d, i, j, k, h in cubics]
    ma, mb, mc, md, me, mf = m.a, m.b, m.c, m.d, m.e, m.f
    dx = [ma * x + mc * y + me for x, y in zip(mx, my, strict=True)]
    dx += [mb * x + md * y + mf for x, y in zip(mx, my, strict=True)]
    xy += get(dx)


def exact_glyph(
    outline: Outline,
    s: float,
    ox: float,
    oy: float,
    m: Affine,
    tol: float,
    counts: list[int],
    xy: list[float],
) -> None:
    """The old route for one placed glyph: place, ``flatten_path``, transform.

    Flattening a label's outline glyph by glyph gives the same subpaths as
    flattening it whole, since every glyph outline starts with ``M``.
    """
    if not outline:
        return
    commands: list[str] = []
    placed: list[float] = []
    for seg in outline:
        commands.append(seg[0])
        coords = seg[1:]
        placed += [ox + v * s if k % 2 == 0 else oy - v * s for k, v in enumerate(coords)]
    a, b, c, d, e, f = m.a, m.b, m.c, m.d, m.e, m.f
    for sub in flatten_path("".join(commands), placed, tol):
        pts = sub.xy
        if len(pts) < 6:
            continue
        out = [0.0] * len(pts)
        for i in range(0, len(pts), 2):
            x, y = pts[i], pts[i + 1]
            out[i] = a * x + c * y + e
            out[i + 1] = b * x + d * y + f
        counts.append(len(pts) // 2)
        xy += out


def charge_plan(plan: GlyphPlan) -> None:
    """Charge the plan's curve segments to the lowering budget, as flattening would."""
    if plan.charge:
        charge(plan.charge)
