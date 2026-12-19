"""Polyline simplification: drop vertices that do not move the outline (DESIGN.md 5, step 2).

Straight-segment geometry (polylines, polygons, ``Polylines`` batches and
paths without curves) has no flattening error, so the flattening share of
the tolerance is free. Lowering spends it here: a vertex is dropped when the
outline (a stroke's, or a fill's region boundary) moves by less than that
share. Densely sampled data (a smooth curve sampled at many points per
pixel) and runs of collinear points shrink to a few vertices per pixel or
fewer; data whose consecutive points are not near-collinear (a random walk)
keeps its vertices.

Everything is in user space with a user-space budget ``E`` (the caller
divides the device budget by the transform's largest singular value, as
for flattening), so the bound holds in device space under any transform.

**Algorithm.** One greedy pass from the first vertex: keep an anchor A and
extend the chord A -> P_j for j = A+1, A+2, ... while it stays valid, then
keep the last valid end and continue from it. Validity is an interval of
admissible chord slopes in a frame fixed at A (a "sleeve"), so each step is
O(1) (see ``_greedy``):

* every skipped point farther than ``eps`` from A must be ahead of A in the
  frame and within ``eps`` of the chord's line (measured across the frame,
  which is never less than the true distance); a candidate end must be at
  least as far from A as every skipped point. So every skipped point is
  within ``eps`` of the chord *segment*, and by continuity the chord is within
  ``eps`` of the polyline it replaces: Hausdorff distance at most ``eps``,
  also for spikes and for paths that double back (a point behind A or
  beyond the end is not within the corridor);
* for strokes with miter or bevel joins, the chord must be within angle
  ``beta`` of every original segment it replaces: such a run never turns
  back, and its joins turn by at most 2 beta;
* the scan stops ``LOOKAHEAD`` vertices after the last valid end, at a
  forced vertex and at the last vertex, so the pass is linear.

The result is a subsequence of the input that starts and ends with the
original endpoints (closed subpaths keep their first vertex and at least
two vertices) and never has more vertices. Repeated vertices are dropped.
It is deterministic and depends only on its arguments.

**Error budget** (user space, ``E`` the share given to simplification):

* fills: ``eps = E``. Moving each original point to the nearest point of its
  chord is a homotopy that moves no point by more than ``eps``, so winding
  numbers (nonzero and evenodd) change only within ``eps`` of the original
  boundary, as with flattening.
* strokes: ``eps = E / 2`` for the centerline. With round joins the stroke
  is exactly the set of points within ``w / 2`` of the centerline (also for
  tiny segments), so it moves by at most ``eps``. Miter and bevel joins
  differ from round ones by at most ``(w/2)(1/cos(phi/2) - 1)`` at a turn
  ``phi``: with ``beta = min(0.25, sqrt(E / (5.6 w)))`` the joins at dropped
  vertices (turn <= 2 beta) and at kept vertices whose chords changed (turn
  <= 4 beta) add at most ``1.4 w beta^2 <= E / 4``. A vertex that turns by
  more than 2 beta (a corner) is kept with both neighbours, so its join is
  exactly the same, whatever the miter limit. Butt and square caps cut the
  stroke off across the path's direction at an open end, so there both the
  cap and every segment piece that pokes past it turn with the chord:
  segments within ``1.25 w + E`` of an open end (the zone a cap and the
  pieces reaching it occupy) use ``beta_e = min(beta, E / (2 sqrt(2) w))``,
  which moves them by at most ``E / 4``. Total: ``E``.

The stroke bound is checked by property tests that compare the stroke
outlines (unions of pieces) before and after, for every join and cap.

Dashed strokes are not simplified: dash positions depend on arc length.
"""

import math
from collections.abc import Sequence
from itertools import compress
from operator import add, mul, sub, truediv

from prawn.lower.resolve import StrokeGeometry
from prawn.model.style import LineCap, LineJoin

__all__ = [
    "GATE_LENGTH",
    "LOOKAHEAD",
    "MIN_VERTICES",
    "Simplifier",
    "fill_simplifier",
    "simplify_xy",
    "simplify_xy_columns",
    "sparse",
    "stroke_simplifier",
]

MIN_VERTICES = 64
"""Polylines with fewer vertices are left as they are (too little to gain)."""

GATE_LENGTH = 40.0
"""A polyline whose average segment is longer than this many times the
budget ``E`` (2 px at the default tolerance) is left as it is: it has few
vertices per pixel, so dropping some saves little rendering time, and the
pass would cost more than it saves."""

LOOKAHEAD = 32
"""How many vertices past the last valid chord end one scan may look."""


class Simplifier:
    """Precomputed parameters for one kind of geometry (see the module docstring).

    ``beta`` and ``beta_end`` are the tangents of the angles, or None (no
    direction constraint); ``protect`` keeps corners (turn > 2 beta) and their
    neighbours; ``closed_fill`` treats every subpath as a closed contour.
    """

    __slots__ = (
        "beta",
        "beta_end",
        "budget",
        "closed_fill",
        "corner_cos",
        "eps",
        "protect",
        "zone",
    )

    def __init__(
        self,
        budget: float,
        eps: float,
        beta: float | None,
        beta_end: float | None,
        *,
        closed_fill: bool,
        zone: float = 0.0,
    ) -> None:
        self.budget = budget
        self.eps = eps
        self.beta = None if beta is None else math.tan(beta)
        self.beta_end = None if beta_end is None else math.tan(beta_end)
        self.protect = beta is not None
        self.corner_cos = math.cos(2.0 * beta) if beta is not None else -2.0
        self.closed_fill = closed_fill
        self.zone = zone


def fill_simplifier(budget: float) -> Simplifier | None:
    """For fills: every point of the boundary moves at most ``budget`` (user units)."""
    if not (budget > 0.0 and math.isfinite(budget)):
        return None
    return Simplifier(budget, budget, None, None, closed_fill=True)


def stroke_simplifier(g: StrokeGeometry, budget: float) -> Simplifier | None:
    """For a solid stroke: its outline moves at most ``budget``; None if not simplified."""
    w = g.width
    if g.dash or not (w > 0.0 and math.isfinite(w)) or not (budget > 0.0 and math.isfinite(budget)):
        return None
    beta = None if g.join is LineJoin.ROUND else min(0.25, math.sqrt(budget / (5.6 * w)))
    beta_end = None
    if g.cap is not LineCap.ROUND:
        beta_end = min(0.25 if beta is None else beta, budget / (2.0 * math.sqrt(2.0) * w))
    zone = 1.25 * w + budget  # a cap reaches w / sqrt(2) from its end, a segment's piece w / 2
    return Simplifier(budget, budget / 2.0, beta, beta_end, closed_fill=False, zone=zone)


def sparse(xs: Sequence[float], ys: Sequence[float], s: Simplifier) -> bool:
    """A cheap early out: True if the polyline is surely too sparse to simplify.

    The chords between every 4th vertex are no longer than the polyline, so
    if even they average more than ``GATE_LENGTH`` budgets per segment, so
    does the polyline (the exact test is in ``simplify_xy_columns``).
    """
    n = len(xs)
    if n < MIN_VERTICES:
        return True
    sx, sy = xs[::4], ys[::4]
    est = sum(
        map(
            math.hypot,
            map(sub, sx[1:], sx, strict=False),
            map(sub, sy[1:], sy, strict=False),
            strict=True,
        )
    )
    return est > GATE_LENGTH * s.budget * (n - 1)


def simplify_xy(xy: list[float], closed: bool, s: Simplifier) -> list[float]:
    """Simplify one flat ``[x0, y0, x1, y1, ...]`` subpath; returns ``xy`` itself if unchanged."""
    if len(xy) < 2 * MIN_VERTICES:
        return xy
    px, py = xy[0::2], xy[1::2]
    if sparse(px, py, s):
        return xy
    out = simplify_xy_columns(px, py, closed or s.closed_fill, s)
    if out is None:
        return xy
    qx, qy = out
    res = [0.0] * (2 * len(qx))
    res[0::2] = qx
    res[1::2] = qy
    return res


def simplify_xy_columns(
    px: list[float], py: list[float], closed: bool, s: Simplifier, *, gate: bool = True
) -> tuple[list[float], list[float]] | None:
    """Simplify one subpath given as x and y lists; None if it is left as it is.

    ``gate=False`` (for tests) also simplifies short polylines and polylines
    with long segments (``MIN_VERTICES``, ``GATE_LENGTH``).
    """
    n = len(px)
    if n < (MIN_VERTICES if gate else 2):
        return None
    if closed:
        px = [*px, px[0]]
        py = [*py, py[0]]
    dxs = list(map(sub, px[1:], px, strict=False))
    dys = list(map(sub, py[1:], py, strict=False))
    lens = list(map(math.hypot, dxs, dys, strict=True))
    total = math.fsum(lens)
    if not math.isfinite(total):
        return None
    if 0.0 in lens:  # drop repeated vertices (they change neither a stroke nor a fill)
        px = [px[0], *compress(px[1:], lens)]
        py = [py[0], *compress(py[1:], lens)]
        dxs = list(compress(dxs, lens))
        dys = list(compress(dys, lens))
        lens = list(compress(lens, lens))
    m = len(lens)  # segments
    if m < 2:
        if closed or m == 1 or n == 2:
            return None
        return [px[0], px[0]], [py[0], py[0]]  # a zero-length path: keep it two vertices long
    if gate and total > GATE_LENGTH * s.budget * m:
        return None
    ux: list[float] = []
    uy: list[float] = []
    forced = bytearray(m + 1)
    if s.beta is not None or s.beta_end is not None:
        ux = list(map(truediv, dxs, lens, strict=True))
        uy = list(map(truediv, dys, lens, strict=True))
    if s.protect:
        cc = s.corner_cos
        dots = list(
            map(
                add,
                map(mul, ux, ux[1:], strict=False),
                map(mul, uy, uy[1:], strict=False),
                strict=True,
            )
        )
        for i in [i for i, d in enumerate(dots, 1) if not d >= cc]:
            forced[i - 1] = forced[i] = forced[i + 1] = 1
        if closed and not ux[-1] * ux[0] + uy[-1] * uy[0] >= cc:
            forced[1] = forced[m - 1] = 1
    zone = None
    if s.beta_end is not None and not closed:
        # Segments near an open end with a butt or square cap use the tight cone
        # (the cap turns with the chord there, and tilted segments poke past it):
        # the segments with an end vertex in a box around either end, big enough
        # to hold every segment within ``s.zone`` of the end.
        z = s.zone + max(lens)
        x0, y0, x1, y1 = px[0], py[0], px[-1], py[-1]
        zone = (x0 - z, x0 + z, y0 - z, y0 + z, x1 - z, x1 + z, y1 - z, y1 + z)
    keep = _greedy(px, py, ux, uy, forced, s.eps, s.beta, s.beta_end, zone)
    if len(keep) == m + 1:
        return None
    if closed:
        keep.pop()
        if len(keep) < 2:  # a closed path that shrank to a point would lose its joins
            return None
    return [px[i] for i in keep], [py[i] for i in keep]


def _greedy(
    px: list[float],
    py: list[float],
    ux: list[float],
    uy: list[float],
    forced: bytearray,
    eps: float,
    beta: float | None,
    beta_end: float | None,
    zone: tuple[float, float, float, float, float, float, float, float] | None,
) -> list[int]:
    """The kept vertex indices (see the module docstring).

    Each run works in a frame (p along ``f``, q across it) fixed at its start:
    ``f`` is the run's first segment when segments constrain the chord, else
    the direction to the first point farther than ``eps`` from the anchor.
    Constraints are intervals [lo, hi] for the chord's slope k = q / p:

    * a skipped point (p, q) farther than ``eps``: p > 0 and |q - k p| <= eps,
      so its distance to the chord's line, |q - k p| / sqrt(1 + k^2), is at
      most eps (and if it projects behind the anchor, it is within eps of it);
    * a segment of slope s: the chord within angle ``beta`` of it (``beta`` and
      ``beta_end`` are tangents). With one beta for
      the whole run, only the two extreme slopes matter, so this costs work
      only when an extreme changes; segments in ``zone`` (near a capped end)
      take ``beta_end`` one by one.
    """
    last = len(px) - 1
    keep = [0]
    a = 0
    eps2 = eps * eps
    tb = beta if beta is not None else 0.0  # tan(beta)
    t2b = 2.0 * tb / (1.0 - tb * tb)  # tan(2 beta); beta <= 0.25
    te = beta_end if beta_end is not None else 0.0  # tan(beta_end)
    zx0lo, zx0hi, zy0lo, zy0hi, zx1lo, zx1hi, zy1lo, zy1hi = zone or (0.0,) * 8
    inf = math.inf
    while a < last:
        ax = px[a]
        ay = py[a]
        lo = -inf
        hi = inf
        rmax2 = 0.0
        best = a + 1
        j = a + 1
        p = q = pp = qq = 0.0  # the current and the previous point in the frame
        smin = smax = 0.0
        sinit = False
        if beta is not None:
            fx = ux[a]
            fy = uy[a]
            fset = True
        else:
            fx = fy = 0.0
            fset = False
        while True:
            x = px[j]
            y = py[j]
            vx = x - ax
            vy = y - ay
            r2 = vx * vx + vy * vy
            tight = zone is not None and (
                (zx0lo <= x <= zx0hi and zy0lo <= y <= zy0hi)
                or (zx1lo <= x <= zx1hi and zy1lo <= y <= zy1hi)
            )
            if not fset and tight:  # a frame along this segment
                fx = ux[j - 1]
                fy = uy[j - 1]
                fset = True
                pp = (px[j - 1] - ax) * fx + (py[j - 1] - ay) * fy
                qq = (py[j - 1] - ay) * fx - (px[j - 1] - ax) * fy
            if fset:
                p = vx * fx + vy * fy
                q = vy * fx - vx * fy
                if beta is not None or tight:  # the segment j-1 -> j
                    dp = p - pp
                    if not dp > 0.0:
                        break  # it runs backwards (or across)
                    sg = (q - qq) / dp
                    if tight:
                        d1 = 1.0 + sg * te
                        d2 = 1.0 - sg * te
                        if not (d1 > 0.0 and d2 > 0.0):
                            break
                        v = (sg - te) / d1  # tan(atan(sg) -+ beta_end)
                        if v > lo:
                            lo = v
                        v = (sg + te) / d2
                        if v < hi:
                            hi = v
                    else:
                        if not sinit:
                            smin = smax = sg
                            sinit = True
                        elif sg > smax:
                            smax = sg
                        elif sg < smin:
                            smin = sg
                        else:
                            sg = inf  # no new extreme
                        if sg != inf:
                            # all segments within 2 beta of each other ...
                            if not smax - smin <= t2b * (1.0 + smax * smin):
                                break
                            # ... and the chord within beta of the extremes
                            v = (smax - tb) / (1.0 + smax * tb)
                            if v > lo:
                                lo = v
                            v = (smin + tb) / (1.0 - smin * tb)
                            if v < hi:
                                hi = v
                    if not lo <= hi:
                        break
                pp = p
                qq = q
            if r2 >= rmax2 and (not fset or (p > 0.0 and lo * p <= q <= hi * p)):
                best = j
            if j == last or forced[j] or j - best >= LOOKAHEAD:
                break
            if r2 > eps2:  # P_j becomes a skipped point: the chord must pass within eps of it
                if not fset:
                    r = math.sqrt(r2)
                    fx = vx / r
                    fy = vy / r
                    fset = True
                    p = pp = r
                    q = qq = 0.0
                if not p > 0.0:
                    break
                k = q / p
                e = eps / p
                v = k - e
                if v > lo:
                    lo = v
                v = k + e
                if v < hi:
                    hi = v
                if not lo <= hi:
                    break
                if r2 > rmax2:
                    rmax2 = r2
            j += 1
        keep.append(best)
        a = best
    return keep
