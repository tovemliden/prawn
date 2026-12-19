"""Polygon filling: a sparse scanline rasterizer with exact area coverage (DESIGN.md 6, 7.2).

``fill_polygon(sink, contours, rule)`` paints the region of a set of
contours (flat x, y sequences, closed implicitly) under the nonzero
(``rule=0``) or evenodd (``rule=1``) fill rule into a span sink.

**Edges.** Every non-horizontal contour segment becomes an edge with a
direction (+1 downward, -1 upward). Edges are clipped to the sink's rows,
and split where they cross x = 0 and x = width; the parts outside are
moved onto those lines (vertical edges at x = 0 or x = width). That keeps
the winding of every point on the canvas and the exact area inside it, and
it means nothing is ever computed per off-canvas pixel: a polygon with
coordinates of 1e38 costs as much as one on the canvas. An edge's x is
always computed from its original endpoints, as ``xa + dx * ((y - ya) /
dy)`` (no slope, so no overflow for nearly horizontal edges), and its
pieces are cut and classified before clipping to the rows: a band of rows
(``threads=N``) gets bit-for-bit the floats of a full-canvas render.

**Coverage (antialias=True).** Pixel row j is the band [j, j+1). It is cut
at every edge endpoint inside it into sub-bands in which each edge spans
the full height. In a sub-band each edge is a straight piece; the pieces
are sorted by their x at the top and walked left to right, summing
directions into a winding number. An edge where the region (winding != 0,
or odd) starts or ends adds, per pixel column, the signed exact area of
the sub-band to the right of it within that column; so the area between
an entering and a leaving edge is exact. That is the "exact horizontal
area coverage" of DESIGN.md 7.2. Columns entirely to the right of an edge
get the full height through a running sum (a delta at the next column),
so the work per sub-band is proportional to the pixel columns the edges
cross, not to the width of the shape.

**Crossings** (self-intersections and overlapping contours, such as the
pieces of a stroke outline) are exact too. Two straight pieces cross
inside a sub-band exactly when their order at the top differs from their
order at the bottom; an insertion sort from one order to the other visits
each such pair once (O(n + k) for k crossings), and the crossing height
follows from the four x values. A crossing changes only the winding to
the left of the two edges involved, so each edge is split at its own
crossings into pieces with a fixed role (entering, leaving or neither),
and each piece adds its exact area as above. No sub-scanline sampling is
involved anywhere.

**Clusters.** Cutting a whole row at every endpoint would make a row cost
(cuts x edges): a long dense stroke (many overlapping pieces, filled as
one nonzero item) has both in the hundreds in every row, so its cost grew
with the square of its length. Instead each row is filled cluster by
cluster, left to right. An edge's extent in the row is [min x, max x] of
its piece there (the clamped x at its two ends in the row: x is monotone
along an edge, so every x computed for it lies in between); the connected
components of these extents (touching ones connect) do not overlap, so
inside a component's columns the winding number is the winding entering
it from the left plus that of its own edges left of the point. A cluster
is cut into sub-bands only at its own edges' endpoints, and its sub-bands
hold only its own edges, entered with that winding (the coverage between
and right of clusters is carried by the running sum, as before).

That is exact when the winding entering a cluster is the same at every
height of the row. It is the summed direction of the edges left of the
cluster that are present at that height, which changes only at an edge
endpoint inside the row: by +d where an edge starts, -d where one ends.
At a contour vertex between two non-horizontal edges those cancel, but
not at the two ends of a horizontal segment (dropped as an edge) or of a
piece cut where an edge crosses the canvas border, if the two ends fall
into different components. So components are joined into one cluster,
left to right, until the changes of everything up to the cluster sum to
zero at every height (a map from height to summed change and a count of
its non-zero entries); only then does the next cluster start, entered
with the winding up to it (the directions of its edges present at the
row's top). Joining is always correct (one cluster of everything is the
algorithm without clusters), and the same holds for evenodd (only the
parity of the entering winding matters). The result is the same exact
area as before, summed in another order: pixels may differ in the last
float bit, so by 1/255 at a rounding boundary, and every backend computes
the same clusters with the same floats. A row whose edges all span it has
no cuts: its one sub-band is bit for bit what its clusters compute (the
pieces of different clusters never interleave or cross), so it is filled
as one, without clustering. A row with cuts is split only when (edge
endpoints inside it) x (active edges) exceeds ``CLUSTER_WORK``: a smaller
row (the outline of a small shape, a polygon's vertex) is one cluster,
where finding clusters costs more than it saves.

**antialias=False.** Each pixel is in or out by the winding number at its
center: a row samples y = j + 0.5, and an interval [xa, xb) between
crossings covers the pixels whose center x + 0.5 lies in it. Edges are
half-open in y ([y0, y1)), so a shared vertex counts once.

Summed coverage equals the exact area of the region inside the canvas, up
to float rounding.
"""

import math
from collections.abc import Sequence
from itertools import pairwise
from operator import itemgetter
from typing import Protocol

from prawn.backends.reference.composite import COVERAGE_EPS, snap

__all__ = ["EVENODD", "NONZERO", "SpanSink", "fill_polygon"]

NONZERO = 0
EVENODD = 1

type Edge = tuple[float, float, float, float, float, float, float, int]
"""(y0, y1, xa, ya, dx, dy, x_max, direction): a piece y0 <= y <= y1 (y0 < y1) of
the segment from (xa, ya) down to (xa + dx, ya + dy), dy > 0. Its x at y is
``_x(edge, y)``: the segment's x, clamped to [0, x_max] (the canvas width).
"""

_by_y0 = itemgetter(0)

CLUSTER_WORK = 1024
"""A row is split into clusters only if (edge endpoints inside it) x (active
edges) exceeds this; a smaller row is one cluster, where splitting costs
more than it saves. Part of the raster contract: it decides how the exact
area is summed, so every backend uses the same value."""


class SpanSink(Protocol):
    """Receives clipped spans: pixels [x0, x1) of row y get ``coverage`` in (0, 1]."""

    @property
    def width(self) -> int: ...
    @property
    def y_lo(self) -> int: ...
    @property
    def y_hi(self) -> int: ...
    def span(self, y: int, x0: int, x1: int, coverage: float, /) -> None: ...


def fill_polygon(
    sink: SpanSink,
    contours: Sequence[Sequence[float]],
    rule: int,
    *,
    antialias: bool = True,
) -> None:
    """Fill the region of ``contours`` under ``rule`` (NONZERO or EVENODD)."""
    edges = _edges(contours, float(sink.width), float(sink.y_lo), float(sink.y_hi))
    if not edges:
        return
    edges.sort(key=_by_y0)
    if antialias:
        _fill_coverage(sink, edges, rule == EVENODD)
    else:
        _fill_sampled(sink, edges, rule == EVENODD)


# --- edges ---


def _edges(
    contours: Sequence[Sequence[float]], width: float, y_lo: float, y_hi: float
) -> list[Edge]:
    out: list[Edge] = []
    for c in contours:
        n = len(c) // 2
        if n < 3:
            continue
        px, py = c[2 * n - 2], c[2 * n - 1]
        for k in range(n):
            x, y = c[2 * k], c[2 * k + 1]
            if py != y:
                _add_edge(out, px, py, x, y, width, y_lo, y_hi)
            px, py = x, y
    return out


def _add_edge(
    out: list[Edge],
    xa: float,
    ya: float,
    xb: float,
    yb: float,
    width: float,
    y_lo: float,
    y_hi: float,
) -> None:
    direction = 1
    if ya > yb:
        xa, ya, xb, yb = xb, yb, xa, ya
        direction = -1
    if yb <= y_lo or ya >= y_hi:
        return
    dx = xb - xa
    dy = yb - ya
    # x is always evaluated from the original endpoints, and the pieces are
    # cut and classified on the whole segment before clipping to the rows,
    # so a band of rows (threads=N) computes exactly the floats of a
    # full-canvas render. Pieces left or right of the canvas (by their
    # midpoint, which is robust even for ill-conditioned huge segments)
    # become vertical edges on its border.
    cuts = [ya, yb]
    for bound in (0.0, width):
        if (xa - bound) * (xb - bound) < 0.0:
            y = ya + dy * ((bound - xa) / dx)
            if ya < y < yb:
                cuts.append(y)
    cuts.sort()
    for p, q in pairwise(cuts):
        lo = max(p, y_lo)
        hi = min(q, y_hi)
        if hi <= lo:
            continue
        xm = xa + dx * (((p + q) * 0.5 - ya) / dy)
        if xm <= 0.0:
            out.append((lo, hi, 0.0, ya, 0.0, dy, width, direction))
        elif xm >= width:
            out.append((lo, hi, width, ya, 0.0, dy, width, direction))
        else:
            out.append((lo, hi, xa, ya, dx, dy, width, direction))


def _x(e: Edge, y: float) -> float:
    """x of edge ``e`` at height ``y`` (overflow-free: the parameter is in [0, 1])."""
    _, _, xa, ya, dx, dy, x_max, _ = e
    x = xa + dx * ((y - ya) / dy)
    return 0.0 if x < 0.0 else (x_max if x > x_max else x)


# --- antialiased: exact area per sub-band ---


def _fill_coverage(sink: SpanSink, edges: list[Edge], evenodd: bool) -> None:
    width = sink.width
    n = len(edges)
    y_end = min(sink.y_hi, math.ceil(max(e[1] for e in edges)))
    j = max(sink.y_lo, math.floor(edges[0][0]))
    i = 0
    active: list[Edge] = []
    while j < y_end:
        top = float(j)
        bottom = top + 1.0
        while i < n and edges[i][0] < bottom:
            active.append(edges[i])
            i += 1
        active = [e for e in active if e[1] > top]
        if not active:
            if i >= n:
                break
            j = max(j + 1, math.floor(edges[i][0]))
            continue
        cells: dict[int, float] = {}
        deltas: dict[int, float] = {}
        ends = 0  # edge endpoints inside the row
        for e in active:
            if e[0] > top:
                ends += 1
            if e[1] < bottom:
                ends += 1
        if not ends:
            # No cuts: one sub-band, which is also what every cluster gets.
            _sub_band(top, bottom, active, 0, evenodd, width, cells, deltas)
        elif ends * len(active) <= CLUSTER_WORK:
            _row_part(top, bottom, active, 0, evenodd, width, cells, deltas)
        else:
            winding = 0
            for group, net in _clusters(active, top, bottom):
                _row_part(top, bottom, group, winding, evenodd, width, cells, deltas)
                winding += net
        _emit_row(sink, j, cells, deltas)
        j += 1


def _clusters(active: list[Edge], top: float, bottom: float) -> list[tuple[list[Edge], int]]:
    """Split a row's active edges into clusters that can be filled independently.

    Returns (edges in active order, net direction) per cluster, left to right.
    A cluster is a union of the connected components of the edges' column
    extents within the row (touching extents connect), closed only where
    the sum of directions of everything up to it is the same at every
    height of the row (see the module docstring). Every float compared
    here is an edge's x at one of its two ends in the row.
    """
    ext = []
    for r, e in enumerate(active):
        x0 = _x(e, e[0] if e[0] > top else top)
        x1 = _x(e, e[1] if e[1] < bottom else bottom)
        if math.isnan(x0) or math.isnan(x1):  # no order: one cluster
            return [(active, sum(e[7] for e in active if e[0] <= top))]
        ext.append((x0, x1, r) if x0 <= x1 else (x1, x0, r))
    ext.sort()
    out: list[tuple[list[Edge], int]] = []
    members: list[int] = []
    # height -> change of the summed direction of the edges so far, crossing it downward
    change: dict[float, int] = {}
    unbalanced = 0
    reach = ext[0][1]
    for k, (x0, x1, r) in enumerate(ext):
        if k and x0 > reach and not unbalanced:
            out.append(_cluster(active, members, top))
            members = []
        if x1 > reach:
            reach = x1
        members.append(r)
        y0, y1, d = active[r][0], active[r][1], active[r][7]
        for y, c in ((y0, d), (y1, -d)):
            if top < y < bottom:
                before = change.get(y, 0)
                change[y] = before + c
                unbalanced += (before + c != 0) - (before != 0)
    out.append(_cluster(active, members, top))
    return out


def _cluster(active: list[Edge], members: list[int], top: float) -> tuple[list[Edge], int]:
    members.sort()
    group = [active[r] for r in members]
    return group, sum(e[7] for e in group if e[0] <= top)


def _row_part(
    top: float,
    bottom: float,
    group: list[Edge],
    winding: int,
    evenodd: bool,
    width: int,
    cells: dict[int, float],
    deltas: dict[int, float],
) -> None:
    """Fill a cluster of a row, entered from the left with ``winding``."""
    cuts = {top, bottom}
    for e in group:
        if e[0] > top:
            cuts.add(e[0])
        if e[1] < bottom:
            cuts.add(e[1])
    for a, b in pairwise(sorted(cuts)):
        band = [e for e in group if e[0] <= a and e[1] >= b]
        if band:
            _sub_band(a, b, band, winding, evenodd, width, cells, deltas)


type _Piece = tuple[float, float, int, int]
"""(x at the top, x at the bottom, index in the band, direction) of an edge in a sub-band."""


def _pieces(a: float, b: float, band: list[Edge]) -> list[_Piece]:
    """The pieces of the band's edges over [a, b], in their order at the top.

    Ties at the top are ordered as just below it (by x at the bottom), and
    identical pieces by index, so the order is total and strict.
    """
    xs = []
    for k, (_, _, x0, y0, dx, dy, x_max, d) in enumerate(band):
        # _x(e, a) and _x(e, b), inlined (the innermost loop of polygon filling)
        xa = x0 + dx * ((a - y0) / dy)
        xb = x0 + dx * ((b - y0) / dy)
        xa = 0.0 if xa < 0.0 else (x_max if xa > x_max else xa)
        xb = 0.0 if xb < 0.0 else (x_max if xb > x_max else xb)
        xs.append((xa, xb, k, d))
    xs.sort()
    return xs


def _sub_band(
    a: float,
    b: float,
    band: list[Edge],
    winding: int,
    evenodd: bool,
    width: int,
    cells: dict[int, float],
    deltas: dict[int, float],
) -> None:
    xs = _pieces(a, b, band)
    prev = xs[0]
    for cur in xs[1:]:
        # The bottom order is by (x at the bottom, x at the top, index); since
        # cur[0] >= prev[0], the two orders differ exactly when cur[1] < prev[1].
        if cur[1] < prev[1]:
            _crossing_band(a, b, band, xs, winding, evenodd, width, cells, deltas)
            return
        prev = cur
    _accumulate(b - a, xs, winding, evenodd, width, cells, deltas)


def _accumulate(
    h: float,
    xs: list[_Piece],
    winding: int,
    evenodd: bool,
    width: int,
    cells: dict[int, float],
    deltas: dict[int, float],
) -> None:
    inside = (winding & 1) == 1 if evenodd else winding != 0
    for xa, xb, _, d in xs:
        winding += d
        now = (winding & 1) == 1 if evenodd else winding != 0
        if now != inside:
            _edge_area(xa, xb, h if now else -h, width, cells, deltas)
            inside = now


def _role(winding_left: int, d: int, evenodd: bool) -> int:
    """+1 if the region starts at an edge, -1 if it ends there, 0 if neither."""
    if evenodd:
        return -1 if winding_left & 1 else 1
    if winding_left == 0:
        return 1
    return -1 if winding_left + d == 0 else 0


def _crossing_band(
    a: float,
    b: float,
    band: list[Edge],
    xs: list[_Piece],
    winding: int,
    evenodd: bool,
    width: int,
    cells: dict[int, float],
    deltas: dict[int, float],
) -> None:
    """A sub-band where edges cross: split every edge at its own crossings, exactly."""
    n = len(xs)
    h = b - a
    # events[i]: (y, change of the winding left of piece i below y)
    events: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    # Insertion sort of the top order into the bottom order: every pair it
    # swaps is a pair of pieces that cross inside (a, b), visited once.
    order = list(range(n))
    for i in range(1, n):
        xa_e, xb_e, _, d_e = xs[i]
        j = i - 1
        while j >= 0:
            f = order[j]
            xa_f, xb_f, _, d_f = xs[f]
            if xb_f <= xb_e:  # xa_f <= xa_e: f stays left of e
                break
            # f is left of e at the top and right of it at the bottom:
            # xa_f < xa_e (a tie at the top is ordered by x at the bottom)
            # and xb_f > xb_e, so the crossing is at 0 < t < 1.
            gap = xa_e - xa_f
            y = a + h * (gap / (gap + (xb_f - xb_e)))
            events[i].append((y, -d_f))
            events[f].append((y, d_e))
            order[j + 1] = f
            j -= 1
        order[j + 1] = i
    for i, (xa, xb, k, d) in enumerate(xs):
        role = _role(winding, d, evenodd)
        ev = events[i]
        if not ev:
            if role:
                _edge_area(xa, xb, role * h, width, cells, deltas)
            winding += d
            continue
        ev.sort()
        _, _, x0, y0, dx, dy, x_max, _ = band[k]
        w = winding
        top, x_top = a, xa
        for y, change in ev:
            w += change
            new_role = _role(w, d, evenodd)
            if new_role == role:
                continue
            if y > top:
                x = x0 + dx * ((y - y0) / dy)
                x = 0.0 if x < 0.0 else (x_max if x > x_max else x)
                if role:
                    _edge_area(x_top, x, role * (y - top), width, cells, deltas)
                top, x_top = y, x
            role = new_role
        if role and b > top:
            _edge_area(x_top, xb, role * (b - top), width, cells, deltas)
        winding += d


def _edge_area(
    xa: float, xb: float, h: float, width: int, cells: dict[int, float], deltas: dict[int, float]
) -> None:
    """Add, per column, ``h``-signed area of the sub-band right of the edge xa -> xb.

    Columns the edge crosses get their exact partial area in ``cells``;
    every column after them gets the full height through ``deltas`` (a
    running sum taken when the row is emitted).
    """
    if xa > xb:
        xa, xb = xb, xa
    c0 = int(xa)  # xa >= 0
    if c0 >= width:
        return  # on the right canvas border: nothing inside is to its right
    c1 = max(c0, math.ceil(xb) - 1)
    if c0 == c1:
        cells[c0] = cells.get(c0, 0.0) + h * (c0 + 1 - (xa + xb) * 0.5)
    else:
        dydx = h / (xb - xa)
        for c in range(c0, min(c1, width - 1) + 1):
            p = xa if xa > c else c
            q = xb if xb < c + 1 else c + 1
            left = c - xa if c > xa else 0.0
            cells[c] = cells.get(c, 0.0) + dydx * ((q - p) * (c + 1 - (p + q) * 0.5) + left)
    if c1 + 1 < width:
        deltas[c1 + 1] = deltas.get(c1 + 1, 0.0) + h


def _emit_row(sink: SpanSink, y: int, cells: dict[int, float], deltas: dict[int, float]) -> None:
    run = 0.0
    nxt = 0  # first column not emitted yet
    for k in sorted(cells.keys() | deltas.keys()):
        if k > nxt and run > COVERAGE_EPS:
            sink.span(y, nxt, k, snap(run))
        run += deltas.get(k, 0.0)
        cov = run + cells.get(k, 0.0)
        if cov > COVERAGE_EPS:
            sink.span(y, k, k + 1, snap(cov))
        nxt = k + 1
    if run > COVERAGE_EPS and nxt < sink.width:  # up to a leaving edge on the right border
        sink.span(y, nxt, sink.width, snap(run))


# --- aliased: winding at pixel centers ---


def _fill_sampled(sink: SpanSink, edges: list[Edge], evenodd: bool) -> None:
    width = sink.width
    n = len(edges)
    y_end = min(sink.y_hi, math.ceil(max(e[1] for e in edges)))
    j = max(sink.y_lo, math.floor(edges[0][0]))
    i = 0
    active: list[Edge] = []
    while j < y_end:
        yc = j + 0.5
        while i < n and edges[i][0] <= yc:
            active.append(edges[i])
            i += 1
        active = [e for e in active if e[1] > yc]
        if not active:
            if i >= n:
                break
            j = max(j + 1, math.floor(edges[i][0]))
            continue
        xs = sorted((_x(e, yc), e[7]) for e in active)
        winding = 0
        start = 0.0
        for x, d in xs:
            was = (winding & 1) == 1 if evenodd else winding != 0
            winding += d
            now = (winding & 1) == 1 if evenodd else winding != 0
            if now and not was:
                start = x
            elif was and not now:
                p0 = max(0, math.ceil(start - 0.5))
                p1 = min(width, math.ceil(x - 0.5))
                if p1 > p0:
                    sink.span(j, p0, p1, 1.0)
        j += 1
