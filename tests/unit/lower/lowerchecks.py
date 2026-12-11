"""Independent geometry checks for the lowering tests (not part of prawn).

Contours are flat coordinate sequences ``[x0, y0, x1, y1, ...]``, implicitly
closed. These helpers are deliberately simple and slow: they are the oracle.
"""

import itertools
import math
from collections.abc import Iterable, Sequence

type Contour = Sequence[float]


def dist_point_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    ll = dx * dx + dy * dy
    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / ll))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def dist_to_polyline(px: float, py: float, xy: Contour, closed: bool = False) -> float:
    n = len(xy) // 2
    if n == 1:
        return math.hypot(px - xy[0], py - xy[1])
    best = math.inf
    m = n if closed else n - 1
    for i in range(m):
        j = (i + 1) % n
        best = min(
            best, dist_point_segment(px, py, xy[2 * i], xy[2 * i + 1], xy[2 * j], xy[2 * j + 1])
        )
    return best


def winding(contours: Iterable[Contour], x: float, y: float) -> int:
    """Winding number of (x, y) with respect to the closed contours."""
    w = 0
    for c in contours:
        n = len(c) // 2
        for i in range(n):
            j = (i + 1) % n
            x0, y0, x1, y1 = c[2 * i], c[2 * i + 1], c[2 * j], c[2 * j + 1]
            if y0 <= y < y1 or y1 <= y < y0:
                t = (y - y0) / (y1 - y0)
                if x0 + t * (x1 - x0) > x:
                    w += 1 if y1 > y0 else -1
    return w


def contains(contours: Iterable[Contour], x: float, y: float, rule: str = "nonzero") -> bool:
    w = winding(contours, x, y)
    return w != 0 if rule == "nonzero" else w % 2 == 1


def shoelace(c: Contour) -> float:
    n = len(c) // 2
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += c[2 * i] * c[2 * j + 1] - c[2 * j] * c[2 * i + 1]
    return s / 2


def filled_area(contours: Sequence[Contour], rule: str = "nonzero", sub: int = 8) -> float:
    """Area of the filled region.

    The y range is cut into slabs at every vertex; inside a slab each edge is
    linear in y, so the covered length is piecewise linear and the midpoint
    rule over ``sub`` rows per slab is exact except near edge intersections.
    """
    edges = []
    ys: set[float] = set()
    for c in contours:
        n = len(c) // 2
        for i in range(n):
            j = (i + 1) % n
            ax, ay, bx, by = c[2 * i], c[2 * i + 1], c[2 * j], c[2 * j + 1]
            ys.add(ay)
            if ay != by:
                edges.append((ax, ay, bx, by))
    levels = sorted(ys)
    total = 0.0
    for ya, yb in itertools.pairwise(levels):
        h = (yb - ya) / sub
        live = [e for e in edges if min(e[1], e[3]) < yb and max(e[1], e[3]) > ya]
        for r in range(sub):
            y = ya + (r + 0.5) * h
            xs: list[tuple[float, int]] = []
            for ax, ay, bx, by in live:
                if ay <= y < by or by <= y < ay:
                    t = (y - ay) / (by - ay)
                    xs.append((ax + t * (bx - ax), 1 if by > ay else -1))
            xs.sort()
            w = 0
            for k, (x, d) in enumerate(xs):
                w += d
                inside = w != 0 if rule == "nonzero" else w % 2 == 1
                if inside and k + 1 < len(xs):
                    total += (xs[k + 1][0] - x) * h
    return total
