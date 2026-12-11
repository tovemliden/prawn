"""Slow, independent coverage oracles for checking the reference rasterizer.

Nothing here shares code or structure with ``prawn.backends.reference``:

* ``polygon_coverage`` computes the exact area of a fill region (nonzero
  or evenodd) inside every pixel. It cuts the plane at *every* critical y
  (pixel rows, vertices and all pairwise edge intersections), so inside
  each slice the edges never cross and the region is a union of
  trapezoids; the area of a trapezoid in a pixel column is the integral
  of ``clamp(x_right) - clamp(x_left)``, a piecewise linear function
  integrated exactly. Exact up to float rounding, even where edges cross.
* ``polygon_sampled`` is the winding number at every pixel center.
* ``supersampled`` is a brute-force point-sampling estimate (n x n samples
  per pixel), used to cross-check the exact oracle itself.
* ``disc_coverage`` is the area of a disc in each pixel by inclusion-
  exclusion of "quadrant" areas Q(x, y) = |disc ∩ (-inf, x] x (-inf, y]|,
  each from the textbook antiderivative of sqrt(r^2 - u^2) (with atan2 in
  place of asin, which is ill-conditioned near u = r).
"""

import math
from collections.abc import Sequence
from itertools import combinations, pairwise

type Seg = tuple[float, float, float, float, int]
"""(x at top, y top, x at bottom, y bottom, direction): y top < y bottom."""


def segments(contours: Sequence[Sequence[float]]) -> list[Seg]:
    out: list[Seg] = []
    for c in contours:
        n = len(c) // 2
        if n < 3:
            continue
        for k in range(n):
            x0, y0 = c[2 * k], c[2 * k + 1]
            x1, y1 = c[2 * ((k + 1) % n)], c[2 * ((k + 1) % n) + 1]
            if y0 < y1:
                out.append((x0, y0, x1, y1, 1))
            elif y1 < y0:
                out.append((x1, y1, x0, y0, -1))
    return out


def _x_at(s: Seg, y: float) -> float:
    xt, yt, xb, yb, _ = s
    return xt + (xb - xt) * ((y - yt) / (yb - yt))


def _crossing_y(s: Seg, t: Seg) -> float | None:
    """The y where segments s and t intersect (None if they do not, or are parallel)."""
    ax, ay, bx, by, _ = s
    cx, cy, dx, dy, _ = t
    rx, ry = bx - ax, by - ay
    qx, qy = dx - cx, dy - cy
    den = rx * qy - ry * qx
    if den == 0.0:
        return None
    u = ((cx - ax) * qy - (cy - ay) * qx) / den
    v = ((cx - ax) * ry - (cy - ay) * rx) / den
    if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
        return ay + u * ry
    return None


def crossings(contours: Sequence[Sequence[float]]) -> list[float]:
    """The y of every pairwise edge intersection (shared vertices included)."""
    segs = segments(contours)
    out = []
    for s, t in combinations(segs, 2):
        y = _crossing_y(s, t)
        if y is not None:
            out.append(y)
    return out


def _inside(winding: int, evenodd: bool) -> bool:
    return (winding & 1) == 1 if evenodd else winding != 0


def _clamped_integral(xa: float, xb: float, lo: float, hi: float) -> float:
    """Mean over t in [0, 1] of clamp(xa + t (xb - xa), lo, hi)."""
    ts = [0.0, 1.0]
    if xa != xb:
        for bound in (lo, hi):
            t = (bound - xa) / (xb - xa)
            if 0.0 < t < 1.0:
                ts.append(t)
    ts.sort()

    def f(t: float) -> float:
        return min(max(xa + t * (xb - xa), lo), hi)

    return sum((t1 - t0) * (f(t0) + f(t1)) / 2 for t0, t1 in pairwise(ts))


def polygon_coverage(
    contours: Sequence[Sequence[float]], evenodd: bool, width: int, height: int
) -> list[float]:
    """Exact coverage of every pixel (row-major) by the region of ``contours``."""
    segs = segments(contours)
    ys = {float(j) for j in range(height + 1)}
    for s in segs:
        ys.add(s[1])
        ys.add(s[3])
    for s, t in combinations(segs, 2):
        y = _crossing_y(s, t)
        if y is not None:
            ys.add(y)
    cuts = sorted(y for y in ys if 0.0 <= y <= height)
    cov = [0.0] * (width * height)
    for a, b in pairwise(cuts):
        if b <= a:
            continue
        ym = (a + b) / 2
        row = math.floor(a)  # integer rows are cuts, so the slice is in row floor(a)
        live = sorted(((_x_at(s, ym), s) for s in segs if s[1] < ym < s[3]), key=lambda t: t[0])
        winding = 0
        left: Seg | None = None
        for _, s in live:
            was = _inside(winding, evenodd)
            winding += s[4]
            now = _inside(winding, evenodd)
            if now and not was:
                left = s
            elif was and not now:
                assert left is not None
                la, lb = _x_at(left, a), _x_at(left, b)
                ra, rb = _x_at(s, a), _x_at(s, b)
                for i in range(width):
                    w = _clamped_integral(ra, rb, i, i + 1) - _clamped_integral(la, lb, i, i + 1)
                    cov[row * width + i] += w * (b - a)
    return cov


def polygon_sampled(
    contours: Sequence[Sequence[float]], evenodd: bool, width: int, height: int
) -> list[float]:
    """1.0 where the winding number at the pixel center is inside, else 0.0.

    An edge counts for a center (x, y) when y is in [y top, y bottom) and
    the edge's x at y is <= x (the convention of DESIGN.md 6: centers on
    an entering edge are inside, on a leaving edge outside).
    """
    segs = segments(contours)
    out = [0.0] * (width * height)
    for j in range(height):
        yc = j + 0.5
        live = [s for s in segs if s[1] <= yc < s[3]]
        for i in range(width):
            xc = i + 0.5
            w = sum(s[4] for s in live if _x_at(s, yc) <= xc)
            if _inside(w, evenodd):
                out[j * width + i] = 1.0
    return out


def supersampled(
    contours: Sequence[Sequence[float]], evenodd: bool, width: int, height: int, n: int = 64
) -> list[float]:
    """Fraction of n x n jittered-free grid samples per pixel inside the region."""
    segs = segments(contours)
    out = [0.0] * (width * height)
    for j in range(height):
        for sy in range(n):
            y = j + (sy + 0.5) / n
            xs = sorted((_x_at(s, y), s[4]) for s in segs if s[1] <= y < s[3])
            for i in range(width):
                inside = 0
                for sx in range(n):
                    x = i + (sx + 0.5) / n
                    w = 0
                    for xe, d in xs:
                        if xe > x:
                            break
                        w += d
                    inside += _inside(w, evenodd)
                out[j * width + i] += inside / (n * n)
    return out


# --- discs ---


def _quadrant(x: float, y: float, r: float) -> float:
    """Area of the disc of radius r at the origin with u <= x and v <= y."""
    if x <= -r or y <= -r:
        return 0.0
    x = min(x, r)
    rr = r * r

    def big_f(u: float) -> float:  # antiderivative of sqrt(r^2 - u^2)
        # asin(u / r) loses ~1e-8 near u = r (its slope is infinite there, so
        # one ulp of u / r moves it by sqrt(ulp)); atan2(u, s) with
        # s = sqrt((r - u)(r + u)) is well conditioned everywhere.
        u = min(max(u, -r), r)
        s = math.sqrt(max((r - u) * (r + u), 0.0))
        return (u * s + rr * math.atan2(u, s)) / 2

    def integral_s(a: float, b: float) -> float:
        return big_f(b) - big_f(a) if b > a else 0.0

    if y >= r:
        return 2 * integral_s(-r, x)
    c = math.sqrt(rr - y * y)
    # pieces [-r, -c], [-c, c], [c, r]: y >= 0 -> 2s, y + s, 2s; y < 0 -> 0, y + s, 0
    total = 0.0
    lo, hi = -c, min(x, c)
    if hi > lo:
        total += y * (hi - lo) + integral_s(lo, hi)
    if y >= 0:
        total += 2 * integral_s(-r, min(x, -c))
        total += 2 * integral_s(c, x)
    return total


def disc_coverage(cx: float, cy: float, r: float, width: int, height: int) -> list[float]:
    out = [0.0] * (width * height)
    for j in range(height):
        for i in range(width):
            x0, x1, y0, y1 = i - cx, i + 1 - cx, j - cy, j + 1 - cy
            out[j * width + i] = (
                _quadrant(x1, y1, r)
                - _quadrant(x0, y1, r)
                - _quadrant(x1, y0, r)
                + _quadrant(x0, y0, r)
            )
    return out
