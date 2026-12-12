"""Discs and rings with analytic coverage (DESIGN.md 6, 7.2).

The coverage of a pixel is the exact area of the disc inside it, computed
in closed form (no sampling, no polygon approximation):

    area = integral over u in [x0, x1] of |[y0, y1] ∩ [-s(u), s(u)]| du,
    s(u) = sqrt(r^2 - u^2),

in coordinates relative to the center. The integrand is piecewise one of
0, y1 - y0, s(u) - y0, y1 + s(u) or 2 s(u), with breaks where s(u) equals
|y0| or |y1| and at u = 0, so the area is a sum of polynomial terms and
integrals of s(u). Those integrals use a cancellation-free form (see
``_integral_s``), so a pixel on the edge of a circle of radius 10^6 still
gets its coverage to about 1e-9.

A ring (circle stroke) is the outer disc minus the inner one, pixel by
pixel. Each row is split into runs of pixels where both discs are either
empty, full or partial; only partial pixels are integrated, full runs are
emitted as one span, and nothing is computed outside the canvas.

antialias=False: a pixel is in the disc when its center is at distance <= r
from the circle's center; in a ring when r_in <= distance <= r_out.
"""

import math
from itertools import pairwise

from prawn.backends.reference.atan2 import atan2
from prawn.backends.reference.composite import COVERAGE_EPS, snap
from prawn.backends.reference.scanline import SpanSink

__all__ = ["cell_area", "fill_disc", "fill_ring"]


def _s(u: float, r: float) -> float:
    v = (r - u) * (r + u)
    return math.sqrt(v) if v > 0.0 else 0.0


def _integral_s(a: float, b: float, r: float) -> float:
    """Integral of sqrt(r^2 - u^2) over [a, b], for -r <= a <= b <= r with a, b of one sign.

    The antiderivative (u s(u) + r^2 asin(u / r)) / 2 cancels badly for
    large r. Instead: b s(b) - a s(a) = (b - a) (s(b) - a (a + b) / (s(a) + s(b))), and
    asin(b/r) - asin(a/r) = atan2(b s(a) - a s(b), s(a) s(b) + a b), with
    b s(a) - a s(b) = r^2 (b - a)(b + a) / (b s(a) + a s(b)) (a, b of one sign).
    """
    if b <= a:
        return 0.0
    sa = _s(a, r)
    sb = _s(b, r)
    den = sa + sb
    if den == 0.0:
        return 0.0
    t1 = (b - a) * (sb - a * (a + b) / den)
    d = b * sa + a * sb
    # prawn's atan2, not math.atan2: part of the raster contract (see the atan2 module).
    theta = atan2(r * r * (b - a) * (b + a) / d, sa * sb + a * b) if d != 0.0 else 0.0
    return 0.5 * (t1 + r * r * theta)


def cell_area(x0: float, x1: float, y0: float, y1: float, r: float) -> float:
    """Area of the disc of radius r at the origin inside [x0, x1] x [y0, y1]."""
    lo = max(x0, -r)
    hi = min(x1, r)
    if lo >= hi or y0 >= r or y1 <= -r:
        return 0.0
    cuts = {lo, hi}
    if lo < 0.0 < hi:
        cuts.add(0.0)
    for y in (y0, y1):
        if abs(y) < r:
            c = _s(y, r)
            if lo < c < hi:
                cuts.add(c)
            if lo < -c < hi:
                cuts.add(-c)
    total = 0.0
    for a, b in pairwise(sorted(cuts)):
        sm = _s((a + b) * 0.5, r)
        if min(y1, sm) <= max(y0, -sm):
            continue
        w = b - a
        # The integrand on (a, b): min(y1, s) - max(y0, -s), one formula per piece.
        integral = _integral_s(a, b, r) if (y1 >= sm or y0 <= -sm) else 0.0
        top = y1 * w if y1 < sm else integral
        bottom = y0 * w if y0 > -sm else -integral
        total += top - bottom
    return min(max(total, 0.0), 1.0)


def fill_disc(sink: SpanSink, cx: float, cy: float, r: float, *, antialias: bool = True) -> None:
    """Fill the disc of radius ``r`` around (cx, cy)."""
    fill_ring(sink, cx, cy, -1.0, r, antialias=antialias)


# A row profile: (t0, f0, f1, t1): the disc touches columns [t0, t1) of the
# row and fully covers [f0, f1); t0 <= f0 <= f1 <= t1, clipped to [0, width].
type _Profile = tuple[int, int, int, int]


def _profile(cx: float, y0: float, y1: float, r: float, width: int) -> _Profile | None:
    if r <= 0.0 or y0 >= r or y1 <= -r:
        return None
    near = 0.0 if y0 <= 0.0 <= y1 else min(abs(y0), abs(y1))
    far = max(abs(y0), abs(y1))
    wo = _s(near, r)
    t0 = math.floor(cx - wo)
    t1 = math.ceil(cx + wo)
    if far < r:
        wi = _s(far, r)
        f0 = math.ceil(cx - wi)
        f1 = math.floor(cx + wi)
        if f1 <= f0:
            f0 = f1 = t1
    else:
        f0 = f1 = t1

    def clip(v: int) -> int:
        return 0 if v < 0 else (width if v > width else v)

    t0, f0, f1, t1 = clip(t0), clip(f0), clip(f1), clip(t1)
    if t1 <= t0:
        return None
    return t0, f0, f1, t1


def _state(p: _Profile | None, i: int) -> int:
    """0: the column is outside the disc, 1: partly covered, 2: fully covered."""
    if p is None or i < p[0] or i >= p[3]:
        return 0
    return 2 if p[1] <= i < p[2] else 1


def fill_ring(
    sink: SpanSink, cx: float, cy: float, r_in: float, r_out: float, *, antialias: bool = True
) -> None:
    """Fill the points at distance d from (cx, cy) with r_in <= d <= r_out (a disc if r_in <= 0)."""
    if r_out <= 0.0 or r_in >= r_out:
        return
    if not antialias:
        _ring_sampled(sink, cx, cy, r_in, r_out)
        return
    width = sink.width
    j0 = max(sink.y_lo, math.floor(cy - r_out))
    j1 = min(sink.y_hi, math.ceil(cy + r_out))
    for j in range(j0, j1):
        y0 = j - cy
        y1 = y0 + 1.0
        outer = _profile(cx, y0, y1, r_out, width)
        if outer is None:
            continue
        inner = _profile(cx, y0, y1, r_in, width)
        cuts = set(outer)
        if inner is not None:
            cuts.update(inner)
        for p, q in pairwise(sorted(cuts)):
            so = _state(outer, p)
            si = _state(inner, p)
            if so == 0 or si == 2:
                continue
            if so == 2 and si == 0:
                sink.span(j, p, q, 1.0)
                continue
            for i in range(p, q):
                u0 = i - cx
                cov = 1.0 if so == 2 else cell_area(u0, u0 + 1.0, y0, y1, r_out)
                if si == 1:
                    cov -= cell_area(u0, u0 + 1.0, y0, y1, r_in)
                if cov > COVERAGE_EPS:
                    sink.span(j, i, i + 1, snap(cov))


def _ring_sampled(sink: SpanSink, cx: float, cy: float, r_in: float, r_out: float) -> None:
    width = sink.width
    j0 = max(sink.y_lo, math.floor(cy - r_out))
    j1 = min(sink.y_hi, math.ceil(cy + r_out) + 1)
    for j in range(j0, j1):
        dy = j + 0.5 - cy
        if abs(dy) > r_out:
            continue
        half = _s(dy, r_out)
        a = max(0, math.ceil(cx - half - 0.5))
        b = min(width, math.floor(cx + half - 0.5) + 1)
        if b <= a:
            continue
        if r_in > 0.0 and abs(dy) < r_in:
            hole = _s(dy, r_in)
            h0 = math.floor(cx - hole - 0.5) + 1
            h1 = math.ceil(cx + hole - 0.5)
            if h1 > h0:
                if min(b, h0) > a:
                    sink.span(j, a, min(b, h0), 1.0)
                if b > max(a, h1):
                    sink.span(j, max(a, h1), b, 1.0)
                continue
        sink.span(j, a, b, 1.0)
