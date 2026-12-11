"""Flattening: Bézier curves and elliptical arcs become polylines (DESIGN.md 5, step 2).

Everything here works in *user space* with a tolerance in user units. The
caller converts the device-space tolerance with ``resolve.user_tolerance``
(dividing by the largest singular value of the transform), so that after
the transform the polyline is within the device tolerance of the true
curve. Flattening in user space lets strokes be expanded in user space and
transformed afterwards, which is what makes stroke widths correct under
non-uniform transforms.

Error bounds (Hausdorff distance between curve and polyline, uniform
parameter steps):

* quadratic: ``|P0 - 2 P1 + P2| / (4 n^2)``;
* cubic: ``3/4 * max(|P0 - 2 P1 + P2|, |P1 - 2 P2 + P3|) / n^2``
  (from ``|B''| <= 6 max(...)`` and the chord error ``h^2 / 8 * max|B''|``);
* elliptical arc: ``R * (1 - cos(dθ / 2))`` with ``R = max(rx, ry)``.

Full ellipses (circles and ellipses, also in batch fallbacks) are
balanced: their vertices lie slightly outside the curve so a fill has the
exact area and a stroke the right length, within the same bound (see
``ellipse``). Arcs and
Béziers are inscribed (their endpoints are fixed), so they are slightly
light on the concave side.

The number of segments per curve is capped at ``MAX_CURVE_SEGMENTS`` so that
absurd inputs cannot exhaust memory; the bound holds whenever the cap is
not reached. Every curve and arc is charged to the lowering call's vertex
budget (``budget``) before its points are made.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

from prawn.lower.budget import charge

__all__ = [
    "MAX_CURVE_SEGMENTS",
    "ArcCenter",
    "Subpath",
    "arc_center",
    "arc_segments",
    "ellipse",
    "flatten_arc",
    "flatten_cubic",
    "flatten_path",
    "flatten_quad",
    "rect",
]

MAX_CURVE_SEGMENTS = 1 << 16
"""Upper bound on the line segments produced for one curve segment."""

_TAU = 2.0 * math.pi


class Subpath(NamedTuple):
    """A flattened subpath: flat ``[x0, y0, x1, y1, ...]`` plus whether it is closed.

    A closed subpath does not repeat its first point at the end. A subpath
    with a single point (or only repeated points) has zero length; it still
    matters for strokes with round or square caps.

    ``smooth`` (one byte per vertex, or None for "no smooth vertices") marks
    vertices that lie inside a flattened curve rather than at a corner of
    the path. ``ellipse`` and ``rect`` (whose lines and quarter ellipses
    meet tangentially) mark every vertex; ``flatten_path`` marks only the
    interior vertices of each curve, so the endpoint of a path curve is
    treated as a corner even when the next curve continues tangentially
    (a join there is nearly straight, so this costs nothing visible). The true path has
    no corner there, so the stroker joins them round whatever the stroke's
    join is: that keeps thick strokes of curves within tolerance of the
    ideal offset curve, and SVG joins only apply at real corners.
    """

    xy: list[float]
    closed: bool
    smooth: bytearray | None = None


def _count(n: float) -> int:
    """Segments for one curve or arc, charged to the lowering budget."""
    count = MAX_CURVE_SEGMENTS if not n < MAX_CURVE_SEGMENTS else max(1, math.ceil(n))  # also nan
    charge(count)
    return count


def flatten_quad(
    x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, tol: float, out: list[float]
) -> None:
    """Append the points of a quadratic Bézier after its start point to ``out``."""
    dd = math.hypot(x0 - 2 * x1 + x2, y0 - 2 * y1 + y2)
    n = _count(math.sqrt(dd / (4.0 * tol)))
    for i in range(1, n):
        t = i / n
        mt = 1.0 - t
        a, b, c = mt * mt, 2.0 * mt * t, t * t
        out.append(a * x0 + b * x1 + c * x2)
        out.append(a * y0 + b * y1 + c * y2)
    out.append(x2)
    out.append(y2)


def flatten_cubic(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x3: float,
    y3: float,
    tol: float,
    out: list[float],
) -> None:
    """Append the points of a cubic Bézier after its start point to ``out``."""
    dd = max(
        math.hypot(x0 - 2 * x1 + x2, y0 - 2 * y1 + y2),
        math.hypot(x1 - 2 * x2 + x3, y1 - 2 * y2 + y3),
    )
    n = _count(math.sqrt(0.75 * dd / tol))
    for i in range(1, n):
        t = i / n
        mt = 1.0 - t
        a, b, c, d = mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t
        out.append(a * x0 + b * x1 + c * x2 + d * x3)
        out.append(a * y0 + b * y1 + c * y2 + d * y3)
    out.append(x3)
    out.append(y3)


class ArcCenter(NamedTuple):
    """Center parameterization of an SVG arc (SVG 1.1 F.6.5): angles in radians."""

    cx: float
    cy: float
    rx: float
    ry: float
    phi: float
    theta1: float
    dtheta: float


def arc_center(
    x1: float,
    y1: float,
    rx: float,
    ry: float,
    rotation: float,
    large_arc: float,
    sweep: float,
    x2: float,
    y2: float,
) -> ArcCenter | None:
    """Endpoint-to-center conversion with out-of-range radius correction (F.6.5, F.6.6).

    Returns None when the arc degenerates: equal endpoints (the arc is
    omitted) or a zero radius (the arc is a straight line).
    """
    if x1 == x2 and y1 == y2:
        return None
    rx, ry = abs(rx), abs(ry)
    if rx == 0.0 or ry == 0.0:
        return None
    phi = math.radians(rotation % 360.0)
    cos, sin = math.cos(phi), math.sin(phi)
    hx, hy = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    xp = cos * hx + sin * hy
    yp = -sin * hx + cos * hy
    # Ratios, not squares of raw values, so huge radii cannot overflow.
    ux, uy = xp / rx, yp / ry
    lam = ux * ux + uy * uy
    if lam == 0.0 or not math.isfinite(lam):
        return None
    if lam > 1.0:
        s = math.sqrt(lam)
        rx, ry = rx * s, ry * s
        coef = 0.0
    else:
        coef = math.sqrt(max(0.0, (1.0 - lam) / lam))
        if large_arc == sweep:
            coef = -coef
    cxp = coef * rx * yp / ry
    cyp = -coef * ry * xp / rx
    cx = cos * cxp - sin * cyp + (x1 + x2) / 2.0
    cy = sin * cxp + cos * cyp + (y1 + y2) / 2.0
    theta1 = math.atan2((yp - cyp) / ry, (xp - cxp) / rx)
    theta2 = math.atan2((-yp - cyp) / ry, (-xp - cxp) / rx)
    dtheta = theta2 - theta1
    if sweep and dtheta < 0.0:
        dtheta += _TAU
    elif not sweep and dtheta > 0.0:
        dtheta -= _TAU
    if dtheta == 0.0:
        return None
    return ArcCenter(cx, cy, rx, ry, phi, theta1, dtheta)


_MIN_STEP = _TAU / MAX_CURVE_SEGMENTS
"""The finest angular step: a full circle never gets more than MAX_CURVE_SEGMENTS."""


def arc_segments(radius: float, sweep: float, tol: float) -> int:
    """Segments needed so a circular arc of this radius deviates at most ``tol``.

    The angular step is never finer than a full circle at the segment cap,
    so an arc gets at most ``ceil(MAX_CURVE_SEGMENTS * |sweep| / 2 pi)``
    segments. Without that, every small join of a huge, thick, flattened
    curve would hit the cap on its own (cap squared vertices per curve);
    with it, the joins along a curve add up to about one capped circle per
    full turn. The tolerance bound holds whenever this cap is not reached.
    """
    if radius <= tol / 2.0:
        step = math.pi / 2.0
    else:
        # 1 - cos(step / 2) = 2 sin^2(step / 4) <= tol / radius
        step = min(math.pi / 2.0, 4.0 * math.asin(math.sqrt(tol / (2.0 * radius))))
    if not step >= _MIN_STEP:  # also NaN
        step = _MIN_STEP
    return _count(abs(sweep) / step)


def _arc_points(a: ArcCenter, tol: float, out: list[float], n: int | None = None) -> int:
    """Append points at theta1 + k * dtheta / n for k = 1..n-1. Returns n."""
    if n is None:
        n = arc_segments(max(a.rx, a.ry), a.dtheta, tol)
    cos, sin = math.cos(a.phi), math.sin(a.phi)
    for k in range(1, n):
        t = a.theta1 + a.dtheta * k / n
        ex, ey = a.rx * math.cos(t), a.ry * math.sin(t)
        out.append(a.cx + cos * ex - sin * ey)
        out.append(a.cy + sin * ex + cos * ey)
    return n


def flatten_arc(
    x1: float,
    y1: float,
    rx: float,
    ry: float,
    rotation: float,
    large_arc: float,
    sweep: float,
    x2: float,
    y2: float,
    tol: float,
    out: list[float],
) -> None:
    """Append the points of an SVG arc after its start point to ``out``."""
    if x1 == x2 and y1 == y2:
        return
    a = arc_center(x1, y1, rx, ry, rotation, large_arc, sweep, x2, y2)
    if a is not None:
        _arc_points(a, tol, out)
    out.append(x2)
    out.append(y2)


def ellipse(
    cx: float, cy: float, rx: float, ry: float, tol: float, *, stroke: bool = False
) -> Subpath:
    """A closed, balanced ellipse polygon from (cx + rx, cy) towards +y (as SVG).

    An inscribed polygon is systematically small: 4% too little area for a
    circle of radius 3 at the default tolerance, and too short a perimeter
    (so a stroke is too light and dashes drift). Instead the n vertices lie
    on the ellipse scaled by k, chosen for what the polygon is used for:

    * a fill (``stroke=False``): k = sqrt(x / (sin x cos x)) with x = pi / n,
      so the polygon has exactly the ellipse's area, pi rx ry;
    * a stroke's centerline (``stroke=True``): k = x / sin x, so for a circle
      every chord is exactly as long as its arc (the stroke's area and the
      dash positions are right).

    For a circle the vertices are then (k - 1) r <= r (1 - cos x) outside
    it and the chord midpoints (1 - k cos x) r <= r (1 - cos x) inside it,
    so the tolerance bound of an inscribed polygon still holds.
    """
    n = max(4, arc_segments(max(rx, ry), _TAU, tol))
    x = math.pi / n
    k = x / math.sin(x) if stroke else math.sqrt(x / (math.sin(x) * math.cos(x)))
    rx, ry = rx * k, ry * k
    out = [cx + rx, cy]
    a = ArcCenter(cx, cy, rx, ry, 0.0, 0.0, _TAU)
    _arc_points(a, tol, out, n)
    return Subpath(out, True, bytearray(b"\x01" * (len(out) // 2)))


def rect(x: float, y: float, w: float, h: float, rx: float, ry: float, tol: float) -> Subpath:
    """A closed rectangle, optionally with elliptical corners (SVG 2 path equivalent).

    Corners are rounded only if both radii are positive; radii are clamped to
    half the width and height.
    """
    x1, y1 = x + w, y + h
    rx, ry = min(rx, w / 2.0), min(ry, h / 2.0)
    if rx <= 0.0 or ry <= 0.0:
        return Subpath([x, y, x1, y, x1, y1, x, y1], True)
    out = [x + rx, y]
    half = math.pi / 2.0
    n = arc_segments(max(rx, ry), half, tol)
    # (line target, arc center, start angle, arc end), clockwise on screen
    corners = (
        (x1 - rx, y, x1 - rx, y + ry, -half, x1, y + ry),
        (x1, y1 - ry, x1 - rx, y1 - ry, 0.0, x1 - rx, y1),
        (x + rx, y1, x + rx, y1 - ry, half, x, y1 - ry),
        (x, y + ry, x + rx, y + ry, math.pi, x + rx, y),
    )
    for sx, sy, ccx, ccy, start, ex, ey in corners:
        if out[-2] != sx or out[-1] != sy:
            out.append(sx)
            out.append(sy)
        _arc_points(ArcCenter(ccx, ccy, rx, ry, 0.0, start, half), tol, out, n)
        out.append(ex)
        out.append(ey)
    del out[-2:]  # the last corner ends at the start point
    # lines and quarter ellipses meet tangentially: no corners at all
    return Subpath(out, True, bytearray(b"\x01" * (len(out) // 2)))


def flatten_path(commands: str, coords: Sequence[float], tol: float) -> list[Subpath]:
    """Flatten absolute SVG path data (as stored by ``prawn.Path``) into subpaths.

    Subpaths that consist of a lone move are dropped. A command after ``Z``
    that is not a move starts a new subpath at the start of the closed one.
    """
    out: list[Subpath] = []
    xy: list[float] = []
    drawn = False  # has the current subpath any drawing command?
    sx = sy = 0.0  # subpath start
    cx = cy = 0.0  # current point
    # reflected control points for S and T, valid only after C/S and Q/T
    last_c: tuple[float, float] | None = None
    last_q: tuple[float, float] | None = None
    closed_pending = False
    sm = bytearray()  # smooth-vertex flags, parallel to xy
    j = 0

    def finish(closed: bool) -> None:
        nonlocal xy, sm, drawn
        if drawn:
            if closed and len(xy) >= 4 and xy[-2] == xy[0] and xy[-1] == xy[1]:
                del xy[-2:]
                del sm[-1]
            out.append(Subpath(xy, closed, sm if any(sm) else None))
        xy = []
        sm = bytearray()
        drawn = False

    for cmd in commands:
        if cmd == "M":
            finish(False)
            cx, cy = coords[j], coords[j + 1]
            j += 2
            sx, sy = cx, cy
            xy = [cx, cy]
            sm = bytearray(1)
            closed_pending = False
            last_c = last_q = None
            continue
        if cmd == "Z":
            if closed_pending:  # repeated Z
                continue
            drawn = True
            finish(True)
            cx, cy = sx, sy
            closed_pending = True
            last_c = last_q = None
            continue
        if closed_pending:  # drawing after Z starts a new subpath at the old start
            xy = [sx, sy]
            sm = bytearray(1)
            closed_pending = False
        drawn = True
        nc = nq = None
        before = len(xy)
        curve = True
        if cmd == "L":
            curve = False
            cx, cy = coords[j], coords[j + 1]
            j += 2
            xy.append(cx)
            xy.append(cy)
        elif cmd == "H":
            curve = False
            cx = coords[j]
            j += 1
            xy.append(cx)
            xy.append(cy)
        elif cmd == "V":
            curve = False
            cy = coords[j]
            j += 1
            xy.append(cx)
            xy.append(cy)
        elif cmd == "C" or cmd == "S":
            if cmd == "C":
                x1, y1, x2, y2, x, y = coords[j : j + 6]
                j += 6
            else:
                x2, y2, x, y = coords[j : j + 4]
                j += 4
                x1, y1 = (2 * cx - last_c[0], 2 * cy - last_c[1]) if last_c else (cx, cy)
            flatten_cubic(cx, cy, x1, y1, x2, y2, x, y, tol, xy)
            nc = (x2, y2)
            cx, cy = x, y
        elif cmd == "Q" or cmd == "T":
            if cmd == "Q":
                x1, y1, x, y = coords[j : j + 4]
                j += 4
            else:
                x, y = coords[j : j + 2]
                j += 2
                x1, y1 = (2 * cx - last_q[0], 2 * cy - last_q[1]) if last_q else (cx, cy)
            flatten_quad(cx, cy, x1, y1, x, y, tol, xy)
            nq = (x1, y1)
            cx, cy = x, y
        elif cmd == "A":
            rx, ry, rot, fa, fs, x, y = coords[j : j + 7]
            j += 7
            if x == cx and y == cy:
                # an arc to the current point is omitted, but still counts as drawing
                pass
            else:
                flatten_arc(cx, cy, rx, ry, rot, fa, fs, x, y, tol, xy)
            cx, cy = x, y
        else:  # pragma: no cover - Path validates its commands
            raise ValueError(f"unknown path command {cmd!r}")
        added = (len(xy) - before) // 2
        if added:
            if curve:
                sm += b"\x01" * (added - 1)
            sm.append(0)
        last_c, last_q = nc, nq
    if not closed_pending:
        finish(False)
    return out
