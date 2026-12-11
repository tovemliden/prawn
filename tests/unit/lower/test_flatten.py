import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from lowerchecks import dist_to_polyline, shoelace

import prawn as pw
from prawn.lower.flatten import (
    MAX_CURVE_SEGMENTS,
    Subpath,
    arc_center,
    ellipse,
    flatten_arc,
    flatten_cubic,
    flatten_path,
    flatten_quad,
    rect,
)
from prawn.lower.resolve import singular_values, user_tolerance

coord = st.floats(-1000, 1000, allow_nan=False)
tols = st.floats(0.01, 10)


def _cubic(p: list[float], t: float) -> tuple[float, float]:
    mt = 1 - t
    a, b, c, d = mt**3, 3 * mt * mt * t, 3 * mt * t * t, t**3
    return (
        a * p[0] + b * p[2] + c * p[4] + d * p[6],
        a * p[1] + b * p[3] + c * p[5] + d * p[7],
    )


def _quad(p: list[float], t: float) -> tuple[float, float]:
    mt = 1 - t
    a, b, c = mt * mt, 2 * mt * t, t * t
    return a * p[0] + b * p[2] + c * p[4], a * p[1] + b * p[3] + c * p[5]


def _check_bound(curve, start: tuple[float, float], out: list[float], tol: float) -> None:
    """Hausdorff distance between the curve and the polyline is at most tol.

    The flatteners step uniformly in the curve parameter, so the curve point at
    parameter t belongs to chord floor(t * n); checking only the neighboring
    chords gives an upper bound on the true distance.
    """
    poly = [*start, *out]
    n = len(out) // 2
    assert 1 <= n <= MAX_CURVE_SEGMENTS
    slack = 1e-9 * (1 + max(abs(v) for v in poly))
    for i in range(401):
        t = i / 400
        x, y = curve(t)
        k = min(n - 1, int(t * n))
        lo, hi = max(0, k - 1), min(n, k + 2)
        assert dist_to_polyline(x, y, poly[2 * lo : 2 * hi + 2]) <= tol + slack
    for k in range(0, n, max(1, n // 50)):
        mx, my = (poly[2 * k] + poly[2 * k + 2]) / 2, (poly[2 * k + 1] + poly[2 * k + 3]) / 2
        local: list[float] = []
        for j in range(41):
            local.extend(curve((k + j / 40) / n))
        spacing = max(
            math.hypot(local[i + 2] - local[i], local[i + 3] - local[i + 1])
            for i in range(0, len(local) - 2, 2)
        )
        assert dist_to_polyline(mx, my, local) <= tol + spacing + slack


@settings(deadline=None, max_examples=60)
@given(st.lists(coord, min_size=8, max_size=8), tols)
def test_cubic_error_bound(p: list[float], tol: float) -> None:
    out: list[float] = []
    flatten_cubic(*p, tol, out)
    assert out[-2:] == p[6:8]
    _check_bound(lambda t: _cubic(p, t), (p[0], p[1]), out, tol)


@settings(deadline=None, max_examples=60)
@given(st.lists(coord, min_size=6, max_size=6), tols)
def test_quad_error_bound(p: list[float], tol: float) -> None:
    out: list[float] = []
    flatten_quad(*p, tol, out)
    assert out[-2:] == p[4:6]
    _check_bound(lambda t: _quad(p, t), (p[0], p[1]), out, tol)


def test_straight_cubic_is_one_segment() -> None:
    out: list[float] = []
    flatten_cubic(0, 0, 1, 0, 2, 0, 3, 0, 0.1, out)
    assert out == [3, 0]


def test_tighter_tolerance_gives_more_segments() -> None:
    p = (0, 0, 0, 100, 100, 100, 100, 0)
    a: list[float] = []
    b: list[float] = []
    flatten_cubic(*p, 1.0, a)
    flatten_cubic(*p, 0.01, b)
    assert len(b) > len(a) > 2


def test_segment_count_is_capped() -> None:
    out: list[float] = []
    flatten_cubic(0, 0, 0, 1e12, 1e12, 1e12, 1e12, 0, 1e-6, out)
    assert len(out) // 2 == MAX_CURVE_SEGMENTS


# --- arcs ---


def test_arc_center_semicircle() -> None:
    a = arc_center(0, 0, 1, 1, 0, 0, 1, 2, 0)
    assert a is not None
    assert a.cx == pytest.approx(1)
    assert a.cy == pytest.approx(0, abs=1e-12)
    assert (a.rx, a.ry) == pytest.approx((1, 1))
    assert a.theta1 == pytest.approx(math.pi)
    assert a.dtheta == pytest.approx(math.pi)
    # sweep=0 goes the other way round
    b = arc_center(0, 0, 1, 1, 0, 0, 0, 2, 0)
    assert b is not None
    assert b.dtheta == pytest.approx(-math.pi)


def test_arc_radius_correction() -> None:
    # radii too small to reach: scaled up uniformly until the arc fits (SVG F.6.6)
    a = arc_center(0, 0, 0.5, 0.25, 0, 0, 1, 2, 0)
    assert a is not None
    assert (a.rx, a.ry) == pytest.approx((1, 0.5))
    assert (a.cx, a.cy) == pytest.approx((1, 0), abs=1e-12)


def test_arc_quarter_known_values() -> None:
    # quarter circle of radius 10 from (10, 0) to (0, 10), small arc, sweep 1
    a = arc_center(10, 0, 10, 10, 0, 0, 1, 0, 10)
    assert a is not None
    assert (a.cx, a.cy) == pytest.approx((0, 0), abs=1e-9)
    assert a.theta1 == pytest.approx(0, abs=1e-12)
    assert a.dtheta == pytest.approx(math.pi / 2)
    # the large arc with the same sweep has its center on the other side
    b = arc_center(10, 0, 10, 10, 0, 1, 1, 0, 10)
    assert b is not None
    assert (b.cx, b.cy) == pytest.approx((10, 10))
    assert b.dtheta == pytest.approx(3 * math.pi / 2)


def test_arc_rotated_ellipse_known_values() -> None:
    # ellipse rx=2, ry=1 rotated by 90 degrees: its long axis is vertical
    a = arc_center(0, -2, 2, 1, 90, 0, 1, 0, 2)
    assert a is not None
    assert (a.cx, a.cy) == pytest.approx((0, 0), abs=1e-9)
    assert (a.rx, a.ry) == pytest.approx((2, 1))
    assert abs(a.dtheta) == pytest.approx(math.pi)


def test_arc_degenerate_cases() -> None:
    assert arc_center(1, 1, 5, 5, 0, 0, 1, 1, 1) is None  # same endpoints
    assert arc_center(0, 0, 0, 5, 0, 0, 1, 1, 1) is None  # zero radius
    out: list[float] = []
    flatten_arc(0, 0, 0, 5, 0, 0, 1, 3, 4, 0.1, out)
    assert out == [3, 4]  # a straight line
    out = []
    flatten_arc(1, 1, 5, 5, 0, 0, 1, 1, 1, 0.1, out)
    assert out == []  # omitted


def _arc_point(a, theta: float) -> tuple[float, float]:
    cos, sin = math.cos(a.phi), math.sin(a.phi)
    x, y = a.rx * math.cos(theta), a.ry * math.sin(theta)
    return a.cx + cos * x - sin * y, a.cy + sin * x + cos * y


arc_args = st.tuples(
    coord,
    coord,
    st.floats(0.1, 500),
    st.floats(0.1, 500),
    st.floats(-360, 360),
    st.sampled_from([0, 1]),
    st.sampled_from([0, 1]),
    coord,
    coord,
).filter(lambda t: math.hypot(t[7] - t[0], t[8] - t[1]) > 1e-3)


@settings(deadline=None, max_examples=100)
@given(arc_args)
def test_arc_center_properties(args: tuple) -> None:
    x1, y1, rx, ry, _rot, large, sweep, x2, y2 = args
    a = arc_center(*args)
    assert a is not None
    scale = 1 + max(abs(v) for v in (x1, y1, x2, y2, a.rx, a.ry))
    for (px, py), (qx, qy) in (
        (_arc_point(a, a.theta1), (x1, y1)),
        (_arc_point(a, a.theta1 + a.dtheta), (x2, y2)),
    ):
        assert math.hypot(px - qx, py - qy) <= 1e-6 * scale
    assert 0 < abs(a.dtheta) <= 2 * math.pi + 1e-12
    assert (a.dtheta > 0) == (sweep == 1)
    corrected = a.rx > rx * (1 + 1e-9)
    if corrected:
        assert abs(a.dtheta) == pytest.approx(math.pi, rel=1e-6)
        assert a.rx / rx == pytest.approx(a.ry / ry)
    else:
        assert a.rx == rx
        assert a.ry == ry
        if abs(abs(a.dtheta) - math.pi) > 1e-6:
            assert (abs(a.dtheta) > math.pi) == (large == 1)


@settings(deadline=None, max_examples=60)
@given(arc_args, tols)
def test_arc_error_bound(args: tuple, tol: float) -> None:
    a = arc_center(*args)
    assert a is not None
    out: list[float] = []
    flatten_arc(*args, tol, out)
    assert out[-2:] == [args[7], args[8]]
    _check_bound(lambda t: _arc_point(a, a.theta1 + t * a.dtheta), (args[0], args[1]), out, tol)


# --- paths ---


def _flat(path: pw.Path, tol: float = 0.1) -> list[Subpath]:
    return flatten_path(path.commands, path.coords, tol)


def test_lines_h_v_and_close() -> None:
    p = pw.Path().move_to(1, 2).hline_to(5).vline_to(7).line_to(1, 7).close()
    (s,) = _flat(p)
    assert s.closed
    assert s.xy == [1, 2, 5, 2, 5, 7, 1, 7]


def test_open_and_multiple_subpaths() -> None:
    p = pw.Path().move_to(0, 0).line_to(1, 0).move_to(5, 5).line_to(6, 5).line_to(6, 6)
    a, b = _flat(p)
    assert not a.closed
    assert not b.closed
    assert a.xy == [0, 0, 1, 0]
    assert b.xy == [5, 5, 6, 5, 6, 6]


def test_lone_moves_are_dropped() -> None:
    p = pw.Path().move_to(0, 0).move_to(3, 3).line_to(4, 4).move_to(9, 9)
    (s,) = _flat(p)
    assert s.xy == [3, 3, 4, 4]


def test_drawing_after_close_starts_at_subpath_start() -> None:
    p = pw.Path().move_to(0, 0).line_to(4, 0).line_to(4, 4).close().line_to(0, 9)
    a, b = _flat(p)
    assert a.closed
    assert b.xy == [0, 0, 0, 9]


def test_zero_length_subpaths_are_kept() -> None:
    a, b = _flat(pw.Path().move_to(1, 1).close().move_to(2, 2).line_to(2, 2))
    assert a.xy == [1, 1]
    assert a.closed
    assert b.xy == [2, 2, 2, 2]


def test_closing_point_is_not_duplicated() -> None:
    (s,) = _flat(pw.Path().move_to(0, 0).line_to(4, 0).line_to(0, 4).line_to(0, 0).close())
    assert s.xy == [0, 0, 4, 0, 0, 4]


def test_smooth_cubic_reflects_previous_control_point() -> None:
    explicit = (
        pw.Path().move_to(0, 0).cubic_to(0, 10, 10, 10, 10, 0).cubic_to(10, -10, 20, -10, 20, 0)
    )
    smooth = pw.Path().move_to(0, 0).cubic_to(0, 10, 10, 10, 10, 0).smooth_cubic_to(20, -10, 20, 0)
    assert _flat(explicit) == _flat(smooth)
    # without a previous cubic, the first control point is the current point
    a = pw.Path().move_to(0, 0).smooth_cubic_to(5, 5, 10, 0)
    b = pw.Path().move_to(0, 0).cubic_to(0, 0, 5, 5, 10, 0)
    assert _flat(a) == _flat(b)


def test_smooth_quad_reflects_previous_control_point() -> None:
    explicit = pw.Path().move_to(0, 0).quad_to(5, 10, 10, 0).quad_to(15, -10, 20, 0)
    smooth = pw.Path().move_to(0, 0).quad_to(5, 10, 10, 0).smooth_quad_to(20, 0)
    assert _flat(explicit) == _flat(smooth)
    # without a previous quad, the control point is the current point: a straight line
    xy = _flat(pw.Path().move_to(0, 0).line_to(1, 1).smooth_quad_to(5, 1))[0].xy
    assert xy[:4] == [0, 0, 1, 1]
    assert xy[-2:] == [5, 1]
    assert all(y == 1 for y in xy[3::2])


def test_full_ellipse_and_rect() -> None:
    e = ellipse(10, 20, 30, 15, 0.05)
    assert e.closed
    assert e.xy[0] == pytest.approx(40, abs=0.05)  # starts at (cx + rx, cy), as in SVG
    assert e.xy[1] == 20
    assert shoelace(e.xy) == pytest.approx(math.pi * 30 * 15, rel=1e-12)
    # the direction is clockwise on screen (towards +y first)
    assert e.xy[3] > 20
    r = rect(1, 2, 10, 5, 0, 0, 0.1)
    assert r.xy == [1, 2, 11, 2, 11, 7, 1, 7]
    rr = rect(0, 0, 10, 10, 2, 3, 0.01)
    corner_cut = (4 - math.pi) * 2 * 3  # 4 corners of (rx*ry - pi*rx*ry/4)
    assert shoelace(rr.xy) == pytest.approx(100 - corner_cut, rel=1e-3)
    assert rr.xy[:2] == [2, 0]
    # radii are clamped to half the size
    assert shoelace(rect(0, 0, 10, 4, 50, 50, 0.01).xy) == pytest.approx(
        40 - (4 - math.pi) * 5 * 2, rel=5e-3
    )


@settings(deadline=None, max_examples=200)
@given(st.floats(0.01, 1e4), st.floats(0.01, 1e4), st.floats(1e-3, 2.0))
def test_ellipse_is_area_balanced(rx: float, ry: float, tol: float) -> None:
    # Vertices sit slightly outside the ellipse so the polygon has the
    # ellipse's exact area: an inscribed polygon is systematically light
    # (by 4% for a circle of radius 3 at 0.1 px).
    e = ellipse(0.0, 0.0, rx, ry, tol)
    assert shoelace(e.xy) == pytest.approx(math.pi * rx * ry, rel=1e-9)


@settings(deadline=None, max_examples=200)
@given(st.floats(1e-3, 1e5), st.floats(1e-3, 2.0))
def test_stroke_centerline_circle_has_the_circles_length(r: float, tol: float) -> None:
    # For a stroke, every chord is as long as its arc: the stroke's area and
    # its dash positions match the true circle's.
    e = ellipse(0.0, 0.0, r, r, tol, stroke=True)
    pts = list(zip(e.xy[0::2], e.xy[1::2], strict=True))
    length = math.fsum(math.dist(p, q) for p, q in zip(pts, pts[1:] + pts[:1], strict=True))
    assert length == pytest.approx(math.tau * r, rel=1e-9)


@settings(deadline=None, max_examples=200)
@given(st.floats(1e-3, 1e5), st.floats(1e-3, 2.0), st.booleans())
def test_balanced_circle_stays_within_tolerance(r: float, tol: float, stroke: bool) -> None:
    # Vertices are at most tol outside the circle, chord midpoints (the
    # points of a chord nearest the center) at most tol inside it.
    e = ellipse(0.0, 0.0, r, r, tol, stroke=stroke)
    n = len(e.xy) // 2
    for k in range(n):
        x0, y0 = e.xy[2 * k], e.xy[2 * k + 1]
        x1, y1 = e.xy[(2 * k + 2) % (2 * n)], e.xy[(2 * k + 3) % (2 * n)]
        assert math.hypot(x0, y0) - r <= tol * (1 + 1e-9)
        assert r - math.hypot((x0 + x1) / 2, (y0 + y1) / 2) <= tol * (1 + 1e-9)


# --- tolerance under transforms ---


def test_singular_values() -> None:
    assert singular_values(pw.Affine.scale(3, -2)) == pytest.approx((3, 2))
    assert singular_values(pw.Affine.rotate(33) @ pw.Affine.scale(5)) == pytest.approx((5, 5))
    assert singular_values(pw.Affine.scale(0, 1)) == pytest.approx((1, 0))


@settings(deadline=None, max_examples=40)
@given(
    st.lists(st.floats(-100, 100), min_size=8, max_size=8),
    st.floats(-50, 50).filter(lambda v: abs(v) > 0.01),
    st.floats(-50, 50).filter(lambda v: abs(v) > 0.01),
    st.floats(-60, 60),
    st.floats(-180, 180),
)
def test_tolerance_is_in_device_space(
    p: list[float], sx: float, sy: float, skew: float, rot: float
) -> None:
    m = pw.Affine.rotate(rot) @ pw.Affine.skew_x(skew) @ pw.Affine.scale(sx, sy)
    tol = 0.1
    out: list[float] = []
    flatten_cubic(*p, user_tolerance(m, tol), out)
    poly = [*p[:2], *out]
    dev: list[float] = []
    for i in range(0, len(poly), 2):
        dev.extend(m.apply(poly[i], poly[i + 1]))

    def curve(t: float) -> tuple[float, float]:
        return tuple(m.apply(*_cubic(p, t)))  # type: ignore

    _check_bound(curve, (dev[0], dev[1]), dev[2:], tol)
