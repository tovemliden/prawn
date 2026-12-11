import math
from collections.abc import Sequence
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from lowerchecks import contains, dist_to_polyline, filled_area, shoelace

import prawn as pw
from prawn.lower.flatten import Subpath
from prawn.lower.resolve import StrokeGeometry
from prawn.lower.stroke import MAX_DASHES, dash_subpath, stroke_subpaths

TOL = 0.01


def geom(width: float = 2.0, **kw: Any) -> StrokeGeometry:
    kw.setdefault("cap", pw.LineCap.BUTT)
    kw.setdefault("join", pw.LineJoin.MITER)
    return StrokeGeometry(width, **kw)


def stroke(xy: Sequence[float], closed: bool = False, **kw: Any) -> list[list[float]]:
    return stroke_subpaths([Subpath([float(v) for v in xy], closed)], geom(**kw), TOL)


def area(contours: list[list[float]]) -> float:
    return filled_area(contours, "nonzero")


def _length(xy: list[float], closed: bool = False) -> float:
    pts = [*xy, *xy[:2]] if closed else xy
    return sum(
        math.hypot(pts[i + 2] - pts[i], pts[i + 3] - pts[i + 1]) for i in range(0, len(pts) - 2, 2)
    )


segment = st.tuples(
    st.floats(-100, 100),
    st.floats(-100, 100),
    st.floats(1, 200),
    st.floats(-180, 180),
    st.floats(0.1, 20),
)


@settings(deadline=None, max_examples=40)
@given(segment)
def test_straight_segment_areas(seg: tuple[float, float, float, float, float]) -> None:
    x, y, length, angle, w = seg
    a = math.radians(angle)
    xy = [x, y, x + length * math.cos(a), y + length * math.sin(a)]
    butt = stroke(xy, width=w)
    assert sum(shoelace(c) for c in butt) == pytest.approx(length * w, rel=1e-9)
    square = stroke(xy, width=w, cap=pw.LineCap.SQUARE)
    assert sum(shoelace(c) for c in square) == pytest.approx(length * w + w * w, rel=1e-9)
    # round caps add pi * w^2 / 4 in total, up to the flattening tolerance
    rnd = stroke(xy, width=w, cap=pw.LineCap.ROUND)
    expected = length * w + math.pi * w * w / 4
    got = sum(shoelace(c) for c in rnd)
    assert got <= expected
    assert got >= expected - math.pi * w * TOL * 1.01


def test_all_pieces_are_positively_oriented() -> None:
    xy = [0, 0, 10, 0, 10, 10, 3, 4, -5, 8]
    for join in pw.LineJoin:
        for cap in pw.LineCap:
            for closed in (False, True):
                cs = stroke(xy, closed, join=join, cap=cap)
                assert cs
                assert all(shoelace(c) > 0 for c in cs)


@pytest.mark.parametrize(
    ("join", "corner_loss"),
    [
        (pw.LineJoin.MITER, 0.0),
        (pw.LineJoin.BEVEL, 4 * 0.5),  # four triangles of (w/2)^2 / 2
        (pw.LineJoin.ROUND, 4 - math.pi),  # four times (w/2)^2 * (1 - pi/4)
    ],
)
def test_closed_rect_stroke_area(join: pw.LineJoin, corner_loss: float) -> None:
    w, h, sw = 10.0, 6.0, 2.0
    cs = stroke([0, 0, w, 0, w, h, 0, h], True, width=sw, join=join)
    expected = (w + sw) * (h + sw) - (w - sw) * (h - sw) - corner_loss
    # inscribed arcs lose at most (arc length * tolerance) of area
    assert expected - 2 * math.pi * TOL - 1e-9 <= area(cs) <= expected + 1e-9


@pytest.mark.parametrize(
    ("join", "expected"),
    [
        (pw.LineJoin.MITER, 40.0),
        (pw.LineJoin.BEVEL, 39.5),
        (pw.LineJoin.ROUND, 39 + math.pi / 4),
    ],
)
def test_right_angle_join(join: pw.LineJoin, expected: float) -> None:
    cs = stroke([0, 0, 10, 0, 10, 10], width=2, join=join)
    assert area(cs) == pytest.approx(expected, abs=0.01)


def test_miter_limit() -> None:
    # a 90 degree corner has miter ratio sqrt(2)
    xy = [0, 0, 10, 0, 10, 10]
    assert area(stroke(xy, miter_limit=1.5)) == pytest.approx(40.0, abs=0.01)
    assert area(stroke(xy, miter_limit=1.4)) == pytest.approx(39.5, abs=0.01)
    # a sharp spike: the miter tip reaches far out unless the limit cuts it
    spike = [0, 0, 20, 1, 0, 2]
    tip = (20 + 1 / math.sin(math.atan2(1, 20)), 1)
    long = stroke(spike, miter_limit=100)
    assert contains(long, tip[0] - 1, 1)
    assert not contains(long, tip[0] + 0.5, 1)
    short = stroke(spike, miter_limit=4)
    assert not contains(short, 22, 1)


def test_u_turn() -> None:
    xy = [0, 0, 10, 0, 0, 0]
    assert area(stroke(xy, join=pw.LineJoin.MITER)) == pytest.approx(20, abs=0.02)
    assert area(stroke(xy, join=pw.LineJoin.BEVEL)) == pytest.approx(20, abs=0.02)
    rnd = stroke(xy, join=pw.LineJoin.ROUND)
    assert area(rnd) == pytest.approx(20 + math.pi / 2, abs=0.03)
    assert contains(rnd, 10.9, 0.0)


def test_zero_length_subpaths() -> None:
    for xy, closed in (([5, 5], True), ([5, 5, 5, 5], False), ([5, 5, 5, 5, 5, 5], True)):
        assert stroke(xy, closed, cap=pw.LineCap.BUTT) == []
        rnd = stroke(xy, closed, cap=pw.LineCap.ROUND)
        assert math.pi - 2 * math.pi * TOL <= area(rnd) <= math.pi
        sq = stroke(xy, closed, cap=pw.LineCap.SQUARE)
        assert area(sq) == pytest.approx(4, abs=0.01)
        # the square is aligned with the x axis
        assert contains(sq, 5.9, 5.9)


def test_zero_length_segments_inside_a_path_are_ignored() -> None:
    a = stroke([0, 0, 5, 0, 5, 0, 10, 0], cap=pw.LineCap.SQUARE)
    assert sum(shoelace(c) for c in a) == pytest.approx(10 * 2 + 4)


def test_zero_width_strokes_nothing() -> None:
    assert stroke([0, 0, 10, 0], width=0.0) == []


def test_coverage_matches_distance_for_round_joins_and_caps() -> None:
    xy = [0, 0, 30, 5, 10, 20, 40, 25, 0, 30]
    cs = stroke(xy, width=4, cap=pw.LineCap.ROUND, join=pw.LineJoin.ROUND)
    for i in range(-10, 50):
        for j in range(-10, 40):
            x, y = i + 0.37, j + 0.61
            d = dist_to_polyline(x, y, xy)
            if abs(d - 2) > 0.05:
                assert contains(cs, x, y) == (d < 2), (x, y, d)


# --- dashes ---


def _dash_lengths(
    xy: list[float], closed: bool, dash: tuple[float, ...], offset: float = 0.0
) -> list[float]:
    return [
        round(_length(d.xy, d.closed), 9) for d in dash_subpath(Subpath(xy, closed), dash, offset)
    ]


def test_dash_pattern_lengths() -> None:
    line = [0.0, 0.0, 100.0, 0.0]
    assert _dash_lengths(line, False, (10, 5)) == [10.0] * 7
    # an odd-length pattern is repeated: (10,) means (10, 10)
    assert _dash_lengths(line, False, (10,)) == [10.0] * 5
    # the offset shifts the pattern start
    assert _dash_lengths(line, False, (10, 5), 3) == [7.0, *[10.0] * 6]
    assert _dash_lengths(line, False, (10, 5), -3) == [10.0] * 6 + [7.0]
    assert _dash_lengths(line, False, (10, 5), 15 * 1000 + 3) == [7.0, *[10.0] * 6]
    # dashes run around corners
    corner = [0.0, 0.0, 6.0, 0.0, 6.0, 6.0]
    ds = dash_subpath(Subpath(corner, False), (8, 2), 0)
    assert ds[0].xy == [0, 0, 6, 0, 6, 2]
    assert ds[1].xy == [6, 4, 6, 6]


def test_dash_positions() -> None:
    ds = dash_subpath(Subpath([0.0, 0.0, 100.0, 0.0], False), (10, 5), 0)
    assert [d.xy[0] for d in ds] == [0, 15, 30, 45, 60, 75, 90]
    assert not any(d.closed for d in ds)


def test_closed_dash_joins_across_the_start() -> None:
    square = [0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0]
    assert _dash_lengths(square, True, (7, 3)) == [7.0] * 4
    # offset 5: a 2-long dash at the start and a 5-long one at the end merge into one
    lengths = _dash_lengths(square, True, (7, 3), 5)
    assert sorted(lengths) == [7.0] * 4
    # a dash longer than the whole path leaves it closed and undashed
    (d,) = dash_subpath(Subpath(square, True), (100, 1), 0)
    assert d.closed
    assert d.xy == square


def test_zero_length_dashes_make_dots() -> None:
    line = [0.0, 0.0, 20.0, 0.0]
    ds = dash_subpath(Subpath(line, False), (0, 5), 0)
    assert [d.xy for d in ds] == [[0, 0], [5, 0], [10, 0], [15, 0], [20, 0]]
    sp = stroke_subpaths(
        [Subpath(line, False)], geom(width=2, cap=pw.LineCap.ROUND, dash=(0, 5)), TOL
    )
    assert 5 * math.pi * (1 - 2 * TOL) <= area(sp) <= 5 * math.pi
    # square dots follow the path direction
    diag = [0.0, 0.0, 30.0, 30.0]
    sq = stroke_subpaths(
        [Subpath(diag, False)], geom(width=2, cap=pw.LineCap.SQUARE, dash=(0, 10)), TOL
    )
    assert contains(sq, 0, 1.3)  # inside a 45-degree square of half-diagonal sqrt(2)
    assert not contains(sq, 0.95, 0.95)


def test_dashed_stroke_area() -> None:
    sp = stroke_subpaths([Subpath([0.0, 0.0, 100.0, 0.0], False)], geom(width=2, dash=(10, 5)), TOL)
    assert area(sp) == pytest.approx(7 * 10 * 2, abs=0.05)


def test_too_many_dashes_strokes_solid() -> None:
    n = MAX_DASHES * 2
    xy = [0.0, 0.0, float(n), 0.0]
    ds = dash_subpath(Subpath(xy, False), (0.5, 0.5), 0)
    assert len(ds) == 1
    assert ds[0].xy == xy


def test_non_uniform_transform_is_applied_after_stroking() -> None:
    # a horizontal line of width 2 under scale(1, 3) is 6 thick in device space
    m = pw.Affine.scale(1, 3)
    (c,) = stroke([0, 0, 10, 0], width=2)
    dev = [v for i in range(0, len(c), 2) for v in m.apply(c[i], c[i + 1])]
    ys = dev[1::2]
    assert max(ys) - min(ys) == pytest.approx(6)
    assert abs(shoelace(dev)) == pytest.approx(60)


def test_thick_stroke_of_a_curve_stays_within_tolerance() -> None:
    # Joins inside a flattened curve are round whatever the stroke's join is:
    # a miter at every polygon vertex would bulge far outside the ideal ring.
    from prawn.lower.flatten import ellipse

    tol = 0.1
    r, w = 0.5, 10.0
    for join in pw.LineJoin:
        cs = stroke_subpaths([ellipse(0, 0, r, r, tol / 2)], geom(width=w, join=join), tol / 2)
        for i in range(-60, 61):
            for j in range(-60, 61):
                x, y = i / 10 + 0.013, j / 10 + 0.007
                d = abs(math.hypot(x, y) - r)
                if abs(d - w / 2) > tol:
                    assert contains(cs, x, y) == (d < w / 2), (join, x, y)


def test_corners_of_paths_keep_their_join() -> None:
    from prawn.lower.flatten import flatten_path

    p = pw.Path().move_to(0, 0).line_to(10, 0).cubic_to(13, 0, 15, 5, 10, 10)
    (sub,) = flatten_path(p.commands, p.coords, 0.01)
    assert sub.smooth is not None
    assert sub.smooth[:2] == b"\0\0"  # the start and the corner at (10, 0)
    assert all(sub.smooth[2:-1])  # inside the curve
    assert sub.smooth[-1] == 0  # the end
    (lines,) = flatten_path(
        *(lambda q: (q.commands, q.coords))(pw.Path().move_to(0, 0).line_to(1, 1)), 0.1
    )
    assert lines.smooth is None
