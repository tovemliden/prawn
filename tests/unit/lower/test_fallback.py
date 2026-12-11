"""Fallback equivalence (DESIGN.md 5.1): a batch op and its FillPolygons fallback
describe the same shapes, item by item and in the same paint order.

The batch ops are checked against an independent analytic oracle of their
documented semantics (docs/DISPLAYLIST.md); the fallback against exact
winding numbers. Points closer to any boundary than the tolerance (plus
float32 rounding) are skipped.
"""

import math
import random
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from lowerchecks import contains, dist_point_segment

import prawn as pw
from prawn.lower import lower
from prawn.lower.displaylist import Circles, FillPolygons, Lines, Polylines, Rects

TOL = 0.05
MARGIN = TOL + 0.01
ONLY_FILL = frozenset({"FillPolygons"})

type Verdict = bool | None  # inside, outside, or too close to call


def _band(d: float, limit: float) -> Verdict:
    """Is d < limit, given that both sides may be off by MARGIN?"""
    if abs(d - limit) <= MARGIN:
        return None
    return d < limit


def _all(*vs: Verdict) -> Verdict:
    if any(v is False for v in vs):
        return False
    if any(v is None for v in vs):
        return None
    return True


def _circle_paints(op: Circles, x: float, y: float) -> list[tuple[bytes, Verdict]]:
    out = []
    hw = op.stroke_width / 2
    for i in range(len(op)):
        r = op.r[i]  # may be 0 after float32 rounding: then only the stroke shows
        d = math.hypot(x - op.cx[i], y - op.cy[i])
        fc, sc = op.fill.color(i), op.stroke.color(i)
        if fc is not None and fc[3]:
            out.append((fc, _band(d, r)))
        if sc is not None and sc[3] and hw > 0:
            out.append((sc, _band(abs(d - r), hw)))
    return out


def _line_paints(op: Lines, x: float, y: float) -> list[tuple[bytes, Verdict]]:
    out = []
    hw = op.width / 2
    for i in range(len(op)):
        sc = op.stroke.color(i)
        if sc is None or not sc[3] or hw <= 0:
            continue
        x1, y1, x2, y2 = op.x1[i], op.y1[i], op.x2[i], op.y2[i]
        length = math.hypot(x2 - x1, y2 - y1)
        if op.cap == "round":
            out.append((sc, _band(dist_point_segment(x, y, x1, y1, x2, y2), hw)))
            continue
        if length == 0:
            if op.cap == "butt":
                continue
            ux, uy = op.ux, op.uy
        else:
            ux, uy = (x2 - x1) / length, (y2 - y1) / length
        along = (x - x1) * ux + (y - y1) * uy
        across = abs(-(x - x1) * uy + (y - y1) * ux)
        ext = hw if op.cap == "square" else 0.0
        mid = length / 2
        out.append((sc, _all(_band(across, hw), _band(abs(along - mid), mid + ext))))
    return out


def _rect_paints(op: Rects, x: float, y: float) -> list[tuple[bytes, Verdict]]:
    out = []
    hx, hy = op.stroke_wx / 2, op.stroke_wy / 2
    for i in range(len(op)):
        w, h = op.w[i], op.h[i]  # may be 0 after float32 rounding: then only the stroke shows
        cx, cy = op.x[i] + w / 2, op.y[i] + h / 2
        dx, dy = abs(x - cx), abs(y - cy)
        inside = _all(_band(dx, w / 2), _band(dy, h / 2))
        fc, sc = op.fill.color(i), op.stroke.color(i)
        if fc is not None and fc[3]:
            out.append((fc, inside))
        if sc is not None and sc[3] and (hx > 0 or hy > 0):
            outer = _all(_band(dx, w / 2 + hx), _band(dy, h / 2 + hy))
            if w / 2 > hx and h / 2 > hy:
                hole = _all(_band(dx, w / 2 - hx), _band(dy, h / 2 - hy))
                ring = None if hole is None else _all(outer, not hole)
            else:
                ring = outer
            out.append((sc, ring))
    return out


def _polyline_paints(op: Polylines, x: float, y: float) -> list[tuple[bytes, Verdict]]:
    # round joins and caps only: the stroke is everything within width/2
    assert op.cap == "round"
    assert op.join == "round"
    out = []
    hw = op.width / 2
    v = 0
    for i in range(len(op)):
        k = op.counts[i]
        pts = op.xy[2 * v : 2 * (v + k)]
        v += k
        sc = op.stroke.color(i)
        if k < 2 or sc is None or not sc[3]:
            continue
        d = min(
            (dist_point_segment(x, y, *pts[2 * j : 2 * j + 4]) for j in range(k - 1)),
            default=math.inf,
        )
        out.append((sc, _band(d, hw)))
    return out


ORACLES: dict[type, Callable[[Any, float, float], list[tuple[bytes, Verdict]]]] = {
    Circles: _circle_paints,
    Lines: _line_paints,
    Rects: _rect_paints,
    Polylines: _polyline_paints,
}


def _check(node: pw.Node, transform: pw.Affine, native: type) -> None:
    d = pw.Document(100, 100, children=[pw.Group([node], transform=transform)])
    fast = lower(d, tolerance=TOL).decode()
    slow = lower(d, tolerance=TOL, supported_ops=ONLY_FILL).decode()
    if not fast:
        assert slow == []
        return
    (op,) = fast
    assert isinstance(op, native)
    if not slow:
        return
    (fb,) = slow
    assert isinstance(fb, FillPolygons)
    items = [(c, r, [list(x) for x in cs]) for c, r, cs in fb.items()]
    oracle = ORACLES[native]
    rng = random.Random(1234)  # noqa: S311 - deterministic sample points
    for _ in range(300):
        x, y = rng.uniform(-10, 110), rng.uniform(-10, 110)
        expected = oracle(op, x, y)
        if any(v is None for _, v in expected):
            continue
        painted = [c for c, v in expected if v]
        got = [c for c, rule, cs in items if contains(cs, x, y, rule)]
        assert got == painted, (x, y)


coord = st.floats(5, 95)
# Sizes below float64 resolution at these coordinates (say 1e-170) collapse the
# fallback geometry to a point; that is out of scope.
size = st.one_of(st.just(0.0), st.floats(1e-6, 30))
colors = st.binary(min_size=4, max_size=4).map(lambda b: b[:3] + bytes((max(1, b[3]),)))


def similarities() -> st.SearchStrategy[pw.Affine]:
    return st.builds(
        lambda angle, s, flip: (
            pw.Affine.rotate(angle, (50, 50))
            @ pw.Affine.translate(50, 50)
            @ pw.Affine.scale(s, s * flip)
            @ pw.Affine.translate(-50, -50)
        ),
        st.floats(-180, 180),
        st.floats(0.5, 2),
        st.sampled_from([1, -1]),
    )


def _per_item(n: int) -> st.SearchStrategy[bytes]:
    return st.lists(colors, min_size=n, max_size=n).map(b"".join)


@settings(deadline=None, max_examples=25)
@given(st.data())
def test_circles(data: st.DataObject) -> None:
    n = data.draw(st.integers(1, 4))
    stroke = pw.Stroke(
        pw.INHERIT, data.draw(st.floats(0, 12)), join=data.draw(st.sampled_from(pw.LineJoin))
    )
    node = pw.CircleBatch(
        cx=data.draw(st.lists(coord, min_size=n, max_size=n)),
        cy=data.draw(st.lists(coord, min_size=n, max_size=n)),
        r=data.draw(st.lists(size, min_size=n, max_size=n)),
        fill_colors=data.draw(_per_item(n)),
        stroke_colors=data.draw(_per_item(n)),
        style=pw.Style(stroke=stroke),
    )
    _check(node, data.draw(similarities()), Circles)


@settings(deadline=None, max_examples=25)
@given(st.data())
def test_lines(data: st.DataObject) -> None:
    n = data.draw(st.integers(1, 4))
    cols = {k: data.draw(st.lists(coord, min_size=n, max_size=n)) for k in ("x1", "y1", "x2", "y2")}
    if data.draw(st.booleans()):  # a zero-length line
        cols["x2"][0], cols["y2"][0] = cols["x1"][0], cols["y1"][0]
    stroke = pw.Stroke(
        pw.INHERIT, data.draw(st.floats(0.5, 12)), cap=data.draw(st.sampled_from(pw.LineCap))
    )
    node = pw.LineBatch(
        **cols, stroke_colors=data.draw(_per_item(n)), style=pw.Style(stroke=stroke)
    )
    _check(node, data.draw(similarities()), Lines)


@settings(deadline=None, max_examples=25)
@given(st.data())
def test_rects(data: st.DataObject) -> None:
    n = data.draw(st.integers(1, 4))
    stroke = pw.Stroke(data.draw(colors.map(lambda b: pw.Color(*b))), data.draw(st.floats(0, 12)))
    node = pw.RectBatch(
        x=data.draw(st.lists(coord, min_size=n, max_size=n)),
        y=data.draw(st.lists(coord, min_size=n, max_size=n)),
        w=data.draw(st.lists(size, min_size=n, max_size=n)),
        h=data.draw(st.lists(size, min_size=n, max_size=n)),
        fill_colors=data.draw(_per_item(n)),
        style=pw.Style(stroke=stroke),
    )
    m = data.draw(
        st.sampled_from(
            [
                pw.Affine(),
                pw.Affine.scale(0.5, 2),
                pw.Affine.translate(100, 0) @ pw.Affine.scale(-1, 1),
                pw.Affine.translate(100, 0) @ pw.Affine.rotate(90) @ pw.Affine.scale(1, 0.7),
            ]
        )
    )
    _check(node, m, Rects)


@settings(deadline=None, max_examples=25)
@given(st.data())
def test_polylines(data: st.DataObject) -> None:
    counts = data.draw(st.lists(st.integers(0, 5), min_size=1, max_size=4))
    m = sum(counts)
    stroke = pw.Stroke(pw.INHERIT, data.draw(st.floats(0.5, 12)), cap="round", join="round")
    node = pw.PolylineBatch(
        x=data.draw(st.lists(coord, min_size=m, max_size=m)),
        y=data.draw(st.lists(coord, min_size=m, max_size=m)),
        counts=counts,
        stroke_colors=data.draw(_per_item(len(counts))),
        style=pw.Style(fill=None, stroke=stroke),
    )
    _check(node, data.draw(similarities()), Polylines)


def test_polylines_with_other_joins_fall_back_to_the_same_outline() -> None:
    # The Polylines op has the same join semantics as the stroker; spot-check one
    # mitered polyline against its fallback's area.
    from lowerchecks import filled_area

    st_ = pw.Stroke("red", 2, join="miter", cap="square")
    node = pw.PolylineBatch(
        x=[10, 30, 30], y=[10, 10, 30], counts=[3], style=pw.Style(fill=None, stroke=st_)
    )
    (op,) = lower(pw.Document(100, 100, children=[node])).decode()
    assert isinstance(op, Polylines)
    (fb,) = lower(pw.Document(100, 100, children=[node]), supported_ops=ONLY_FILL).decode()
    assert isinstance(fb, FillPolygons)
    ((_, _, cs),) = list(fb.items())
    # two 20x2 segments overlapping in a 1x1 square, a 1x1 miter corner, two 2x1 square caps
    assert abs(filled_area([list(c) for c in cs]) - (80 - 1 + 1 + 4)) < 1e-6 * 84


def test_circle_fallback_is_flattened_finer_and_area_balanced() -> None:
    # The fallback of a Circles op must match the exact op within the
    # conformance tolerance (DESIGN.md 5.1), so its polygons stay within a
    # quarter of the flattening tolerance of the circle and have its area.
    node = pw.CircleBatch(cx=[50.0], cy=[40.0], r=[12.0])
    dl = lower(pw.Document(100, 80, children=[node]), supported_ops=ONLY_FILL, tolerance=0.1)
    (op,) = dl.decode()
    assert isinstance(op, FillPolygons)
    ((_, _, (c,)),) = op.items()
    pts = list(zip(c[0::2], c[1::2], strict=True))
    for p, q in zip(pts, pts[1:] + pts[:1], strict=True):
        assert math.hypot(p[0] - 50, p[1] - 40) <= 12 + 0.025 + 1e-5
        mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        assert math.hypot(mid[0] - 50, mid[1] - 40) >= 12 - 0.025 - 1e-5
    area = (
        abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1], strict=True))) / 2
    )
    assert area == pytest.approx(math.pi * 144, rel=1e-5)
