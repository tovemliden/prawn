"""Polyline simplification during lowering (``prawn.lower.simplify``, DESIGN.md 5)."""

import math
import random
from array import array
from collections.abc import Callable

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from lowerchecks import dist_to_polyline

import prawn as pw
from prawn.backends import ReferenceBackend
from prawn.lower import lower
from prawn.lower import simplify as simp_mod
from prawn.lower.displaylist import DisplayList, FillPolygons, Polylines
from prawn.lower.resolve import StrokeGeometry
from prawn.lower.simplify import (
    MIN_VERTICES,
    fill_simplifier,
    simplify_xy_columns,
    stroke_simplifier,
)
from prawn.lower.stroke import Subpath, stroke_subpaths
from prawn.model.style import LineCap, LineJoin
from strategies import dense_polylines

# --- oracles ---


def _flat(xs: list[float], ys: list[float]) -> list[float]:
    return [v for p in zip(xs, ys, strict=True) for v in p]


def _hausdorff_polylines(a: list[float], b: list[float], closed: bool) -> float:
    """Hausdorff distance between two polylines, sampled at the vertices and at
    points along every segment of both."""

    def samples(xy: list[float]) -> list[tuple[float, float]]:
        n = len(xy) // 2
        out = [(xy[2 * i], xy[2 * i + 1]) for i in range(n)]
        m = n if closed else n - 1
        for i in range(m):
            j = (i + 1) % n
            out.extend(
                (
                    xy[2 * i] + t * (xy[2 * j] - xy[2 * i]),
                    xy[2 * i + 1] + t * (xy[2 * j + 1] - xy[2 * i + 1]),
                )
                for t in (0.25, 0.5, 0.75)
            )
        return out

    d1 = max(dist_to_polyline(x, y, b, closed) for x, y in samples(a))
    d2 = max(dist_to_polyline(x, y, a, closed) for x, y in samples(b))
    return max(d1, d2)


def _is_subsequence(qx: list[float], qy: list[float], xs: list[float], ys: list[float]) -> bool:
    it = iter(zip(xs, ys, strict=True))
    return all(any(p == q for p in it) for q in zip(qx, qy, strict=True))


def _in_convex(piece: list[float], x: float, y: float) -> bool:
    n = len(piece) // 2
    for i in range(n):
        j = (i + 1) % n
        ax, ay, bx, by = piece[2 * i], piece[2 * i + 1], piece[2 * j], piece[2 * j + 1]
        if (bx - ax) * (y - ay) - (by - ay) * (x - ax) < -1e-12:
            return False
    return True


def _dist_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    ll = dx * dx + dy * dy
    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / ll))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class _Union:
    """A union of convex, positively oriented pieces (a stroke outline), with distances."""

    def __init__(self, pieces: list[list[float]]) -> None:
        self.pieces = pieces
        self.boxes = [(min(p[0::2]), min(p[1::2]), max(p[0::2]), max(p[1::2])) for p in pieces]

    def distance(self, x: float, y: float) -> float:
        best = math.inf
        for piece, (x0, y0, x1, y1) in zip(self.pieces, self.boxes, strict=True):
            bd = math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))
            if bd >= best:
                continue
            if _in_convex(piece, x, y):
                return 0.0
            n = len(piece) // 2
            for i in range(n):
                j = (i + 1) % n
                d = _dist_seg(x, y, piece[2 * i], piece[2 * i + 1], piece[2 * j], piece[2 * j + 1])
                best = min(best, d)
        return best

    def samples(self) -> list[tuple[float, float]]:
        """Points of the union: piece vertices and edge midpoints (the extremes of the outline)."""
        out = []
        for p in self.pieces:
            n = len(p) // 2
            for i in range(n):
                j = (i + 1) % n
                out.append((p[2 * i], p[2 * i + 1]))
                out.append(((p[2 * i] + p[2 * j]) / 2, (p[2 * i + 1] + p[2 * j + 1]) / 2))
        return out


def _outline_distance(a: list[list[float]], b: list[list[float]]) -> float:
    """Hausdorff distance between two stroke outlines, sampled at piece vertices and edges."""
    ua, ub = _Union(a), _Union(b)
    d = 0.0
    for x, y in ua.samples():
        d = max(d, ub.distance(x, y))
    for x, y in ub.samples():
        d = max(d, ua.distance(x, y))
    return d


strokes = st.builds(
    StrokeGeometry,
    width=st.floats(0.05, 8.0),
    cap=st.sampled_from(LineCap),
    join=st.sampled_from(LineJoin),
    miter_limit=st.floats(1.0, 20.0),
)
budgets = st.floats(0.005, 0.2)


# --- the centerline ---


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dense_polylines(), strokes, budgets, st.booleans())
def test_stroke_centerline_within_eps_and_subsequence(
    pl: tuple[list[float], list[float]], g: StrokeGeometry, budget: float, closed: bool
) -> None:
    xs, ys = pl
    s = stroke_simplifier(g, budget)
    assert s is not None
    out = simplify_xy_columns(xs, ys, closed, s, gate=False)
    if out is None:
        return
    qx, qy = out
    assert len(qx) < len(xs)
    assert len(qx) >= (1 if closed else 2)
    assert (qx[0], qy[0]) == (xs[0], ys[0])  # the start is kept
    if not closed:
        assert (qx[-1], qy[-1]) == (xs[-1], ys[-1])  # and the end
    assert _is_subsequence(qx, qy, xs, ys)
    if len(qx) >= 2:
        d = _hausdorff_polylines(_flat(xs, ys), _flat(qx, qy), closed)
        assert d <= s.eps * (1 + 1e-9) + 1e-9


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dense_polylines(), budgets)
def test_fill_boundary_within_eps(pl: tuple[list[float], list[float]], budget: float) -> None:
    xs, ys = pl
    s = fill_simplifier(budget)
    assert s is not None
    out = simplify_xy_columns(xs, ys, True, s, gate=False)
    if out is None:
        return
    qx, qy = out
    assert (qx[0], qy[0]) == (xs[0], ys[0])
    assert _is_subsequence(qx, qy, xs, ys)
    if len(qx) >= 2:
        d = _hausdorff_polylines(_flat(xs, ys), _flat(qx, qy), True)
        assert d <= budget * (1 + 1e-9) + 1e-9


# --- the stroke outline (the promise) ---


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dense_polylines(max_pieces=4), strokes, budgets, st.booleans())
def test_stroke_outline_moves_less_than_budget(
    pl: tuple[list[float], list[float]], g: StrokeGeometry, budget: float, closed: bool
) -> None:
    xs, ys = pl
    s = stroke_simplifier(g, budget)
    assert s is not None
    out = simplify_xy_columns(xs, ys, closed, s, gate=False)
    if out is None:
        return
    qx, qy = out
    arc_tol = budget * 1e-3  # round pieces nearly exact: measure simplification alone
    before = stroke_subpaths([Subpath(_flat(xs, ys), closed)], g, arc_tol)
    after = stroke_subpaths([Subpath(_flat(qx, qy), closed)], g, arc_tol)
    assert _outline_distance(before, after) <= budget + 2 * arc_tol + 1e-9


def test_outline_oracle_sees_a_dropped_miter_spike() -> None:
    """The outline check catches a vertex whose miter would be lost."""
    g = StrokeGeometry(4.0, join=LineJoin.MITER, miter_limit=10.0)
    a = [0.0, 0.0, 10.0, 0.0, 10.0, 0.0001, 20.0, 0.0001]
    b = [0.0, 0.0, 20.0, 0.0001]
    da = stroke_subpaths([Subpath([0.0, 0.0, 10.0, 0.0, 10.0, 3.0], False)], g, 0.01)
    db = stroke_subpaths([Subpath([0.0, 0.0, 10.0, 3.0], False)], g, 0.01)
    assert _outline_distance(da, db) > 1.0
    assert (
        _outline_distance(
            stroke_subpaths([Subpath(a, False)], g, 0.01),
            stroke_subpaths([Subpath(b, False)], g, 0.01),
        )
        < 0.01
    )


# --- examples ---


def _simplify(
    xs: list[float], ys: list[float], g: StrokeGeometry | None = None, budget: float = 0.05
) -> tuple[list[float], list[float]]:
    s = stroke_simplifier(g or StrokeGeometry(1.0), budget)
    assert s is not None
    out = simplify_xy_columns(xs, ys, False, s, gate=False)
    return (xs, ys) if out is None else out


@pytest.mark.parametrize("join", list(LineJoin))
@pytest.mark.parametrize("cap", list(LineCap))
def test_collinear_points_collapse_to_the_endpoints(join: LineJoin, cap: LineCap) -> None:
    xs = [i * 0.37 for i in range(200)]
    ys = [2.0 + i * 0.11 for i in range(200)]
    qx, qy = _simplify(xs, ys, StrokeGeometry(3.0, cap, join))
    assert (qx, qy) == ([xs[0], xs[-1]], [ys[0], ys[-1]])


def test_repeated_points_only_become_a_zero_length_path() -> None:
    qx, qy = _simplify([5.0] * 40, [7.0] * 40)
    assert (qx, qy) == ([5.0, 5.0], [7.0, 7.0])


@pytest.mark.parametrize("join", list(LineJoin))
def test_a_spike_is_kept(join: LineJoin) -> None:
    xs = [float(i) for i in range(41)]
    ys = [0.0] * 41
    ys[20] = 0.2  # far beyond the corridor
    qx, qy = _simplify(xs, ys, StrokeGeometry(1.0, join=join))
    assert (20.0, 0.2) in set(zip(qx, qy, strict=True))
    assert len(qx) < 10


@pytest.mark.parametrize("join", list(LineJoin))
def test_doubling_back_is_kept(join: LineJoin) -> None:
    """A path that reverses along its own line: chord distance alone would drop the turn."""
    xs = [float(i) for i in range(21)] + [20.0 - i for i in range(1, 11)]
    ys = [0.0] * len(xs)
    qx, _ = _simplify(xs, ys, StrokeGeometry(1.0, join=join))
    assert 20.0 in qx
    assert qx[-1] == 10.0


def test_a_sharp_corner_keeps_its_neighbours_with_miter_joins() -> None:
    """The join at a corner stays exactly the same: its two segments are unchanged."""
    xs = [i * 0.1 for i in range(101)] + [10.0] * 100
    ys = [0.0] * 101 + [i * 0.1 for i in range(1, 101)]
    qx, qy = _simplify(xs, ys, StrokeGeometry(2.0, join=LineJoin.MITER))
    pts = list(zip(qx, qy, strict=True))
    k = pts.index((10.0, 0.0))
    assert pts[k - 1] == (xs[99], ys[99])
    assert pts[k + 1] == (xs[101], ys[101])
    assert len(pts) == 5


def test_smooth_dense_data_shrinks_a_lot() -> None:
    n = 20_000
    xs = [944.0 * i / (n - 1) for i in range(n)]
    ys = [400.0 * math.sin(2 * math.pi * 5 * i / (n - 1)) for i in range(n)]
    for join in LineJoin:
        qx, _ = _simplify(xs, ys, StrokeGeometry(1.5, join=join))
        assert len(qx) < n // 20


def test_noisy_data_is_mostly_kept() -> None:
    """Consecutive points that are not near-collinear: little to drop (documented)."""
    rng = random.Random(7)  # noqa: S311 - test data
    xs = [i * 0.1 for i in range(2000)]
    ys = [rng.gauss(0.0, 3.0) for _ in range(2000)]
    qx, _ = _simplify(xs, ys, StrokeGeometry(1.5))
    assert len(qx) > 1800


def test_never_grows_and_a_second_pass_stays_close() -> None:
    rng = random.Random(3)  # noqa: S311 - test data
    n = 3000
    xs = [i * 0.05 for i in range(n)]
    ys = [10 * math.sin(i * 0.01) + rng.uniform(-0.01, 0.01) for i in range(n)]
    s = stroke_simplifier(StrokeGeometry(1.0), 0.05)
    assert s is not None
    once = simplify_xy_columns(xs, ys, False, s, gate=False)
    assert once is not None
    twice = simplify_xy_columns(*once, False, s, gate=False) or once
    assert len(twice[0]) <= len(once[0]) < n
    d = _hausdorff_polylines(_flat(xs, ys), _flat(*twice), False)
    assert d <= 2 * s.eps


def test_deterministic() -> None:
    rng = random.Random(11)  # noqa: S311 - test data
    xs = [i * 0.01 for i in range(5000)]
    ys = [math.sin(i * 0.002) + rng.uniform(-1e-3, 1e-3) for i in range(5000)]
    s = stroke_simplifier(StrokeGeometry(2.0, join=LineJoin.BEVEL), 0.05)
    assert s is not None
    assert simplify_xy_columns(xs, ys, False, s) == simplify_xy_columns(list(xs), ys, False, s)


def test_dashed_strokes_are_not_simplified() -> None:
    assert stroke_simplifier(StrokeGeometry(1.0, dash=(2.0, 1.0)), 0.05) is None


def test_gates() -> None:
    s = stroke_simplifier(StrokeGeometry(1.0), 0.05)
    assert s is not None
    short = [float(i) for i in range(MIN_VERTICES - 1)]
    assert simplify_xy_columns(short, [0.0] * len(short), False, s) is None
    sparse = [2.5 * i for i in range(100)]  # 2.5 px segments: little to gain
    assert simplify_xy_columns(sparse, [0.0] * 100, False, s) is None
    dense = [0.1 * i for i in range(100)]
    assert simplify_xy_columns(dense, [0.0] * 100, False, s) == ([0.0, 9.9], [0.0, 0.0])


# --- through lower() ---


def _sine_canvas(n: int, stroke: pw.Stroke) -> pw.Canvas:
    c = pw.Canvas(100, 60, background="white")
    xs = array("d", (5 + 90 * i / (n - 1) for i in range(n)))
    ys = array("d", (30 - 20 * math.sin(2 * math.pi * 2 * i / (n - 1)) for i in range(n)))
    c.polylines(xs, ys, [n], fill="none", stroke=stroke)
    return c


def _counts(dl: DisplayList) -> dict[str, int]:
    """Vertex counts of the ops in a display list (Polylines and FillPolygons)."""
    out: dict[str, int] = {}
    for op in dl.decode():
        xy = getattr(op, "xy", None)
        if xy is not None:
            out[op.name] = out.get(op.name, 0) + len(xy) // 2
    return out


def test_polylines_op_is_simplified() -> None:
    n = 5000
    doc = _sine_canvas(n, pw.Stroke("black", width=1.0)).document
    (op,) = [o for o in lower(doc).decode() if isinstance(o, Polylines)]
    assert sum(op.counts) < n // 10
    assert len(op.counts) == 1


def test_batch_items_stay_aligned() -> None:
    """Short polylines are kept as they are, long ones shrink; per-item colors still line up."""
    xs: list[float] = []
    ys: list[float] = []
    counts = [3, 400, 0, 1, 2, 500, 5]
    for k in counts:
        xs += [10.0 + 0.2 * i for i in range(k)]
        ys += [20.0 + 0.1 * i for i in range(k)]
    colors = bytes(range(4 * len(counts)))
    c = pw.Canvas(200, 200)
    c.polylines(xs, ys, counts, fill="none", stroke=colors, stroke_width=1.0)
    (op,) = [o for o in lower(c.document).decode() if isinstance(o, Polylines)]
    assert list(op.counts) == [3, 2, 0, 1, 2, 2, 5]


def test_dashed_and_short_geometry_unchanged() -> None:
    n = 500
    plain = _sine_canvas(n, pw.Stroke("black", width=1.0))
    dashed = _sine_canvas(n, pw.Stroke("black", width=1.0, dash=(3.0, 2.0)))
    assert _counts(lower(dashed.document)) == _counts(
        _without_simplification(lambda: lower(dashed.document))
    )
    assert _counts(lower(plain.document)) != _counts(
        _without_simplification(lambda: lower(plain.document))
    )


def _without_simplification[T](f: Callable[[], T]) -> T:
    old = simp_mod.GATE_LENGTH
    simp_mod.GATE_LENGTH = -1.0  # every polyline counts as sparse: nothing is simplified
    try:
        return f()
    finally:
        simp_mod.GATE_LENGTH = old


@pytest.mark.parametrize(
    "kind",
    ["batch_native", "batch_fallback_fill", "polyline", "polygon", "path", "transformed"],
)
def test_render_differs_by_at_most_the_tolerance(kind: str) -> None:
    """Reference renders with and without simplification agree within the tolerance.

    The outline moves by at most 0.05 px (half the default tolerance), so no
    pixel's coverage changes by more than that times the length of outline in
    it (at most about 1.5 px for these gently curving lines), and the total
    coverage by at most 0.05 times the outline's length.
    """
    n = 2000
    xs = [5 + 90 * i / (n - 1) for i in range(n)]
    ys = [30 - 20 * math.sin(2 * math.pi * 2 * i / (n - 1)) for i in range(n)]
    pts = [pw.Point(x, y) for x, y in zip(xs, ys, strict=True)]
    stroke = pw.Stroke("black", width=1.3)
    c = pw.Canvas(100, 60, background="white")
    if kind == "batch_native":
        c.polylines(xs, ys, [n], fill="none", stroke="black", stroke_width=1.3)
    elif kind == "batch_fallback_fill":
        c.polylines(xs, ys, [n], fill="#3366cc80", stroke="black", stroke_width=1.3)
    elif kind == "polyline":
        c.polyline(pts, fill="none", stroke=stroke)
    elif kind == "polygon":
        c.polygon(pts, fill="#3366cc", stroke=pw.Stroke("black", width=0.7, join="bevel"))
    elif kind == "path":
        segs = [("L", x, y) for x, y in zip(xs, ys, strict=True)]
        path = pw.Path([("M", xs[0], ys[0]), *segs[1:], ("Z",)])
        c.path(path, fill="#3366cc", stroke=pw.Stroke("black", width=2.0, join="round"))
    else:
        with c.group(transform=pw.Affine.rotate(10) @ pw.Affine.scale(1.0, 0.5)):
            c.polyline(pts, fill="none", stroke=pw.Stroke("black", width=2.0, cap="square"))
    doc = c.document
    be = ReferenceBackend()
    a = pw.render(doc, backend=be)
    b = _without_simplification(lambda: pw.render(doc, backend=be))
    assert _counts(lower(doc)) != _counts(_without_simplification(lambda: lower(doc)))
    ma = memoryview(a).tobytes()
    mb = memoryview(b).tobytes()
    rgb = [abs(x - y) for x, y in zip(ma, mb, strict=True)]
    assert max(rgb) <= math.ceil(255 * 0.05 * 1.5)
    assert sum(rgb) / 3 <= 255 * 0.05 * 2 * 600  # both sides of ~300 px of outline


@pytest.mark.parametrize("join", ["miter", "round", "bevel"])
def test_native_and_fallback_polylines_simplify_alike(join: str) -> None:
    """The Polylines op and its FillPolygons fallback drop the same vertices."""
    n = 3000
    xs = [5 + 90 * i / (n - 1) for i in range(n)]
    ys = [30 - 20 * math.sin(2 * math.pi * 2 * i / (n - 1)) for i in range(n)]
    c = pw.Canvas(100, 60, background="white")
    c.polylines(xs, ys, [n], fill="none", stroke=pw.Stroke("black", width=1.7, join=join))
    doc = c.document
    (op,) = [o for o in lower(doc).decode() if isinstance(o, Polylines)]
    centerline = [float(v) for v in op.xy]
    g = StrokeGeometry(1.7, join=LineJoin(join))
    expected = stroke_subpaths([Subpath(centerline, False)], g, 0.05)
    (fb,) = [o for o in lower(doc, supported_ops={"FillPolygons"}).decode()]
    assert isinstance(fb, FillPolygons)
    got = [float(v) for v in fb.xy]
    assert len(got) == sum(len(p) for p in expected)  # the same pieces from the same vertices
    flat = [v for p in expected for v in p]
    assert max(abs(a - b) for a, b in zip(got, flat, strict=True)) < 1e-3
