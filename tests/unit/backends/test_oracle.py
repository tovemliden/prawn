"""The reference rasterizer's kernels against slow independent oracles (oracle.py).

The reference backend is the oracle for every other backend, so it is
checked here pixel by pixel, not only by totals: random polygons (simple,
self-intersecting, several contours, both fill rules), vertices on pixel
and 1/16 boundaries, slivers, off-canvas geometry, discs, rings,
rectangles and strokes from the lowering pipeline.
"""

import math
import random

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from oracle import (
    disc_coverage,
    polygon_coverage,
    polygon_sampled,
    supersampled,
)
from rasterchecks import CoverageGrid

import prawn as pw
from prawn.backends.reference import circle, rect, scanline
from prawn.lower import lower
from prawn.lower.displaylist import FillPolygons

W = H = 10
EXACT = 1e-8  # float rounding plus COVERAGE_EPS (1e-9) at both ends

# Coordinates on the 1/16 grid (pixel boundaries and ties), a bit beyond the canvas.
grid_coord = st.integers(-24, 16 * W + 24).map(lambda k: k / 16)
free_coord = st.floats(-3.0, W + 3.0, allow_nan=False, allow_infinity=False)
coord = st.one_of(grid_coord, free_coord)
points = st.lists(st.tuples(coord, coord), min_size=3, max_size=7)
contours = st.lists(points.map(lambda ps: [v for p in ps for v in p]), min_size=1, max_size=3)
rules = st.sampled_from([scanline.NONZERO, scanline.EVENODD])


def reference(cs: list[list[float]], rule: int, **kw: int) -> list[float]:
    g = CoverageGrid(W, H, **kw)
    scanline.fill_polygon(g, cs, rule)
    return g.cov


def assert_close(got: list[float], want: list[float], tol: list[float], what: str) -> None:
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        x, y = k % W, k // W
        assert abs(g - w) <= tol[y], f"{what}: pixel ({x}, {y}) got {g!r}, oracle {w!r}"


# --- the oracle itself ---


def test_exact_oracle_agrees_with_supersampling() -> None:
    # A self-intersecting star and an overlapping second contour, both rules.
    cs = [
        [1.1, 1.3, 8.7, 6.2, 2.2, 8.9, 5.1, 0.4, 8.3, 8.1],
        [3.3, 3.1, 7.6, 3.4, 6.9, 7.7],
    ]
    for evenodd in (False, True):
        exact = polygon_coverage(cs, evenodd, W, H)
        approx = supersampled(cs, evenodd, W, H, n=48)
        for e, a in zip(exact, approx, strict=True):
            assert e == pytest.approx(a, abs=0.05)
        assert math.fsum(exact) == pytest.approx(math.fsum(approx), abs=0.05)


def test_disc_oracle_sums_to_pi_r_squared() -> None:
    cov = disc_coverage(4.3, 5.1, 3.7, W, H)
    assert math.fsum(cov) == pytest.approx(math.pi * 3.7**2, rel=1e-12)


# --- polygons ---


@settings(deadline=None, max_examples=300)
@given(contours, rules)
@example([[0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0]], scanline.NONZERO)
@example([[2.0, 2.0, 8.0, 8.0, 8.0, 2.0, 2.0, 8.0]], scanline.EVENODD)  # bow tie
@example([[5.0, 0.0, 5.0625, 10.0, 4.9375, 10.0]], scanline.NONZERO)  # sliver
@example(
    [[1.0, 1.0, 9.0, 9.0, 1.0, 9.0, 9.0, 1.0, 5.0, 5.0]], scanline.NONZERO
)  # crossing at a vertex
@example([[3.0, 3.0, 7.0, 3.0, 7.0, 7.0, 3.0, 7.0]] * 2, scanline.EVENODD)  # coincident
def test_polygon_coverage_matches_exact_oracle(cs: list[list[float]], rule: int) -> None:
    # Exact everywhere, also where edges cross: sub-bands are cut at every crossing.
    got = reference(cs, rule)
    want = polygon_coverage(cs, rule == scanline.EVENODD, W, H)
    assert_close(got, want, [EXACT] * H, "exact")


def test_near_horizontal_crossings_are_exact() -> None:
    # Found by the conformance property "evenodd never covers more than
    # nonzero": near-horizontal edges crossing inside one pixel row were
    # ordered per 1/16-row piece, off by up to 10/255 in pixel (6, 0).
    cs = [[34.0, 0.0, 8.0, 0.0, 0.0, 5.0, 9.0, 0.0, 0.0, 0.75]]
    for rule in (scanline.NONZERO, scanline.EVENODD):
        g = CoverageGrid(40, 6)
        scanline.fill_polygon(g, cs, rule)
        want = polygon_coverage(cs, rule == scanline.EVENODD, 40, 6)
        for k, (a, b) in enumerate(zip(g.cov, want, strict=True)):
            assert abs(a - b) <= EXACT, (k % 40, k // 40, a, b)
    assert polygon_coverage(cs, False, 40, 6)[6] * 255 == pytest.approx(130.25, abs=0.01)


@settings(deadline=None, max_examples=150)
@given(st.integers(2, 40), st.integers(0, 2**32 - 1), rules)
def test_many_crossings_in_one_row_are_exact(n: int, seed: int, rule: int) -> None:
    # A zigzag of n near-horizontal edges inside one or two rows crosses itself
    # O(n^2) times; every sub-band between crossings must still be exact.
    rng = random.Random(seed)  # noqa: S311 - test data, not cryptography
    pts = [v for _ in range(n) for v in (rng.uniform(0, W), rng.uniform(4.0, 5.5))]
    got = reference([pts], rule)
    want = polygon_coverage([pts], rule == scanline.EVENODD, W, H)
    assert_close(got, want, [EXACT] * H, f"zigzag {n}")


@settings(deadline=None, max_examples=200)
@given(contours, rules, st.integers(0, H - 1), st.integers(1, H))
def test_band_rows_are_bitwise_identical_to_full_render(
    cs: list[list[float]], rule: int, lo: int, n: int
) -> None:
    # threads=N renders horizontal bands; each band must produce exactly the
    # floats of the full-canvas render, or the output depends on N.
    hi = min(H, lo + n)
    full = reference(cs, rule)
    band = reference(cs, rule, y_lo=lo, y_hi=hi)
    assert band[lo * W : hi * W] == full[lo * W : hi * W]


@settings(deadline=None, max_examples=300)
@given(contours, rules)
@example([[0.5, 0.5, 2.5, 0.5, 2.5, 2.5, 0.5, 2.5]], scanline.NONZERO)  # edges on centers
@example([[0.0, 0.5, 10.0, 0.5, 10.0, 1.5, 0.0, 1.5]], scanline.EVENODD)
def test_aliased_polygon_matches_center_sampling(cs: list[list[float]], rule: int) -> None:
    g = CoverageGrid(W, H)
    scanline.fill_polygon(g, cs, rule, antialias=False)
    want = polygon_sampled(cs, rule == scanline.EVENODD, W, H)
    assert g.cov == want


@settings(deadline=None, max_examples=100)
@given(points, rules, st.integers(0, 15), st.integers(0, 15))
def test_area_invariant_under_subpixel_offsets(
    pts: list[tuple[float, float]], rule: int, kx: int, ky: int
) -> None:
    # Shifting a shape that stays on the canvas keeps its covered area.
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cs = [[v for x, y in pts for v in (x - min(xs) + 1, y - min(ys) + 1)]]
    if max(xs) - min(xs) > W - 3 or max(ys) - min(ys) > H - 3:
        return
    base = math.fsum(reference(cs, rule))
    moved = [[v + (kx if i % 2 == 0 else ky) / 16 + 0.013 for i, v in enumerate(cs[0])]]
    shifted = math.fsum(reference(moved, rule))
    assert shifted == pytest.approx(base, abs=1e-7)


@pytest.mark.parametrize(
    "cs",
    [
        [[-1e9, 4.25, 1e9, 4.75, 5.5, -1e9]],  # a long thin wedge through the canvas
        [[3.3, -1e12, 3.7, -1e12, 6.1, 1e12, 5.9, 1e12]],  # a slanted, very tall strip
    ],
)
def test_huge_coordinates_match_oracle(cs: list[list[float]]) -> None:
    for rule in (scanline.NONZERO, scanline.EVENODD):
        got = reference(cs, rule)
        want = polygon_coverage(cs, rule == scanline.EVENODD, W, H)
        assert_close(got, want, [1e-6] * H, "huge")


def test_ill_conditioned_huge_edge_is_clamped_by_its_midpoint() -> None:
    # The edge (-1e30, -3) -> (1e30, 12.3) is, on the canvas, a horizontal
    # line at y = 4.65 (x moves 1.3e29 per pixel of y). Below it the
    # triangle covers the canvas. Float x near the canvas is off by ~1e14,
    # so its pieces must be classified as left/right of the canvas robustly.
    cs = [[-1e30, -3.0, 1e30, 12.3, -1e30, 1e30]]
    for rule in (scanline.NONZERO, scanline.EVENODD):
        got = reference(cs, rule)
        want = [0.0] * (4 * W) + [0.35] * W + [1.0] * (5 * W)
        assert_close(got, want, [1e-9] * H, "ill-conditioned")


# --- discs and rings ---


@settings(deadline=None, max_examples=150)
@given(
    st.floats(-2.0, W + 2.0),
    st.floats(-2.0, H + 2.0),
    st.one_of(st.floats(0.01, 8.0), st.integers(1, 16).map(lambda k: k / 2)),
)
@example(5.0, 5.0, 0.5)
@example(5.0, 5.0, 5.0)
@example(0.0, 0.0, 1.0)
@example(0.0, 1.192092896e-07, 3.0)  # the oracle's asin form was off by 1e-8 here
def test_disc_matches_oracle(cx: float, cy: float, r: float) -> None:
    g = CoverageGrid(W, H)
    circle.fill_disc(g, cx, cy, r)
    want = disc_coverage(cx, cy, r, W, H)
    assert_close(g.cov, want, [1e-9 * max(1.0, r)] * H, f"disc {cx}, {cy}, {r}")


@settings(deadline=None, max_examples=150)
@given(
    st.floats(-2.0, W + 2.0),
    st.floats(-2.0, H + 2.0),
    st.floats(0.0, 7.0),
    st.floats(0.01, 6.0),
)
def test_ring_matches_oracle(cx: float, cy: float, r: float, w: float) -> None:
    r_in, r_out = r - w / 2, r + w / 2
    g = CoverageGrid(W, H)
    circle.fill_ring(g, cx, cy, r_in, r_out)
    outer = disc_coverage(cx, cy, r_out, W, H)
    inner = disc_coverage(cx, cy, r_in, W, H) if r_in > 0 else [0.0] * (W * H)
    want = [o - i for o, i in zip(outer, inner, strict=True)]
    assert_close(g.cov, want, [1e-9 * max(1.0, r_out)] * H, "ring")


@settings(deadline=None, max_examples=150)
@given(
    st.floats(-2.0, W + 2.0), st.floats(-2.0, H + 2.0), st.floats(0.0, 7.0), st.floats(0.01, 6.0)
)
def test_aliased_ring_matches_center_distance(cx: float, cy: float, r: float, w: float) -> None:
    r_in, r_out = r - w / 2, r + w / 2
    g = CoverageGrid(W, H)
    circle.fill_ring(g, cx, cy, r_in, r_out, antialias=False)
    for k, got in enumerate(g.cov):
        d = math.hypot(k % W + 0.5 - cx, k // W + 0.5 - cy)
        if min(abs(d - r_out), abs(d - r_in)) < 1e-9:
            continue  # on the boundary: either answer
        assert got == (1.0 if r_in <= d <= r_out else 0.0), (k % W, k // W, d)


# --- rectangles and frames vs the polygon oracle ---

box = st.tuples(coord, coord, st.floats(0.0, 8.0), st.floats(0.0, 8.0))


@settings(deadline=None, max_examples=200)
@given(box, st.floats(0.0, 4.0), st.floats(0.0, 4.0))
def test_frame_matches_polygon_oracle(
    b: tuple[float, float, float, float], wx: float, wy: float
) -> None:
    x, y, w, h = b
    outer = (x - wx / 2, y - wy / 2, x + w + wx / 2, y + h + wy / 2)
    inner = (x + wx / 2, y + wy / 2, x + w - wx / 2, y + h - wy / 2)
    g = CoverageGrid(W, H)
    rect.fill_frame(g, outer, inner)
    ox0, oy0, ox1, oy1 = outer
    cs = [[ox0, oy0, ox1, oy0, ox1, oy1, ox0, oy1]]
    if inner[2] > inner[0] and inner[3] > inner[1]:
        ix0, iy0, ix1, iy1 = inner
        cs.append([ix0, iy0, ix0, iy1, ix1, iy1, ix1, iy0])  # opposite direction: a hole
    want = polygon_coverage(cs, False, W, H)
    assert_close(g.cov, want, [EXACT] * H, "frame")
    a = CoverageGrid(W, H)
    rect.fill_frame(a, outer, inner, antialias=False)
    assert a.cov == polygon_sampled(cs, False, W, H)


# --- strokes: lowered outlines through the polygon fallback ---


@settings(deadline=None, max_examples=60)
@given(
    st.lists(st.tuples(free_coord, free_coord), min_size=2, max_size=5),
    st.floats(0.1, 3.0),
    st.sampled_from(["butt", "round", "square"]),
    st.sampled_from(["miter", "round", "bevel"]),
)
def test_stroke_outlines_match_oracle(
    pts: list[tuple[float, float]], width: float, cap: str, join: str
) -> None:
    c = pw.Canvas(W, H)
    c.polyline(pts, fill=None, stroke=pw.Stroke("black", width, cap=cap, join=join))
    dl = lower(c.document, supported_ops=frozenset({"FillPolygons"}))
    for op in dl.decode():
        assert isinstance(op, FillPolygons)
        for _, rule, cs in op.items():
            cs = [list(ct) for ct in cs]
            got = reference(cs, scanline.EVENODD if rule == "evenodd" else scanline.NONZERO)
            want = polygon_coverage(cs, rule == "evenodd", W, H)
            assert_close(got, want, [EXACT] * H, "stroke")
