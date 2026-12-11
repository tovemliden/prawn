"""Coverage invariants of the reference rasterizer's shape kernels (DESIGN.md 6, 9.1).

Kernels emit (row, x0, x1, coverage) spans into a sink; ``CoverageGrid``
records float coverage, so the area checks here are exact up to float
rounding, independent of 8-bit quantization.
"""

import math
import random
import time

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from rasterchecks import CoverageGrid, shoelace

from prawn.backends.reference import circle, rect, scanline

NONZERO, EVENODD = 0, 1
EPS = 1e-9

frac = st.floats(min_value=-5.0, max_value=45.0, allow_nan=False)
size = st.floats(min_value=0.0, max_value=30.0, allow_nan=False)


def square(x0: float, y0: float, x1: float, y1: float, *, ccw: bool = False) -> list[float]:
    pts = [x0, y0, x1, y0, x1, y1, x0, y1]
    if ccw:
        pts = [x0, y0, x0, y1, x1, y1, x1, y0]
    return pts


def clipped_area(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> float:
    return max(0.0, min(x1, w) - max(x0, 0.0)) * max(0.0, min(y1, h) - max(y0, 0.0))


# --- polygons (sparse scanline, exact area) ---


@settings(deadline=None)
@given(frac, frac, size, size, st.sampled_from([NONZERO, EVENODD]), st.booleans())
def test_axis_aligned_rect_polygon_area_is_exact(
    x: float, y: float, w: float, h: float, rule: int, ccw: bool
) -> None:
    g = CoverageGrid(40, 40)
    scanline.fill_polygon(g, [square(x, y, x + w, y + h, ccw=ccw)], rule)
    assert g.total() == pytest.approx(clipped_area(x, y, x + w, y + h, 40, 40), abs=EPS * 1e3)


def star_polygon(rng: random.Random, n: int, cx: float, cy: float, rmax: float) -> list[float]:
    """A simple polygon, star-shaped around (cx, cy): one vertex per angular sector,
    so consecutive vertices are less than pi apart (a triangle is always simple)."""
    step = 2 * math.pi / n
    angles = [k * step + rng.uniform(0, 0.95 * step) for k in range(n)]
    pts: list[float] = []
    for a in angles:
        r = rng.uniform(0.2 * rmax, rmax)
        pts += [cx + r * math.cos(a), cy + r * math.sin(a)]
    return pts


@settings(deadline=None, max_examples=60)
@given(st.integers(0, 10**9), st.integers(3, 40), st.sampled_from([NONZERO, EVENODD]))
def test_simple_polygon_area_equals_shoelace(seed: int, n: int, rule: int) -> None:
    rng = random.Random(seed)  # noqa: S311 - test data
    pts = star_polygon(rng, n, rng.uniform(15, 25), rng.uniform(15, 25), rng.uniform(1, 14))
    g = CoverageGrid(40, 40)
    scanline.fill_polygon(g, [pts], rule)
    assert g.total() == pytest.approx(abs(shoelace(pts)), rel=1e-9, abs=1e-9)


def pentagram(cx: float, cy: float, big_r: float) -> list[float]:
    pts: list[float] = []
    for k in range(5):
        a = -math.pi / 2 + k * 4 * math.pi / 5  # every second vertex of a pentagon
        pts += [cx + big_r * math.cos(a), cy + big_r * math.sin(a)]
    return pts


def test_pentagram_nonzero_vs_evenodd() -> None:
    big_r = 18.0
    r_in = big_r * math.cos(2 * math.pi / 5) / math.cos(math.pi / 5)
    star = 5 * big_r * r_in * math.sin(math.pi / 5)
    inner = 2.5 * r_in * r_in * math.sin(2 * math.pi / 5)
    for rule, expected in ((NONZERO, star), (EVENODD, star - inner)):
        g = CoverageGrid(40, 40)
        scanline.fill_polygon(g, [pentagram(20.3, 20.1, big_r)], rule)
        # Exact, the five crossings included.
        assert g.total() == pytest.approx(expected, abs=1e-9)
    nz, eo = CoverageGrid(40, 40), CoverageGrid(40, 40)
    scanline.fill_polygon(nz, [pentagram(20.3, 20.1, big_r)], NONZERO)
    scanline.fill_polygon(eo, [pentagram(20.3, 20.1, big_r)], EVENODD)
    assert nz.at(20, 20) == pytest.approx(1.0)  # the center: winding 2
    assert eo.at(20, 20) == 0.0


@pytest.mark.parametrize(
    ("ccw2", "rule", "expected"),
    [
        (False, NONZERO, 100 + 100 - 25),  # same direction: union
        (False, EVENODD, 100 + 100 - 50),  # overlap (winding 2) is a hole
        (True, NONZERO, 100 + 100 - 50),  # opposite: overlap has winding 0
        (True, EVENODD, 100 + 100 - 50),
    ],
)
def test_overlapping_squares(ccw2: bool, rule: int, expected: float) -> None:
    a = square(2.25, 2.5, 12.25, 12.5)
    b = square(7.25, 7.5, 17.25, 17.5, ccw=ccw2)
    g = CoverageGrid(20, 20)
    scanline.fill_polygon(g, [a, b], rule)
    assert g.total() == pytest.approx(expected, abs=EPS)
    overlap_px = g.at(10, 10)
    assert overlap_px == (1.0 if (rule == NONZERO and not ccw2) else 0.0)


def test_pixel_exact_tiny_scenes() -> None:
    g = CoverageGrid(3, 2)
    scanline.fill_polygon(g, [square(0.5, 0.0, 2.25, 1.0)], NONZERO)
    assert g.grid() == [[0.5, 1.0, 0.25], [0.0, 0.0, 0.0]]
    # a right triangle covering the lower-left half of pixel (0, 0)
    g = CoverageGrid(2, 2)
    scanline.fill_polygon(g, [[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]], NONZERO)
    assert g.grid() == [[0.5, 0.0], [0.0, 0.0]]
    # a triangle spanning two pixels: (0,0) (2,0) (0,1); areas 0.75 and 0.25
    g = CoverageGrid(2, 1)
    scanline.fill_polygon(g, [[0.0, 0.0, 2.0, 0.0, 0.0, 1.0]], NONZERO)
    assert g.grid() == [[0.75, 0.25]]


def test_degenerate_contours_draw_nothing() -> None:
    g = CoverageGrid(10, 10)
    scanline.fill_polygon(g, [[1.0, 1.0, 5.0, 5.0]], NONZERO)  # two vertices
    scanline.fill_polygon(g, [[1.0, 1.0, 5.0, 1.0, 9.0, 1.0]], NONZERO)  # collinear, zero area
    scanline.fill_polygon(g, [square(3, 3, 3, 8)], NONZERO)  # zero width
    scanline.fill_polygon(g, [], NONZERO)
    assert g.total() == 0.0


def test_huge_and_off_canvas_polygons_are_cheap() -> None:
    t0 = time.perf_counter()
    g = CoverageGrid(30, 20)
    scanline.fill_polygon(g, [square(-3e38, -3e38, 3e38, 3e38)], NONZERO)
    assert g.total() == pytest.approx(600.0)
    g = CoverageGrid(30, 20)
    scanline.fill_polygon(g, [[-1e30, -1e30, 1e30, 5.5, -1e30, 1e30]], EVENODD)
    assert g.total() == pytest.approx(600.0)  # the triangle contains the canvas
    g = CoverageGrid(30, 20)
    scanline.fill_polygon(g, [square(1e6, 1e6, 2e6, 2e6), square(-50, 5, -10, 9)], NONZERO)
    scanline.fill_polygon(g, [square(5, 1e7, 9, 2e7)], NONZERO)
    assert g.total() == 0.0
    # tall thin sliver crossing the whole canvas far to the left: winding still counts
    g = CoverageGrid(30, 20)
    scanline.fill_polygon(g, [[-1e9, -1e9, 10.0, 0.0, -1e9, 1e9]], NONZERO)
    assert g.total() > 0
    assert time.perf_counter() - t0 < 2.0


def test_subpixel_polygon() -> None:
    g = CoverageGrid(4, 4)
    scanline.fill_polygon(g, [square(1.1, 2.3, 1.15, 2.32)], NONZERO)
    assert g.total() == pytest.approx(0.05 * 0.02, rel=1e-6)
    assert g.spans == 1


def test_band_of_rows_only() -> None:
    g = CoverageGrid(10, 10, y_lo=3, y_hi=6)
    scanline.fill_polygon(g, [square(0.5, 0.5, 9.5, 9.5)], NONZERO)
    assert g.total() == pytest.approx(3 * 9.0)


@pytest.mark.parametrize("dx", [0.0, 0.3, 0.71])
def test_crossings_are_exact(dx: float) -> None:
    # A bow tie: two triangles meeting at a crossing. Area = 2 * (10 * 5 / 2),
    # and the crossing pixel row gets its exact share.
    g = CoverageGrid(20, 20)
    bow = [2.0 + dx, 2.3, 12.0 + dx, 12.3, 12.0 + dx, 2.3, 2.0 + dx, 12.3]
    scanline.fill_polygon(g, [bow], NONZERO)
    assert g.total() == pytest.approx(50.0, abs=1e-9)
    # Each triangle is 5 - |y - 7.3| wide at y; row 7 holds the crossing.
    row7 = sum(g.at(i, 7) for i in range(20))
    assert row7 == pytest.approx(2 * (5 - (0.3**2 + 0.7**2) / 2), abs=1e-9)


def test_aliased_polygon_samples_pixel_centers() -> None:
    g = CoverageGrid(5, 5)
    scanline.fill_polygon(g, [square(0.4, 0.6, 2.6, 2.4)], NONZERO, antialias=False)
    assert g.grid() == [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    g = CoverageGrid(40, 40)
    scanline.fill_polygon(g, [pentagram(20.3, 20.1, 18)], EVENODD, antialias=False)
    assert g.at(20, 20) == 0.0
    assert g.at(20, 5) == 1.0
    assert set(g.cov) == {0.0, 1.0}


def test_aliased_huge_polygon() -> None:
    g = CoverageGrid(7, 3)
    scanline.fill_polygon(g, [square(-1e30, -1e30, 1e30, 1e30)], NONZERO, antialias=False)
    assert g.total() == 21.0


# --- circles (analytic) ---


@settings(deadline=None)
@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.floats(0.01, 18.0))
def test_disc_area_is_pi_r_squared(fx: float, fy: float, r: float) -> None:
    g = CoverageGrid(40, 40)
    circle.fill_disc(g, 20 + fx, 20 + fy, r)
    assert g.total() == pytest.approx(math.pi * r * r, rel=1e-9, abs=1e-12)


def test_disc_cells_match_numeric_integration() -> None:
    cx, cy, r = 3.3, 2.7, 2.2
    g = CoverageGrid(6, 6)
    circle.fill_disc(g, cx, cy, r)
    n = 400
    for y in range(6):
        for x in range(6):
            inside = 0
            for i in range(n):  # midpoint rule in x, exact chord in y
                u = x + (i + 0.5) / n - cx
                if abs(u) < r:
                    s = math.sqrt(r * r - u * u)
                    inside += max(0.0, min(y + 1, cy + s) - max(y, cy - s))
            assert g.at(x, y) == pytest.approx(inside / n, abs=2e-4)


def test_large_circle_is_accurate() -> None:
    # A circle of radius 1e6 whose edge crosses the canvas: the boundary is
    # nearly straight, so the coverage of each pixel is close to the area
    # under a line; cancellation must not swamp it.
    r = 1e6
    g = CoverageGrid(8, 8)
    circle.fill_disc(g, 4.0, 4.5 + r, r)  # the top of the circle at y = 4.5
    for x in range(8):
        assert g.at(x, 3) == 0.0
        assert g.at(x, 4) == pytest.approx(0.5, abs=1e-5)
        assert g.at(x, 5) == 1.0


@settings(deadline=None)
@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.floats(0.0, 15.0), st.floats(0.01, 8.0))
def test_ring_area(fx: float, fy: float, r: float, w: float) -> None:
    g = CoverageGrid(40, 40)
    r_in, r_out = r - w / 2, r + w / 2
    circle.fill_ring(g, 20 + fx, 20 + fy, r_in, r_out)
    expected = math.pi * (r_out * r_out - max(r_in, 0.0) ** 2)
    assert g.total() == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_off_canvas_and_huge_circles_are_cheap() -> None:
    t0 = time.perf_counter()
    g = CoverageGrid(20, 10)
    circle.fill_disc(g, -100.0, 5.0, 50.0)
    circle.fill_disc(g, 5.0, 1e30, 1e20)
    circle.fill_ring(g, 5.0, 5.0, 1e30, 2e30)  # the canvas is in the hole
    assert g.total() == 0.0
    circle.fill_disc(g, 5.0, 5.0, 3e38)
    assert g.total() == pytest.approx(200.0)
    g = CoverageGrid(20, 10)
    circle.fill_ring(g, 0.0, 0.0, 1e7, 1e7 + 5)
    assert g.total() == 0.0
    assert time.perf_counter() - t0 < 2.0


def test_circle_clipped_by_canvas_edge() -> None:
    g = CoverageGrid(20, 20)
    circle.fill_disc(g, 0.0, 10.0, 5.0)  # half the disc is left of x = 0
    assert g.total() == pytest.approx(math.pi * 25 / 2, rel=1e-9)


def test_aliased_circle() -> None:
    g = CoverageGrid(4, 4)
    circle.fill_disc(g, 2.0, 2.0, 2.0, antialias=False)
    assert g.grid() == [
        [0.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 0.0],
    ]
    g = CoverageGrid(7, 7)
    circle.fill_ring(g, 3.5, 3.5, 1.0, 3.0, antialias=False)
    assert g.at(3, 3) == 0.0
    assert g.at(3, 1) == 1.0
    assert g.at(0, 0) == 0.0


# --- rects (exact, axis-aligned) ---


@settings(deadline=None)
@given(frac, frac, size, size)
def test_rect_area_is_exact(x: float, y: float, w: float, h: float) -> None:
    g = CoverageGrid(40, 40)
    rect.fill_rect(g, x, y, x + w, y + h)
    assert g.total() == pytest.approx(clipped_area(x, y, x + w, y + h, 40, 40), abs=400 * 1e-9)


@settings(deadline=None)
@given(frac, frac, size, size, st.floats(0.0, 6.0), st.floats(0.0, 6.0))
def test_frame_area_is_exact(x: float, y: float, w: float, h: float, wx: float, wy: float) -> None:
    assume(wx > 0 or wy > 0)
    g = CoverageGrid(40, 40)
    outer = (x - wx / 2, y - wy / 2, x + w + wx / 2, y + h + wy / 2)
    inner = (x + wx / 2, y + wy / 2, x + w - wx / 2, y + h - wy / 2)
    rect.fill_frame(g, outer, inner)
    expected = clipped_area(*outer, 40, 40)
    if inner[2] > inner[0] and inner[3] > inner[1]:
        expected -= clipped_area(*inner, 40, 40)
    # Pixels with coverage <= 1e-9 (COVERAGE_EPS) are not painted.
    assert g.total() == pytest.approx(expected, abs=400 * 1e-9)


def test_rect_pixels() -> None:
    g = CoverageGrid(4, 3)
    rect.fill_rect(g, 0.5, 0.25, 2.75, 2.0)
    assert g.grid() == [
        [0.375, 0.75, 0.5625, 0.0],
        [0.5, 1.0, 0.75, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    g = CoverageGrid(4, 3)
    rect.fill_rect(g, 1.25, 1.25, 1.75, 1.5)  # inside one pixel
    assert g.grid()[1] == [0.0, 0.125, 0.0, 0.0]


def test_aliased_rect_and_frame() -> None:
    g = CoverageGrid(5, 5)
    rect.fill_rect(g, 0.4, 0.4, 2.6, 1.4, antialias=False)
    assert g.total() == 3.0
    g = CoverageGrid(5, 5)
    rect.fill_frame(g, (0.0, 0.0, 5.0, 5.0), (1.0, 1.0, 4.0, 4.0), antialias=False)
    assert g.total() == 16.0
    assert g.at(2, 2) == 0.0


def test_huge_rect() -> None:
    g = CoverageGrid(10, 10)
    rect.fill_rect(g, -3e38, 2.5, 3e38, 3e38)
    assert g.total() == pytest.approx(75.0)
    assert g.spans == 8  # one span per row
