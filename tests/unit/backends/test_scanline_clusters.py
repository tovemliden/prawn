"""Row clusters in the reference scanline (DESIGN.md 7.2): as exact as before, linear for strokes.

A pixel row is filled cluster by cluster: groups of edges whose column
extents in the row do not overlap, each cut into sub-bands only at its own
edge endpoints and entered with the winding number of the clusters to its
left. These tests compare that with the algorithm before clusters (every
sub-band of a row holds every edge spanning it; kept below, verbatim, as an
oracle), with the independent exact oracle, and count the per-edge work of
a long dense stroke, which no longer grows quadratically.
"""

import math
import random
from collections.abc import Generator
from contextlib import contextmanager
from itertools import pairwise
from unittest import mock

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from oracle import polygon_coverage
from rasterchecks import CoverageGrid

import strategies
from prawn.backends.reference import scanline
from prawn.backends.reference.scanline import (
    Edge,
    _edge_area,
    _edges,
    _emit_row,
    _pieces,
    _role,
)

W, H = 12, 6
SAME = 1e-9  # float rounding of the same exact area, summed in another order
EXACT = 1e-8  # against the independent oracle (as in test_oracle.py)
rules = st.sampled_from([scanline.NONZERO, scanline.EVENODD])


# --- the row loop before clusters, kept as an oracle ---


def unclustered_fill(sink: CoverageGrid, contours: list[list[float]], rule: int) -> list[int]:
    """Fill like the reference did before clusters; return the band sizes it processed."""
    edges = _edges(contours, float(sink.width), float(sink.y_lo), float(sink.y_hi))
    work: list[int] = []
    if edges:
        edges.sort(key=lambda e: e[0])
        _old_fill_coverage(sink, edges, rule == scanline.EVENODD, work)
    return work


def _old_fill_coverage(
    sink: CoverageGrid, edges: list[Edge], evenodd: bool, work: list[int]
) -> None:
    width = sink.width
    n = len(edges)
    y_end = min(sink.y_hi, math.ceil(max(e[1] for e in edges)))
    j = max(sink.y_lo, math.floor(edges[0][0]))
    i = 0
    active: list[Edge] = []
    while j < y_end:
        top = float(j)
        bottom = top + 1.0
        while i < n and edges[i][0] < bottom:
            active.append(edges[i])
            i += 1
        active = [e for e in active if e[1] > top]
        if not active:
            if i >= n:
                break
            j = max(j + 1, math.floor(edges[i][0]))
            continue
        cells: dict[int, float] = {}
        deltas: dict[int, float] = {}
        cuts = {top, bottom}
        for e in active:
            if e[0] > top:
                cuts.add(e[0])
            if e[1] < bottom:
                cuts.add(e[1])
        for a, b in pairwise(sorted(cuts)):
            band = [e for e in active if e[0] <= a and e[1] >= b]
            if band:
                work.append(len(band))
                _old_sub_band(a, b, band, evenodd, width, cells, deltas)
        _emit_row(sink, j, cells, deltas)
        j += 1


def _old_sub_band(
    a: float,
    b: float,
    band: list[Edge],
    evenodd: bool,
    width: int,
    cells: dict[int, float],
    deltas: dict[int, float],
) -> None:
    xs = _pieces(a, b, band)
    prev = xs[0]
    for cur in xs[1:]:
        if cur[1] < prev[1]:
            _old_crossing_band(a, b, band, xs, evenodd, width, cells, deltas)
            return
        prev = cur
    winding = 0
    inside = False
    for xa, xb, _, d in xs:
        winding += d
        now = (winding & 1) == 1 if evenodd else winding != 0
        if now != inside:
            _edge_area(xa, xb, (b - a) if now else -(b - a), width, cells, deltas)
            inside = now


def _old_crossing_band(
    a: float,
    b: float,
    band: list[Edge],
    xs: list[tuple[float, float, int, int]],
    evenodd: bool,
    width: int,
    cells: dict[int, float],
    deltas: dict[int, float],
) -> None:
    n = len(xs)
    h = b - a
    events: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    order = list(range(n))
    for i in range(1, n):
        xa_e, xb_e, _, d_e = xs[i]
        j = i - 1
        while j >= 0:
            f = order[j]
            xa_f, xb_f, _, d_f = xs[f]
            if xb_f <= xb_e:
                break
            gap = xa_e - xa_f
            y = a + h * (gap / (gap + (xb_f - xb_e)))
            events[i].append((y, -d_f))
            events[f].append((y, d_e))
            order[j + 1] = f
            j -= 1
        order[j + 1] = i
    winding = 0
    for i, (xa, xb, k, d) in enumerate(xs):
        role = _role(winding, d, evenodd)
        ev = events[i]
        if not ev:
            if role:
                _edge_area(xa, xb, role * h, width, cells, deltas)
            winding += d
            continue
        ev.sort()
        _, _, x0, y0, dx, dy, x_max, _ = band[k]
        w = winding
        top, x_top = a, xa
        for y, change in ev:
            w += change
            new_role = _role(w, d, evenodd)
            if new_role == role:
                continue
            if y > top:
                x = x0 + dx * ((y - y0) / dy)
                x = 0.0 if x < 0.0 else (x_max if x > x_max else x)
                if role:
                    _edge_area(x_top, x, role * (y - top), width, cells, deltas)
                top, x_top = y, x
            role = new_role
        if role and b > top:
            _edge_area(x_top, xb, role * (b - top), width, cells, deltas)
        winding += d


# --- helpers ---


@contextmanager
def every_row_clustered() -> Generator[None]:
    """Split every row with cuts into clusters, however small (CLUSTER_WORK = 0)."""
    with mock.patch.object(scanline, "CLUSTER_WORK", 0):
        yield


def clustered(cs: list[list[float]], rule: int, w: int = W, h: int = H, **kw: int) -> CoverageGrid:
    g = CoverageGrid(w, h, **kw)
    with every_row_clustered():
        scanline.fill_polygon(g, cs, rule)
    return g


def unclustered(
    cs: list[list[float]], rule: int, w: int = W, h: int = H, **kw: int
) -> CoverageGrid:
    g = CoverageGrid(w, h, **kw)
    unclustered_fill(g, cs, rule)
    return g


def assert_pixels(got: CoverageGrid, want: list[float], tol: float) -> None:
    for k, (a, b) in enumerate(zip(got.cov, want, strict=True)):
        assert abs(a - b) <= tol, f"pixel ({k % got.width}, {k // got.width}): {a!r} != {b!r}"


def comb(x0: float, x1: float, y_top: float, y_bottom: float, teeth: int) -> list[float]:
    """A comb: a bar from x0 to x1 below y_top, with teeth hanging down to y_bottom.

    Its top edge is one horizontal segment, so the rows it starts in hold
    its two ends in separate clusters whose summed direction changes at
    y_top: they must be filled as one.
    """
    pts = [x0, y_top, x1, y_top]
    step = (x1 - x0) / (2 * teeth - 1)
    mid = (y_top + y_bottom) / 2
    for k in range(2 * teeth - 1, 0, -1):
        right = x0 + k * step
        left = right - step
        y = y_bottom if k % 2 == 0 else mid
        pts += [right, y, left, y]
    pts += [x0, y_bottom]
    return pts


def quad_stroke(xy: list[float], hw: float) -> list[list[float]]:
    """A stroke as a stroker emits it: one positively oriented quad per segment,
    and a square at every inner vertex, all overlapping (fill nonzero)."""
    out: list[list[float]] = []
    pts = list(zip(xy[0::2], xy[1::2], strict=True))
    for (ax, ay), (bx, by) in pairwise(pts):
        dx, dy = bx - ax, by - ay
        n = math.hypot(dx, dy)
        if n == 0.0:
            continue
        nx, ny = -dy / n * hw, dx / n * hw
        out.append([ax + nx, ay + ny, bx + nx, by + ny, bx - nx, by - ny, ax - nx, ay - ny])
    for x, y in pts[1:-1]:
        out.append([x - hw, y - hw, x + hw, y - hw, x + hw, y + hw, x - hw, y + hw])
    return out


def walk(rng: random.Random, n: int, x0: float, x1: float, y: float, step: float) -> list[float]:
    """n points from x0 to x1 (x increasing), y a random walk reflected into [y - 2, y + 2]."""
    xy: list[float] = []
    lo, hi = y - 2.0, y + 2.0
    for k in range(n):
        xy += [x0 + (x1 - x0) * k / (n - 1), y]
        y += rng.uniform(-step, step)
        y = 2 * lo - y if y < lo else (2 * hi - y if y > hi else y)
    return xy


# --- same coverage as before clusters ---


@settings(deadline=None, max_examples=400, suppress_health_check=[HealthCheck.too_slow])
@given(strategies.raster_contours(W, H), rules)
# a horizontal top edge joins two clusters (the comb's ends), with a hole inside for evenodd
@example([comb(1.0, 11.0, 1.5, 4.5, 3), [5.0, 1.75, 7.0, 1.75, 6.0, 1.9]], scanline.EVENODD)
@example([comb(1.0, 11.0, 1.5, 4.5, 3), [5.0, 1.75, 7.0, 1.75, 6.0, 1.9]], scanline.NONZERO)
# the same, its ends on the canvas border and beyond it
@example([comb(-3.0, 15.0, 2.25, 5.5, 4), [0.0, 2.5, 12.0, 2.5, 6.0, 2.75]], scanline.EVENODD)
# extents that touch: x ranges [1, 2] and [2, 3] in one row
@example([[1.0, 0.5, 2.0, 1.0, 1.0, 1.5], [2.0, 0.25, 3.0, 0.5, 2.0, 0.75]], scanline.NONZERO)
# a contour leaving through a horizontal segment, entering another row's cluster
@example([[1.0, 0.0, 3.0, 0.5, 9.0, 0.5, 9.5, 0.0, 10.0, 2.0, 0.5, 2.0]], scanline.NONZERO)
def test_clusters_match_the_unclustered_rows(cs: list[list[float]], rule: int) -> None:
    want = unclustered(cs, rule)
    assert_pixels(clustered(cs, rule), want.cov, SAME)


@settings(deadline=None, max_examples=250, suppress_health_check=[HealthCheck.too_slow])
@given(strategies.raster_contours(W, H, far=False), rules)
@example([comb(1.0, 11.0, 1.5, 4.5, 3), [5.0, 1.75, 7.0, 1.75, 6.0, 1.9]], scanline.EVENODD)
@example([comb(-3.0, 15.0, 2.25, 5.5, 4), [0.0, 2.5, 12.0, 2.5, 6.0, 2.75]], scanline.NONZERO)
def test_clusters_match_the_exact_oracle(cs: list[list[float]], rule: int) -> None:
    want = polygon_coverage(cs, rule == scanline.EVENODD, W, H)
    assert_pixels(clustered(cs, rule), want, EXACT)


@settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.integers(0, 2**32 - 1),
    st.integers(3, 40),
    st.floats(0.1, 1.5),
    st.floats(0.05, 2.0),
    rules,
)
def test_overlapping_stroke_pieces(seed: int, n: int, hw: float, step: float, rule: int) -> None:
    # Many overlapping, positively oriented pieces in every row: the case
    # clusters are for. Also crosses the left and right canvas borders.
    rng = random.Random(seed)  # noqa: S311 - test data
    cs = quad_stroke(walk(rng, n, rng.uniform(-3, 4), rng.uniform(8, 15), H / 2, step), hw)
    want = unclustered(cs, rule)
    got = clustered(cs, rule)
    assert_pixels(got, want.cov, SAME)
    if n <= 15:  # the oracle is quadratic in the number of edges
        assert_pixels(got, polygon_coverage(cs, rule == scanline.EVENODD, W, H), EXACT)


@settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])
@given(strategies.raster_contours(W, H), rules, st.integers(0, H - 1), st.integers(1, H))
def test_bands_of_rows_compute_the_same_floats(
    cs: list[list[float]], rule: int, lo: int, size: int
) -> None:
    # threads=N renders bands of rows: clusters depend only on the row.
    hi = min(H, lo + size)
    full = clustered(cs, rule).cov
    band = clustered(cs, rule, y_lo=lo, y_hi=hi).cov
    assert band[lo * W : hi * W] == full[lo * W : hi * W]


@settings(deadline=None, max_examples=100)
@given(strategies.raster_contours(W, H), rules)
def test_rows_without_cuts_are_bitwise_one_sub_band(cs: list[list[float]], rule: int) -> None:
    # The native backends fill a row whose edges all span it as one
    # sub-band of every active edge (no clustering): that must be bit for
    # bit what the clusters compute, cell by cell and delta by delta.
    evenodd = rule == scanline.EVENODD
    edges = sorted(_edges(cs, float(W), 0.0, float(H)), key=lambda e: e[0])
    for j in range(H):
        top, bottom = float(j), float(j + 1)
        active = [e for e in edges if e[0] <= top and e[1] >= bottom]
        if len(active) != len([e for e in edges if e[0] < bottom and e[1] > top]):
            continue
        if not active:
            continue
        one: tuple[dict[int, float], dict[int, float]] = ({}, {})
        scanline._sub_band(top, bottom, active, 0, evenodd, W, *one)
        many: tuple[dict[int, float], dict[int, float]] = ({}, {})
        winding = 0
        for group, net in scanline._clusters(active, top, bottom):
            scanline._row_part(top, bottom, group, winding, evenodd, W, *many)
            winding += net
        assert one == many


def test_a_horizontal_segment_merges_the_clusters_it_joins() -> None:
    # Row 1 of the comb: its two ends start at y = 1.5 (one cluster each),
    # the triangle between them is a third. The triangle is entered with
    # winding 0 above 1.5 and 1 below: one cluster for all three.
    cs = [comb(1.0, 11.0, 1.5, 4.5, 3), [5.0, 1.25, 7.0, 1.25, 6.0, 1.9]]
    edges = sorted(_edges(cs, float(W), 0.0, float(H)), key=lambda e: e[0])
    active = [e for e in edges if e[0] < 2.0 and e[1] > 1.0]
    clusters = scanline._clusters(active, 1.0, 2.0)
    assert len(clusters) == 1
    # Without the comb, the triangle alone in row 1 is one cluster too; with
    # a second triangle to its right that does not overlap it, two.
    tri = [[5.0, 1.25, 7.0, 1.25, 6.0, 1.9], [8.0, 1.25, 9.0, 1.25, 8.5, 1.9]]
    edges = sorted(_edges(tri, float(W), 0.0, float(H)), key=lambda e: e[0])
    assert [len(g) for g, _ in scanline._clusters(edges, 1.0, 2.0)] == [2, 2]
    for rule in (scanline.NONZERO, scanline.EVENODD):
        evenodd = rule == scanline.EVENODD
        want = polygon_coverage(cs, evenodd, W, H)
        assert_pixels(clustered(cs, rule), want, EXACT)


def test_only_rows_with_enough_work_are_split(monkeypatch: pytest.MonkeyPatch) -> None:
    # (endpoints inside the row) x (active edges) <= CLUSTER_WORK: one
    # cluster, as without clusters; finding them would cost more.
    calls: list[int] = []
    real = scanline._clusters

    def counting(active: list[Edge], top: float, bottom: float) -> list[tuple[list[Edge], int]]:
        calls.append(len(active))
        return real(active, top, bottom)

    monkeypatch.setattr(scanline, "_clusters", counting)
    cs = [comb(1.0, 11.0, 1.5, 4.5, 3), [5.0, 1.75, 7.0, 1.75, 6.0, 1.9]]
    scanline.fill_polygon(CoverageGrid(W, H), cs, scanline.NONZERO)
    assert calls == []
    with every_row_clustered():
        scanline.fill_polygon(CoverageGrid(W, H), cs, scanline.NONZERO)
    assert calls  # the rows with cuts
    calls.clear()
    rng = random.Random(3)  # noqa: S311 - test data
    xy = [v for k in range(200) for v in (k / 4, 2.0 + rng.uniform(0.0, 2.0))]
    scanline.fill_polygon(CoverageGrid(60, H), quad_stroke(xy, 0.75), scanline.NONZERO)
    assert calls
    assert all(n * 2 > scanline.CLUSTER_WORK // n for n in calls)


# --- work: linear in the length of a dense stroke ---


def stroke_work(n: int, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """Pieces processed (the summed sizes of all sub-bands) for a stroke of n
    points, two per pixel column, wandering over 40 rows: (clustered, before)."""
    rng = random.Random(7)  # noqa: S311 - test data
    w, h = n // 2, 40
    xy: list[float] = []
    y = h / 2
    for k in range(n):  # a line chart: a random walk, reflected into the canvas
        xy += [2.0 + (w - 4.0) * k / (n - 1), y]
        y += rng.gauss(0.0, 4.0)
        y = 4.0 - y if y < 2.0 else (2 * h - 4.0 - y if y > h - 2.0 else y)
    cs = quad_stroke(xy, 0.75)
    sizes: list[int] = []
    real = scanline._sub_band

    def counting(a: float, b: float, band: list[Edge], *rest: object) -> None:
        sizes.append(len(band))
        real(a, b, band, *rest)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(scanline, "_sub_band", counting)
    scanline.fill_polygon(CoverageGrid(w, h), cs, scanline.NONZERO)
    monkeypatch.undo()
    before = unclustered_fill(CoverageGrid(w, h), cs, scanline.NONZERO)
    return sum(sizes), sum(before)


def test_dense_stroke_work_is_linear_in_its_length(monkeypatch: pytest.MonkeyPatch) -> None:
    # 4x as long at the same density: every row has 4x the cuts and 4x the
    # edges. Before clusters, each sub-band held every edge spanning it
    # (about 16x the work); per cluster, it grows about 4x.
    small, small_before = stroke_work(200, monkeypatch)
    large, large_before = stroke_work(800, monkeypatch)
    assert large_before > 12 * small_before  # the count sees quadratic growth...
    assert large < 5.5 * small  # ...and there is none left
