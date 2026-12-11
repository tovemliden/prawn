"""Backend-independent raster invariants (DESIGN.md 9.1 item 3).

These hold for every backend and need no golden image, so they run against
every backend in ``prawn.backends.available()``:

* coverage sums to area: the alpha sum of an opaque shape on a transparent
  canvas equals its exact area (rects, simple polygons, circles), up to
  8-bit quantization of the pixels its boundary crosses and the documented
  flattening error of curves;
* translation by whole pixels moves the image and changes nothing else;
* fill-rule identities: nonzero and evenodd agree on simple polygons,
  evenodd never covers more than nonzero (any polygon),
  orientation does not matter, a contour traced twice is the same shape
  (nonzero) or nothing (evenodd), and nested contours make holes as the
  rules say.

Shapes are opaque black on a transparent canvas, so a pixel's alpha is its
coverage rounded to 8 bits (DESIGN.md 6).
"""

import math
from collections.abc import Callable, Sequence

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import prawn as pw

BACKENDS = pw.backends.available()
SIZE = 40
QUANT = 0.5 / 255  # largest rounding error of one pixel's alpha
REL = 1e-6  # relative slack for float arithmetic in a backend

type Build = Callable[[pw.Canvas], object]

pytestmark = pytest.mark.parametrize("backend", BACKENDS)


def render(build: Build, backend: str, *, tolerance: float = 0.1, size: int = SIZE) -> pw.Image:
    c = pw.Canvas(size, size)
    build(c)
    return pw.render(c.document, backend=backend, tolerance=tolerance)


def alpha_sum(img: pw.Image) -> float:
    return sum(img.data[3::4]) / 255


def boundary_bound(perimeter: float, corners: int) -> float:
    """Most alpha a boundary of this length can gain or lose by 8-bit rounding.

    A segment of length L crosses at most sqrt(2) L + 2 pixels; only those
    pixels have fractional coverage, and each rounds by at most 0.5/255.
    """
    return QUANT * (math.sqrt(2) * perimeter + 2 * corners + 4)


def max_diff(a: pw.Image, b: pw.Image) -> int:
    assert (a.width, a.height) == (b.width, b.height)
    return max((abs(x - y) for x, y in zip(a.data, b.data, strict=True)), default=0)


# --- strategies ---

pos = st.floats(min_value=-5.0, max_value=45.0, allow_nan=False)
extent = st.floats(min_value=0.0, max_value=30.0, allow_nan=False)


@st.composite
def star_polygons(draw: st.DrawFn, *, cx: float = 20.0, cy: float = 20.0, rmax: float = 15.0):
    """A simple polygon, star-shaped around (cx, cy): one vertex per angular sector."""
    n = draw(st.integers(3, 24))
    step = 2 * math.pi / n
    pts: list[tuple[float, float]] = []
    for k in range(n):
        a = k * step + draw(st.floats(0.0, 0.95)) * step
        r = draw(st.floats(0.2, 1.0)) * rmax
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def shoelace(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    return 0.5 * sum(
        pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)
    )


def perimeter(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    return sum(math.dist(pts[i], pts[(i + 1) % n]) for i in range(n))


def contour(path: pw.Path, pts: Sequence[tuple[float, float]]) -> pw.Path:
    path = path.move_to(*pts[0])
    for p in pts[1:]:
        path = path.line_to(*p)
    return path.close()


# --- coverage sums to area ---


@settings(deadline=None, max_examples=60)
@given(pos, pos, extent, extent)
def test_rect_coverage_sums_to_clipped_area(
    backend: str, x: float, y: float, w: float, h: float
) -> None:
    img = render(lambda c: c.rect(x, y, w, h, fill="black"), backend)
    area = max(0.0, min(x + w, SIZE) - max(x, 0.0)) * max(0.0, min(y + h, SIZE) - max(y, 0.0))
    assert alpha_sum(img) == pytest.approx(area, abs=boundary_bound(2 * (w + h), 4) + REL * area)


@settings(deadline=None, max_examples=60)
@given(pos, pos, extent, extent)
def test_rect_batch_coverage_sums_to_clipped_area(
    backend: str, x: float, y: float, w: float, h: float
) -> None:
    img = render(lambda c: c.rects([x, 2.0], [y, 30.0], [w, 0.0], [h, 5.0], fill="black"), backend)
    area = max(0.0, min(x + w, SIZE) - max(x, 0.0)) * max(0.0, min(y + h, SIZE) - max(y, 0.0))
    assert alpha_sum(img) == pytest.approx(area, abs=boundary_bound(2 * (w + h), 4) + REL * area)


@settings(deadline=None, max_examples=60)
@given(star_polygons(), st.sampled_from(["nonzero", "evenodd"]))
def test_polygon_coverage_sums_to_shoelace_area(
    backend: str, pts: list[tuple[float, float]], rule: str
) -> None:
    img = render(lambda c: c.polygon(pts, fill="black", fill_rule=rule), backend)
    area = abs(shoelace(pts))
    bound = boundary_bound(perimeter(pts), len(pts)) + REL * area
    assert alpha_sum(img) == pytest.approx(area, abs=bound)


CIRCLE_TOLERANCE = 0.01  # flattening tolerance for the circle tests (px)


@settings(deadline=None, max_examples=60)
@given(st.floats(12.0, 28.0), st.floats(12.0, 28.0), st.floats(0.0, 11.5), st.sampled_from([0, 1]))
def test_circle_coverage_sums_to_pi_r_squared(
    backend: str, cx: float, cy: float, r: float, as_batch: int
) -> None:
    """A circle covers pi r^2, less at most what flattening may cut off.

    Flattening puts vertices on the circle (an inscribed polygon), which
    loses at most 2/3 of the tolerance times the perimeter; an exact circle
    op loses nothing. Either is within the bound.
    """

    def build(c: pw.Canvas) -> None:
        if as_batch:
            c.circles([cx], [cy], [r], fill="black")
        else:
            c.circle(cx, cy, r, fill="black")

    img = render(build, backend, tolerance=CIRCLE_TOLERANCE)
    area = math.pi * r * r
    p = 2 * math.pi * r
    flatten = 2 / 3 * CIRCLE_TOLERANCE * p
    got = alpha_sum(img)
    quant = boundary_bound(p, 0)
    assert area - flatten - quant - REL * area <= got <= area + quant + REL * area


# --- translation invariance by whole pixels ---

grid = st.integers(0, 16 * 64).map(lambda v: v / 64)  # exact in float32 after any whole shift


def scene(ox: float, oy: float, pts: list[tuple[float, float]], r: float) -> Build:
    """A mixed scene whose every coordinate is offset by (ox, oy)."""

    def build(c: pw.Canvas) -> None:
        moved = [(x + ox, y + oy) for x, y in pts]
        c.polygon(moved, fill="#c03", fill_opacity=0.7, fill_rule="evenodd")
        c.circle(ox + 12.25, oy + 10.5, r, fill="#06c", fill_opacity=0.5)
        c.circles([ox + 4.5, ox + 20.75], [oy + 20.25, oy + 4.125], r / 2, fill="black")
        c.rects([ox + 1.25], [oy + 2.5], [6.5], [3.75], fill="#0a0", stroke="black", stroke_width=1)
        c.polyline(
            moved[:3],
            fill="none",
            stroke=pw.Stroke("#333", width=1.5, join="round", cap="round"),
        )
        c.lines([ox + 2.0], [oy + 22.0], [ox + 22.0], [oy + 17.5], stroke="#909", stroke_width=0.75)

    return build


def translation_error(a: pw.Image, b: pw.Image, dx: int, dy: int) -> int:
    """Largest channel difference between ``b`` and ``a`` moved by (dx, dy).

    Every pixel of both images is checked: pixels of ``b`` with no source in
    ``a`` must be transparent, and so must pixels of ``a`` moved off ``b``.
    """
    assert (a.width, a.height) == (b.width, b.height)
    w, h = a.width, a.height
    worst = 0
    for y in range(h):
        for x in range(w):
            pb = b.premultiplied_pixel(x, y)
            sx, sy = x - dx, y - dy
            pa = a.premultiplied_pixel(sx, sy) if 0 <= sx < w and 0 <= sy < h else (0, 0, 0, 0)
            worst = max(worst, *(abs(p - q) for p, q in zip(pa, pb, strict=True)))
            ox, oy = x + dx, y + dy
            if not (0 <= ox < w and 0 <= oy < h):
                worst = max(worst, *a.premultiplied_pixel(x, y))
    return worst


def test_translation_error_sees_every_pixel(backend: str) -> None:
    a = render(lambda c: c.rect(10, 10, 5, 5, fill="black"), backend)
    b = render(lambda c: c.rect(13, 8, 5, 5, fill="black"), backend)
    assert translation_error(a, b, 3, -2) == 0
    stray = b.copy()
    stray.data[0:4] = bytes((0, 0, 0, 255))  # in the strip that has no source in a
    assert translation_error(a, stray, 3, -2) == 255
    edge = render(lambda c: c.rect(35, 10, 5, 5, fill="black"), backend)
    empty = render(lambda c: None, backend)
    assert translation_error(edge, empty, 10, 0) == 255  # the rect must not leave the canvas
    assert translation_error(a, a, 0, 0) == 0


@settings(deadline=None, max_examples=25)
@given(
    st.lists(st.tuples(grid, grid), min_size=3, max_size=8),
    st.integers(1, 6 * 4).map(lambda v: v / 4),
    st.integers(-12, 12),
    st.integers(-12, 12),
)
def test_translation_by_whole_pixels_moves_the_image(
    backend: str, pts: list[tuple[float, float]], r: float, dx: int, dy: int
) -> None:
    base_x, base_y = 14.0, 14.0  # the scene spans at most 24 px, so it stays inside 64 px
    a = render(scene(base_x, base_y, pts, r), backend, size=64)
    b = render(scene(base_x + dx, base_y + dy, pts, r), backend, size=64)
    assert translation_error(a, b, dx, dy) <= 1


@settings(deadline=None, max_examples=15)
@given(st.integers(-20, 20), st.integers(-20, 20))
def test_text_translation_by_whole_pixels(backend: str, dx: int, dy: int) -> None:
    def label(ox: int, oy: int) -> Build:
        # the label covers x 30..72, y 24..37, so it stays inside 96 px after any shift
        return lambda c: c.text(30 + ox, 34 + oy, "Ag fi Ж", size=13, fill="black")

    a = render(label(0, 0), backend, size=96)
    b = render(label(dx, dy), backend, size=96)
    assert alpha_sum(a) > 10
    assert translation_error(a, b, dx, dy) <= 1


# --- fill-rule identities ---


@settings(deadline=None, max_examples=40)
@given(star_polygons())
def test_rules_agree_on_simple_polygons_in_either_orientation(
    backend: str, pts: list[tuple[float, float]]
) -> None:
    images = [
        render(lambda c, p=p, rule=rule: c.polygon(p, fill="black", fill_rule=rule), backend)
        for p in (pts, pts[::-1])
        for rule in ("nonzero", "evenodd")
    ]
    for other in images[1:]:
        assert max_diff(images[0], other) <= 1


@settings(deadline=None, max_examples=40)
@given(star_polygons())
def test_contour_traced_twice(backend: str, pts: list[tuple[float, float]]) -> None:
    once = render(lambda c: c.path(contour(pw.Path(), pts), fill="black"), backend)
    twice = contour(contour(pw.Path(), pts), pts)
    nonzero = render(lambda c: c.path(twice, fill="black", fill_rule="nonzero"), backend)
    evenodd = render(lambda c: c.path(twice, fill="black", fill_rule="evenodd"), backend)
    assert max_diff(once, nonzero) <= 1
    assert max(evenodd.data[3::4], default=0) <= 1


CROSSING_SLACK = 1  # rounding only: coverage is exact where edges cross (DESIGN.md 7.2)
any_point = st.tuples(st.floats(-4.0, 44.0), st.floats(-4.0, 44.0))


@settings(deadline=None, max_examples=40)
@given(st.lists(any_point, min_size=3, max_size=12))
@example([(34.0, 0.0), (8.0, 0.0), (0.0, 5.0), (9.0, 0.0), (0.0, 0.75)])  # near-horizontal crossing
def test_evenodd_never_covers_more_than_nonzero(
    backend: str, pts: list[tuple[float, float]]
) -> None:
    """Odd winding numbers are non-zero, so in every pixel of any polygon,
    self-intersecting or not, evenodd covers at most what nonzero covers.

    This holds exactly where edges cross inside a pixel row too: the
    reference cuts its sub-bands at every crossing (DESIGN.md 7.2), and a
    backend that orders edges per sub-scanline instead (an approximation of
    up to ~10/255 for near-horizontal crossings) fails here. CROSSING_SLACK
    allows only for rounding; a wrong rule (a winding of 2 counted as
    inside) is a full 255.
    """
    nonzero = render(lambda c: c.polygon(pts, fill="black", fill_rule="nonzero"), backend)
    evenodd = render(lambda c: c.polygon(pts, fill="black", fill_rule="evenodd"), backend)
    excess = max(e - n for e, n in zip(evenodd.data[3::4], nonzero.data[3::4], strict=True))
    assert excess <= CROSSING_SLACK


def square(x0: float, y0: float, s: float, *, ccw: bool = False) -> list[tuple[float, float]]:
    pts = [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)]
    return pts[::-1] if ccw else pts


@settings(deadline=None, max_examples=40)
@given(
    st.floats(1.0, 8.0), st.floats(1.0, 8.0), st.floats(14.0, 30.0), st.floats(0.1, 0.9), st.data()
)
def test_nested_contours(
    backend: str, x0: float, y0: float, s: float, frac: float, data: st.DataObject
) -> None:
    inner_s = s * frac
    ix = x0 + data.draw(st.floats(0.0, 1.0)) * (s - inner_s)
    iy = y0 + data.draw(st.floats(0.0, 1.0)) * (s - inner_s)
    outer = square(x0, y0, s)

    def fill(*contours: list[tuple[float, float]], rule: str = "nonzero") -> pw.Image:
        path = pw.Path()
        for pts in contours:
            path = contour(path, pts)
        return render(lambda c: c.path(path, fill="black", fill_rule=rule), backend)

    same = square(ix, iy, inner_s)
    opposite = square(ix, iy, inner_s, ccw=True)
    solid = fill(outer)
    inner = fill(same)
    # nonzero: same orientation fills the hole, opposite orientation cuts it
    assert max_diff(fill(outer, same), solid) <= 1
    holed = fill(outer, opposite)
    # evenodd: a hole either way, the same hole as nonzero with opposite orientation
    assert max_diff(fill(outer, same, rule="evenodd"), holed) <= 1
    assert max_diff(fill(outer, opposite, rule="evenodd"), holed) <= 1
    # the hole and the inner square add up to the solid square
    bound = boundary_bound(4 * s + 4 * inner_s, 8)
    assert alpha_sum(holed) + alpha_sum(inner) == pytest.approx(alpha_sum(solid), abs=bound)
