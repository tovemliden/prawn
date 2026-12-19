"""Differential tests: the ``gl`` backend against the reference, on raw display lists.

The conformance suite compares the two on documents, through lowering,
which only produces well-behaved geometry. Here hypothesis builds display
lists directly (``prawn.lower.displaylist.Builder``), so they hold what
lowering would rarely or never emit: coordinates far off the canvas or at
the float32 limit, degenerate and near-horizontal self-crossing contours
(where an approximate crossing would be off by up to 10/255), zero and huge
radii and widths, nested layers, translucent targets and canvases that are
not the display list's size. The GL backend computes the reference's
coverage and rounding in double precision, so it must give the same bytes.

Run: ``uv run pytest native/prawn-gl/tests`` (after installing prawn-gl).
``PRAWN_GL_DIFF_EXAMPLES=5000`` for a long run.
"""

import array
import math
import os
import random
from itertools import pairwise

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.backends.reference import ReferenceBackend
from prawn.lower.displaylist import Builder, DisplayList, FillBatch, PaintColumn

pytest.importorskip("prawn_gl")
from prawn_gl import GLBackend

if not GLBackend().available():
    pytest.skip("the gl backend is not available here", allow_module_level=True)

F32_MAX = 3.4028234663852886e38

# Mostly near the canvas, sometimes far away or at the float32 limit.
near = st.floats(-6.0, 30.0, width=32)
far = st.sampled_from([-1e7, -1e3, -40.0, 1e3, 1e7, 1e20, -1e30, F32_MAX, -F32_MAX])
coord = st.one_of(near, near, near, far)
size = st.one_of(
    st.floats(0.0, 20.0, width=32),
    st.sampled_from([0.0, 1e-30, 1e-7, 0.5, 1e4, 1e9, F32_MAX / 4, F32_MAX]),
)
rgba = st.builds(
    lambda rgb, a: bytes([*rgb, a]),
    st.tuples(*[st.integers(0, 255)] * 3),
    st.one_of(st.integers(1, 255), st.just(255), st.just(0)),
)
EXAMPLES = int(os.environ.get("PRAWN_GL_DIFF_EXAMPLES", "300"))


def f32s(values: list[float]) -> array.array[float]:
    return array.array("f", values)


def paint(draw: st.DrawFn, n: int) -> PaintColumn:
    mode = draw(st.sampled_from([0, 1, 2]))
    if mode == 0:
        return PaintColumn.none()
    if mode == 1:
        return PaintColumn.shared(draw(rgba))
    return PaintColumn.per_item(b"".join(draw(st.lists(rgba, min_size=n, max_size=n))))


@st.composite
def contour(draw: st.DrawFn) -> list[float]:
    kind = draw(st.integers(0, 4))
    if kind == 0:
        # a near-horizontal self-crossing bow tie (exact crossings matter here)
        x0, y0 = draw(near), draw(near)
        dx = draw(st.floats(2.0, 25.0))
        eps = draw(st.floats(1e-4, 0.3))
        return [x0, y0, x0 + dx, y0 + eps, x0 + dx, y0, x0, y0 + eps]
    if kind == 1:
        # a star: many crossings in one pixel row
        n = draw(st.sampled_from([5, 7, 9]))
        cx, cy, r = draw(near), draw(near), draw(st.floats(0.5, 15.0))
        k = draw(st.sampled_from([2, 3]))
        import math

        pts = [
            (cx + r * math.cos(2 * math.pi * k * i / n), cy + r * math.sin(2 * math.pi * k * i / n))
            for i in range(n)
        ]
        return [v for p in pts for v in p]
    n = draw(st.integers(1, 7))
    return [v for _ in range(n) for v in (draw(coord), draw(coord))]


@st.composite
def display_lists(draw: st.DrawFn) -> DisplayList:
    width = draw(st.floats(0.5, 26.0))
    height = draw(st.floats(0.5, 20.0))
    bg = draw(st.one_of(st.none(), st.builds(pw.Color, *[st.integers(0, 255)] * 4)))
    b = Builder(width, height, bg)
    kinds = ["poly", "poly", "circles", "rects", "begin", "end"]
    for kind in draw(st.lists(st.sampled_from(kinds), max_size=8)):
        if kind == "begin":
            b.layer_begin(draw(st.sampled_from([0.0, 0.25, 0.5, 1.0])))
        elif kind == "end":
            if b.depth:
                b.layer_end()
        elif kind == "poly":
            batch = FillBatch()
            for _ in range(draw(st.integers(1, 3))):
                contours = draw(st.lists(contour(), min_size=1, max_size=3))
                batch.add(draw(rgba), draw(st.integers(0, 1)), contours)
            b.fill_polygons(batch)
        elif kind == "circles":
            n = draw(st.integers(0, 4))
            b.circles(
                f32s(draw(st.lists(coord, min_size=n, max_size=n))),
                f32s(draw(st.lists(coord, min_size=n, max_size=n))),
                f32s(draw(st.lists(size, min_size=n, max_size=n))),
                paint(draw, n),
                paint(draw, n),
                draw(size),
            )
        else:
            n = draw(st.integers(0, 4))
            b.rects(
                *(
                    f32s(draw(st.lists(c, min_size=n, max_size=n)))
                    for c in (coord, coord, size, size)
                ),
                paint(draw, n),
                paint(draw, n),
                draw(size),
                draw(size),
            )
    while b.depth:
        b.layer_end()
    dl = b.finish()
    dl.validate()
    return dl


def canvas(data: st.DataObject, dl: DisplayList) -> pw.Image:
    # Usually the list's own size; sometimes a canvas of another size
    # (backends draw onto whatever target they are given).
    w = data.draw(st.sampled_from([-int(-dl.width // 1), 1, 7, 33]))
    h = data.draw(st.sampled_from([-int(-dl.height // 1), 1, 9, 21]))
    img = pw.Image(w, h)
    if data.draw(st.booleans()):
        img.fill(pw.Color(200, 30, 90, 120))
    return img


@st.composite
def dense_stroke_contours(draw: st.DrawFn) -> tuple[int, int, list[list[float]]]:
    """(width, height, contours): a long, dense polyline stroked as a stroker does it.

    A random walk (a line chart) of up to 400 points across the canvas and
    a bit beyond, as one positively oriented quad per segment plus a square
    per inner vertex, all overlapping (fill nonzero): rows with hundreds of
    edges and cuts, which the scanline splits into clusters.
    """
    width = draw(st.integers(20, 120))
    height = draw(st.integers(4, 40))
    n = draw(st.integers(2, 400))
    hw = draw(st.sampled_from([0.375, 0.75, 1.5]))
    step = draw(st.sampled_from([0.3, 2.0, 6.0]))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = random.Random(seed)  # noqa: S311 - test data
    x0, x1 = rng.uniform(-3.0, 2.0), width + rng.uniform(-2.0, 3.0)
    y = height / 2
    pts = []
    for k in range(n):
        pts.append((x0 + (x1 - x0) * k / max(n - 1, 1), y))
        y = min(max(y + rng.gauss(0.0, step), -2.0), height + 2.0)
    out: list[list[float]] = []
    for (ax, ay), (bx, by) in pairwise(pts):
        d = math.hypot(bx - ax, by - ay)
        if d == 0.0:
            continue
        nx, ny = -(by - ay) / d * hw, (bx - ax) / d * hw
        out.append([ax + nx, ay + ny, bx + nx, by + ny, bx - nx, by - ny, ax - nx, ay - ny])
    for x, y in pts[1:-1]:
        out.append([x - hw, y - hw, x + hw, y - hw, x + hw, y + hw, x - hw, y + hw])
    return width, height, out


@settings(deadline=None, max_examples=EXAMPLES // 10, suppress_health_check=[HealthCheck.too_slow])
@given(dense_stroke_contours(), st.integers(0, 1), rgba)
def test_dense_strokes_render_byte_identically(
    stroke: tuple[int, int, list[list[float]]], rule: int, color: bytes
) -> None:
    # Rows with hundreds of edges and cuts: filled cluster by cluster, as
    # the reference does (its CLUSTER_WORK), with the same floats.
    width, height, contours = stroke
    batch = FillBatch()
    batch.add(color, rule, contours)
    b = Builder(width, height, None)
    b.fill_polygons(batch)
    dl = b.finish()
    ref = pw.Image(width, height)
    out = pw.Image(width, height)
    ReferenceBackend().render(dl, ref)
    GLBackend().render(dl, out)
    assert out == ref


@settings(deadline=None, max_examples=EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(st.data(), st.booleans())
def test_raw_display_lists_render_byte_identically(data: st.DataObject, antialias: bool) -> None:
    dl = data.draw(display_lists())
    ref = canvas(data, dl)
    out = ref.copy()
    ReferenceBackend().render(dl, ref, antialias=antialias)
    GLBackend().render(dl, out, antialias=antialias)
    assert out == ref


def test_aliased_ring_with_a_sub_ulp_hole() -> None:
    # Found by test_raw_display_lists_render_byte_identically in CI: a ring
    # (r = 1e-30, stroke width 1e-30) centered on a pixel center, aliased.
    # In the reference cx - hole - 0.5 rounds the hole away; the shader must
    # do the same roundings (precise), not reassociate them.
    dl = DisplayList.from_bytes(
        bytes.fromhex(
            "505241574e444c000100000040000000000000000000f03f000000000000f03f"
            "00000000010000000b0000000600000000000000040000000000000000000000"
            "040000000b000000020000000000000002000000040000000000000000000000"
            "01000000000000006042a20d000000000000003f000000000000003f00000000"
            "6042a20d000000ff"
        )
    )
    ref = pw.Image(1, 1)
    out = pw.Image(1, 1)
    ReferenceBackend().render(dl, ref, antialias=False)
    GLBackend().render(dl, out, antialias=False)
    assert out == ref
