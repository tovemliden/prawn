"""Differential tests: the ``rust`` backend against the reference, on raw display lists.

``test_rust_backend.py`` compares the two on documents, through lowering,
which only ever produces well-behaved geometry. Here hypothesis builds
display lists directly (``prawn.lower.displaylist.Builder``), so they hold
what lowering would rarely or never emit but a display list may carry:
coordinates far off the canvas or near the float32 limit, degenerate and
near-horizontal self-crossing contours, zero and huge radii and widths,
nested layers, and canvases that are not the display list's size. The
reference renders FillPolygons, Circles and Rects natively, and for those
the Rust port must give the same bytes. Lines and Polylines (native only in
Rust) must render without error and stay inside the canvas.

Run: ``uv run pytest native/prawn-rs/tests`` (after installing prawn-rs).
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

pytest.importorskip("prawn_rs")
from prawn_rs import RustAvx2Backend, RustAvx512Backend, RustBackend, RustNeonBackend

import strategies  # ty: ignore[import-not-found]  (tests/ is on the pytest path)

F32_MAX = 3.4028234663852886e38

# Mostly near the canvas, sometimes far away or at the float32 limit.
near = st.floats(-6.0, 30.0, width=32)
far = st.sampled_from([-1e7, -1e3, -40.0, 1e3, 1e7, 1e20, -1e30, F32_MAX, -F32_MAX])
coord = st.one_of(near, near, near, far)
size = st.one_of(
    st.floats(0.0, 20.0, width=32),
    st.sampled_from([0.0, 1e-30, 1e-7, 0.5, 1e4, 1e9, F32_MAX / 4]),
)
rgba = st.builds(
    lambda rgb, a: bytes([*rgb, a]),
    st.tuples(*[st.integers(0, 255)] * 3),
    st.one_of(st.integers(1, 255), st.just(255), st.just(0)),
)
# PRAWN_RS_DIFF_EXAMPLES=20000 for a long run.
EXAMPLES = int(os.environ.get("PRAWN_RS_DIFF_EXAMPLES", "400"))


def f32s(values: list[float]) -> array.array[float]:
    return array.array("f", values)


def paint(draw: st.DrawFn, n: int, *, allow_none: bool = True) -> PaintColumn:
    mode = draw(st.sampled_from([0, 1, 2] if allow_none else [1, 2]))
    if mode == 0:
        return PaintColumn.none()
    if mode == 1:
        return PaintColumn.shared(draw(rgba))
    return PaintColumn.per_item(b"".join(draw(st.lists(rgba, min_size=n, max_size=n))))


@st.composite
def contour(draw: st.DrawFn) -> list[float]:
    kind = draw(st.integers(0, 3))
    if kind == 0:
        # a near-horizontal self-crossing bow tie (exact crossings matter here)
        x0, y0 = draw(near), draw(near)
        dx = draw(st.floats(2.0, 25.0))
        eps = draw(st.floats(1e-4, 0.3))
        return [x0, y0, x0 + dx, y0 + eps, x0 + dx, y0, x0, y0 + eps]
    n = draw(st.integers(1, 7))
    return [v for _ in range(n) for v in (draw(coord), draw(coord))]


@st.composite
def display_lists(draw: st.DrawFn, *, native_strokes: bool) -> DisplayList:
    width = draw(st.floats(0.5, 26.0))
    height = draw(st.floats(0.5, 20.0))
    bg = draw(st.one_of(st.none(), st.builds(pw.Color, *[st.integers(0, 255)] * 4)))
    b = Builder(width, height, bg)
    kinds = ["poly", "circles", "rects", "begin", "end"]
    if native_strokes:
        kinds += ["lines", "polylines"]
    for kind in draw(st.lists(st.sampled_from(kinds), max_size=7)):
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
        elif kind == "rects":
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
        elif kind == "lines":
            n = draw(st.integers(0, 4))
            b.lines(
                *(f32s(draw(st.lists(coord, min_size=n, max_size=n))) for _ in range(4)),
                paint(draw, n),
                draw(size),
                draw(st.sampled_from(["butt", "round", "square"])),
                draw(st.floats(-1.0, 1.0, width=32)),
                draw(st.floats(-1.0, 1.0, width=32)),
            )
        else:
            counts = draw(st.lists(st.integers(0, 5), max_size=4))
            xy = [draw(coord) for _ in range(2 * sum(counts))]
            b.polylines(
                array.array("I", counts),
                f32s(xy),
                paint(draw, len(counts)),
                draw(size),
                draw(st.sampled_from(["butt", "round", "square"])),
                draw(st.sampled_from(["miter", "round", "bevel"])),
                draw(st.sampled_from([1.0, 4.0, 1e30])),
                draw(st.floats(-1.0, 1.0, width=32)),
                draw(st.floats(-1.0, 1.0, width=32)),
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


# rust-neon (aarch64 only) must give rust's bytes, so the reference's too.
# (rust-avx512 and rust-avx2 are compared with rust in test_simd_backends.py.)
@pytest.mark.parametrize(
    "backend",
    [
        RustBackend,
        pytest.param(
            RustNeonBackend,
            marks=pytest.mark.skipif(not RustNeonBackend().available(), reason="not aarch64"),
        ),
    ],
)
@settings(deadline=None, max_examples=EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(st.data(), st.booleans(), st.sampled_from([1, 3]))
def test_raw_display_lists_render_byte_identically(
    backend: type[RustBackend], data: st.DataObject, antialias: bool, threads: int
) -> None:
    dl = data.draw(display_lists(native_strokes=False))
    ref = canvas(data, dl)
    out = ref.copy()
    ReferenceBackend().render(dl, ref, antialias=antialias)
    backend(threads=threads).render(dl, out, antialias=antialias)
    assert out == ref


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


@settings(deadline=None, max_examples=EXAMPLES // 4, suppress_health_check=[HealthCheck.too_slow])
@given(dense_stroke_contours(), st.integers(0, 1), rgba, st.sampled_from([1, 3]))
def test_dense_strokes_render_byte_identically(
    stroke: tuple[int, int, list[list[float]]], rule: int, color: bytes, threads: int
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
    RustBackend(threads=threads).render(dl, out)
    assert out == ref


@settings(deadline=None, max_examples=EXAMPLES // 2, suppress_health_check=[HealthCheck.too_slow])
@given(st.data(), st.booleans())
def test_raw_stroke_ops_render_without_error_and_band_invariantly(
    data: st.DataObject, antialias: bool
) -> None:
    dl = data.draw(display_lists(native_strokes=True))
    one = canvas(data, dl)
    many = one.copy()
    RustBackend(threads=1).render(dl, one, antialias=antialias)
    RustBackend(threads=4).render(dl, many, antialias=antialias)
    assert one == many
    # premultiplied: no channel above alpha
    d = one.data
    assert all(max(d[i], d[i + 1], d[i + 2]) <= d[i + 3] for i in range(0, len(d), 4))


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(b, id=b.name)
        for b in (RustBackend, RustAvx512Backend, RustAvx2Backend, RustNeonBackend)
    ],
)
@settings(deadline=None, max_examples=EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(strategies.glyph_display_lists(), st.booleans(), st.sampled_from([1, 3]))
def test_glyphs_ops_render_byte_identically(
    backend: type[RustBackend], case: tuple[DisplayList, int, int], antialias: bool, threads: int
) -> None:
    """Glyphs (DISPLAYLIST.md 4): the masks, their clamped sums per label,
    shared tables, layers, clipping, both fill rules, on every kernel variant."""
    if not backend().available():
        pytest.skip(f"{backend.name} is not available here")
    dl, width, height = case
    ref = pw.Image(width, height)
    out = ref.copy()
    ReferenceBackend().render(dl, ref, antialias=antialias)
    backend(threads=threads).render(dl, out, antialias=antialias)
    assert out == ref
