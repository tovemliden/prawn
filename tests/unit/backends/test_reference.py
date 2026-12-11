"""The reference backend end to end: compositing, layers, ops, render API (DESIGN.md 6, 7)."""

import array
import math
import random
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterchecks import alpha_sum, max_channel_diff

import prawn as pw
from prawn.backends.reference import ReferenceBackend, composite
from prawn.lower import lower
from prawn.lower.displaylist import Builder, FillPolygons, PaintColumn

REF = ReferenceBackend()


def one_pixel(*paint: tuple[str | pw.Color, float]) -> tuple[int, int, int, int]:
    """Premultiplied result of painting full-coverage rects of these colors in order."""
    c = pw.Canvas(1, 1)
    for color, opacity in paint:
        c.rect(0, 0, 1, 1, fill=color, fill_opacity=opacity)
    return pw.render(c.document, backend="reference").premultiplied_pixel(0, 0)


# --- compositing math ---


def test_source_over_rounding_rule() -> None:
    # alpha = 128/255; r = 255 * alpha = 128; b = 255 * (1 - alpha) = 127.0 -> 127
    assert one_pixel(("blue", 1.0), (pw.Color(255, 0, 0, 128), 1.0)) == (128, 0, 127, 255)
    # two 50% reds: 128, then 128 + 128 * 127/255 = 191.749 -> 192
    assert one_pixel(("red", 0.5), ("red", 0.5)) == (192, 0, 0, 192)
    assert one_pixel(("red", 1.0), ("lime", 1.0)) == (0, 255, 0, 255)
    assert one_pixel(("red", 0.0)) == (0, 0, 0, 0)


def blend_reference(dst: list[int], rgba: tuple[int, int, int, int], cov: float) -> list[int]:
    """The documented rule, written independently: x -> floor(x + 0.5) of float64 math."""
    alpha = rgba[3] / 255 * cov
    src = (rgba[0], rgba[1], rgba[2], 255)
    return [math.floor(s * alpha + d * (1.0 - alpha) + 0.5) for s, d in zip(src, dst, strict=True)]


@settings(deadline=None)
@given(
    st.tuples(*[st.integers(0, 255)] * 4),
    st.integers(0, 255),
    st.floats(0.0, 1.0),
    st.integers(1, 80),
)
def test_span_blending_matches_the_rule_on_every_path(
    rgba: tuple[int, int, int, int], dst_a: int, cov: float, n: int
) -> None:
    rng = random.Random(dst_a)  # noqa: S311
    dst = bytearray()
    for _ in range(n):
        a = rng.randrange(dst_a + 1)
        dst += bytes((rng.randrange(a + 1), rng.randrange(a + 1), rng.randrange(a + 1), a))
    surface = composite.Surface(bytearray(dst), n, 0, 0, 1)
    painter = surface.painter(bytes(rgba))
    painter.span(0, 0, n, cov)  # long spans use translation tables, short ones a loop
    for x in range(n):
        expected = blend_reference(list(dst[4 * x : 4 * x + 4]), rgba, cov)
        assert list(surface.buf[4 * x : 4 * x + 4]) == expected
    # painting pixel by pixel gives the same bytes as one span
    single = composite.Surface(bytearray(dst), n, 0, 0, 1)
    p2 = single.painter(bytes(rgba))
    for x in range(n):
        p2.span(0, x, x + 1, cov)
    assert single.buf == surface.buf


def test_layer_composite_rule() -> None:
    dst = composite.Surface(bytearray(bytes((0, 0, 255, 255)) * 2), 2, 0, 0, 1)
    layer = dst.new_layer()
    layer.buf[0:8] = bytes((200, 0, 0, 200, 0, 0, 0, 0))
    layer.mark(0, 0, 2)
    dst.composite(layer, 0.5)
    # alpha = 200/255 * 0.5; r = 200 * 0.5 = 100; b = 255 * (1 - alpha) = 155.0 -> 155
    assert bytes(dst.buf[0:4]) == bytes((100, 0, 155, 255))
    assert bytes(dst.buf[4:8]) == bytes((0, 0, 255, 255))  # transparent layer pixels: no-op


# --- group opacity (layers) vs per-shape opacity ---


def test_group_opacity_uses_a_layer() -> None:
    c = pw.Canvas(3, 1)
    with c.group(opacity=0.5):
        c.rect(0, 0, 2, 1, fill="red")
        c.rect(1, 0, 2, 1, fill="blue")
    img = pw.render(c.document, backend="reference")
    assert img.premultiplied_pixel(0, 0) == (128, 0, 0, 128)
    assert img.premultiplied_pixel(1, 0) == (0, 0, 128, 128)  # only the top shape shows
    assert img.premultiplied_pixel(2, 0) == (0, 0, 128, 128)

    c = pw.Canvas(3, 1)
    c.rect(0, 0, 2, 1, fill="red", opacity=0.5)
    c.rect(1, 0, 2, 1, fill="blue", opacity=0.5)
    img2 = pw.render(c.document, backend="reference")
    assert img2.premultiplied_pixel(1, 0) == (64, 0, 128, 192)  # both shapes blend


def test_nested_layers_and_background() -> None:
    c = pw.Canvas(2, 1, background="white")
    with c.group(opacity=0.5):
        c.rect(0, 0, 2, 1, fill="black")
        with c.group(opacity=0.5):
            c.rect(0, 0, 1, 1, fill="red")
            c.rect(0, 0, 1, 1, fill="lime")
    img = pw.render(c.document, backend="reference")
    # inner layer: lime; composited at 0.5 over black -> (0, 128, 0); outer at 0.5 over white
    assert img.pixel(1, 0) == (128, 128, 128, 255)
    assert img.pixel(0, 0) == (128, 192, 128, 255)


def test_background_covers_a_fractional_canvas_partially() -> None:
    c = pw.Canvas(2.5, 1, background="black")
    img = pw.render(c.document, backend="reference")
    assert (img.width, img.height) == (3, 1)
    assert img.premultiplied_pixel(1, 0) == (0, 0, 0, 255)
    assert img.premultiplied_pixel(2, 0) == (0, 0, 0, 128)
    img = pw.render(c.document, backend="reference", antialias=False)
    assert img.premultiplied_pixel(2, 0) == (0, 0, 0, 0)  # the pixel center is outside


# --- ops ---


def test_rects_op_fill_then_stroke_and_paint_order() -> None:
    c = pw.Canvas(8, 8)
    c.rects(x=[1, 3], y=[1, 3], w=[4, 4], h=[4, 4], fill=["red", "blue"])
    dl = lower(c.document, supported_ops=REF.supported_ops)
    assert [op.name for op in dl.decode()] == ["Rects"]
    img = pw.render(c.document, backend="reference")
    assert img.pixel(2, 2) == (255, 0, 0, 255)
    assert img.pixel(4, 4) == (0, 0, 255, 255)  # the second item is on top
    assert alpha_sum(img) == pytest.approx(16 + 16 - 4)


def test_circle_stroke_and_fill() -> None:
    c = pw.Canvas(40, 40)
    c.circles(cx=[20], cy=[20], r=[10], fill="red", stroke=pw.Stroke("blue", width=4))
    assert [op.name for op in lower(c.document, supported_ops=REF.supported_ops).decode()] == [
        "Circles"
    ]
    img = pw.render(c.document, backend="reference")
    assert img.pixel(20, 20) == (255, 0, 0, 255)
    assert img.pixel(20, 30) == (0, 0, 255, 255)
    assert alpha_sum(img) == pytest.approx(math.pi * 12 * 12, abs=1600 * 0.5 / 255)


def test_lines_and_polylines_fall_back_to_polygons() -> None:
    assert "Lines" not in REF.supported_ops
    c = pw.Canvas(20, 10)
    c.lines(x1=[2.5], y1=[5], x2=[12.5], y2=[5], stroke=pw.Stroke("black", width=2))
    img = pw.render(c.document, backend="reference")
    assert alpha_sum(img) == pytest.approx(20.0, abs=200 * 0.5 / 255)
    assert img.premultiplied_pixel(2, 4) == (0, 0, 0, 128)


@pytest.mark.parametrize("kind", ["circles", "rects"])
def test_native_ops_agree_with_the_polygon_fallback(kind: str) -> None:
    rng = random.Random(5)  # noqa: S311
    c = pw.Canvas(64, 64, background="white")
    n = 40
    cols = [[rng.uniform(0, 64) for _ in range(n)] for _ in range(2)]
    sizes = [rng.uniform(0.3, 9) for _ in range(n)]
    fills = [
        pw.Color(rng.randrange(256), rng.randrange(256), rng.randrange(256), 200) for _ in range(n)
    ]
    stroke = pw.Stroke("black", width=1.3)
    if kind == "circles":
        c.circles(cx=cols[0], cy=cols[1], r=sizes, fill=fills, stroke=stroke)
    else:
        c.rects(x=cols[0], y=cols[1], w=sizes, h=sizes[::-1], fill=fills, stroke=stroke)
    native = pw.render(c.document, backend=REF)
    fallback = pw.render(c.document, backend=ReferenceBackend(native_ops=False), tolerance=0.01)
    assert max_channel_diff(native, fallback) <= 8


def test_antialias_false_is_binary() -> None:
    c = pw.Canvas(16, 16)
    c.circle(8.2, 7.9, 5.3, fill="black")
    c.polygon([(1, 1), (15, 3), (4, 14)], fill="black", fill_rule="evenodd")
    c.rect(0.3, 10.2, 7.7, 3.1, fill="black")
    img = pw.render(c.document, backend="reference", antialias=False)
    assert set(img.data[3::4]) == {0, 255}


def test_off_canvas_huge_zero_and_subpixel_shapes() -> None:
    t0 = time.perf_counter()
    c = pw.Canvas(32, 32)
    c.circle(-1e6, 5, 10, fill="red")
    c.rect(1e7, 1e7, 1e7, 1e7, fill="red")
    c.circle(16, 16, 0.05, fill="black")
    c.polygon([(-1e15, -1e15), (1e15, -1e15), (0, 1e15)], fill=pw.Color(0, 0, 255, 2))
    c.circles(cx=[16] * 100, cy=[1e7 + 30] * 100, r=[1e7] * 100, fill="red")
    img = pw.render(c.document, backend="reference")
    assert time.perf_counter() - t0 < 3.0
    assert img.pixel(16, 2)[3] == 2
    assert img.pixel(16, 31) == (255, 0, 0, 255)  # the huge circles reach the bottom rows


def test_threads_give_identical_results() -> None:
    rng = random.Random(9)  # noqa: S311
    c = pw.Canvas(50, 37, background="white")
    n = 60
    c.circles(
        cx=[rng.uniform(0, 50) for _ in range(n)],
        cy=[rng.uniform(0, 37) for _ in range(n)],
        r=[rng.uniform(0.5, 8) for _ in range(n)],
        fill=pw.Color(200, 30, 30, 120),
        stroke=pw.Stroke("navy", width=0.7),
    )
    with c.group(opacity=0.6):
        c.polygon([(0, 0), (50, 10), (10, 37)], fill="gold")
        c.rect(5, 5, 30, 20, fill="teal")
    single = pw.render(c.document, backend=REF)
    for threads in (2, 3, 8, 64):
        assert pw.render(c.document, backend=ReferenceBackend(threads=threads)) == single


def test_threaded_render_shares_no_memoryviews_between_threads() -> None:
    # On free-threaded Python, slicing one memoryview from several threads
    # races on its buffer's export count (seen as "operation forbidden on
    # released memoryview object"), so the bands get ops holding only
    # bytes and arrays, copied once before the threads start.
    import dataclasses

    from prawn.backends.reference import renderer

    c = pw.Canvas(30, 20)
    c.polygon([(1, 1), (20, 3), (5, 18)], fill="red")
    c.circles(cx=[5, 15], cy=[5, 9], r=[3, 4], fill=["red", "blue"], stroke="black")
    c.rects(x=[1, 9], y=[2, 4], w=[5, 6], h=[3, 4], fill=["gold", "teal"], stroke="black")
    with c.group(opacity=0.5):
        c.circle(10, 10, 4, fill="green")
        c.circle(12, 10, 4, fill="green")
    ops = renderer.detach(lower(c.document).decode())
    kinds = {type(op).__name__ for op in ops}
    assert {"FillPolygons", "Circles", "Rects", "LayerBegin"} <= kinds

    def views(value: object) -> bool:
        if isinstance(value, memoryview):
            return True
        if isinstance(value, tuple):
            return any(views(v) for v in value)
        if dataclasses.is_dataclass(value):
            return any(views(getattr(value, f.name)) for f in dataclasses.fields(value))
        return False

    assert not any(views(op) for op in ops)
    for op in ops:
        if isinstance(op, FillPolygons):
            for _, _, contours in op.items():
                assert not any(isinstance(ct, memoryview) for ct in contours)


def test_backend_settings_are_validated() -> None:
    bad: list[dict[str, object]] = [
        {"threads": 0},
        {"threads": True},
        {"native_ops": 1},
    ]
    for kwargs in bad:
        with pytest.raises(pw.ValidationError):
            ReferenceBackend(**kwargs)  # type: ignore
    with pytest.raises(TypeError):  # removed in 0.9: coverage where edges cross is exact
        ReferenceBackend(subsamples=16)  # type: ignore


def test_render_draws_onto_existing_target_content() -> None:
    b = Builder(2, 1, None)
    x, y, w, h = (array.array("f", [v]) for v in (0, 0, 1, 1))
    b.rects(x, y, w, h, PaintColumn.shared(bytes((255, 0, 0, 128))), PaintColumn.none(), 0.0, 0.0)
    dl = b.finish()
    img = pw.Image(2, 1)
    img.fill("blue")
    REF.render(dl, img)
    assert img.premultiplied_pixel(0, 0) == (128, 0, 127, 255)
    assert img.premultiplied_pixel(1, 0) == (0, 0, 255, 255)


# --- public render API ---


def test_render_api() -> None:
    c = pw.Canvas(10.2, 4, background="white")
    c.circle(5, 2, 1, fill="black")
    img = pw.render(c.document)
    assert isinstance(img, pw.Image)
    assert (img.width, img.height) == (11, 4)
    assert c.render() == img
    assert c.render(backend="reference", antialias=False, tolerance=0.5) == pw.render(
        c.document, antialias=False, tolerance=0.5
    )
    with pytest.raises(pw.ValidationError, match="antialias"):
        pw.render(c.document, antialias=1)  # type: ignore
    with pytest.raises(pw.ValidationError, match="tolerance"):
        pw.render(c.document, tolerance=0)
    with pytest.raises(pw.ValidationError, match="document"):
        pw.render("<svg/>")  # type: ignore
    with pytest.raises(pw.BackendUnavailableError):
        pw.render(c.document, backend="no-such-backend")


def test_render_enforces_the_image_size_limit() -> None:
    c = pw.Canvas(1000, 1000)
    with (
        pw.Limits(max_image_pixels=10_000).use(),
        pytest.raises(pw.ValidationError, match="max_image_pixels"),
    ):
        pw.render(c.document)
    c2 = pw.Canvas(1000, 1000, limits=pw.Limits(max_image_pixels=10_000))
    with pytest.raises(pw.ValidationError, match="max_image_pixels"):
        c2.render()


def test_parsed_svg_renders() -> None:
    doc = pw.svg.parse(
        '<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">'
        '<rect x="1" y="1" width="2" height="2" fill="red"/></svg>'
    )
    img = pw.render(doc)
    assert img.pixel(1, 1) == (255, 0, 0, 255)
    assert img.pixel(0, 0) == (0, 0, 0, 0)
