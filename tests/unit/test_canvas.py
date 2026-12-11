import array

import pytest
from hypothesis import assume, given, settings

import prawn as pw
import strategies as ps
from prawn import (
    INHERIT,
    Affine,
    Canvas,
    Circle,
    CircleBatch,
    Color,
    Document,
    Group,
    Limits,
    Path,
    PathShape,
    PrawnError,
    Rect,
    Stroke,
    Style,
    Text,
    ValidationError,
)


def test_design_sketch() -> None:
    c = pw.Canvas(800, 600, background="white")
    c.rect(10, 10, 200, 100, fill="#3a7", stroke=pw.Stroke("black", width=2))
    c.circle(400, 300, 50, fill=pw.Color.from_floats(1.0, 0.2, 0.2, 0.8))
    c.line(0, 0, 800, 600, stroke=pw.Stroke("blue", width=1.5, cap="round"))
    c.polygon([(10, 10), (60, 10), (35, 50)], fill="gold", fill_rule="evenodd")
    c.path(
        pw.Path().move_to(0, 0).cubic_to(50, 0, 50, 100, 100, 100).close(),
        fill="none",
        stroke="black",
    )
    xs = array.array("d", range(100))
    ys = array.array("f", range(100))
    c.circles(cx=xs, cy=ys, r=3.0, fill="steelblue")
    c.circles(cx=xs, cy=ys, r=xs, fill=bytes(400))
    c.lines(x1=xs, y1=ys, x2=xs, y2=ys, stroke=pw.Stroke("black", width=0.5))
    c.rects(x=xs, y=ys, w=1, h=2, fill=["red"] * 100)
    c.polylines(x=[0, 1, 2], y=[0, 1, 0], counts=[3], stroke="black")
    c.text(100, 50, "Δt = 3.2 ms", size=14, fill="black", anchor="middle", baseline="alphabetic")
    c.texts(x=[1, 2], y=[3, 4], texts=["a", "b"], size=10)
    with c.group(transform=pw.Affine.translate(100, 0) @ pw.Affine.rotate(30), opacity=0.5):
        c.circle(0, 0, 10, fill="red")
    doc = c.document
    assert isinstance(doc, Document)
    assert doc.width == 800
    assert doc.background == Color(255, 255, 255)
    assert len(doc.children) == 13
    g = doc.children[-1]
    assert isinstance(g, Group)
    assert g.opacity == 0.5
    assert g.children == (Circle(0, 0, 10, style=Style(fill="red")),)


def test_single_primitives_map_to_nodes() -> None:
    c = Canvas(10, 10)
    r = c.rect(1, 2, 3, 4, rx=1, fill="red", opacity=0.5)
    assert r == Rect(1, 2, 3, 4, rx=1, ry=1, style=Style(fill="red", opacity=0.5))
    assert c.circle(1, 2, 3) == Circle(1, 2, 3)
    p = Path().move_to(0, 0)
    assert c.path(p, stroke="black") == PathShape(p, style=Style(stroke="black"))
    t = c.text(1, 2, "hi", font="serif")
    assert t == Text(1, 2, "hi", font_family="serif")
    assert c.document.children == (r, Circle(1, 2, 3), PathShape(p, style=Style(stroke="black")), t)


def test_options_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        Canvas(10, 10, "white")  # type: ignore
    c = Canvas(10, 10, background="white")
    with pytest.raises(TypeError):
        c.group(None, 0.5)  # type: ignore
    with pytest.raises(TypeError):
        c.circle(0, 0, 1, "red")  # type: ignore
    assert c.document.children == ()


def test_batch_argument_names_match_the_model() -> None:
    # Canvas batch arguments are named after the batch node's fields.
    c = Canvas(10, 10)
    b = c.texts(x=[1], y=[2], texts=["a"], font="serif", size=3)
    assert b == pw.TextBatch(x=[1], y=[2], texts=["a"], font_family="serif", size=3)
    assert c.polylines(x=[0, 1], y=[0, 1], counts=[2]) == pw.PolylineBatch(
        x=[0, 1], y=[0, 1], counts=[2]
    )


def test_style_keywords() -> None:
    c = Canvas(10, 10)
    n = c.circle(
        0, 0, 1, fill=None, stroke=Stroke("red", width=3), fill_opacity=0.5, stroke_opacity=0.25
    )
    assert n.style == Style(
        fill=None, stroke=Stroke("red", width=3), fill_opacity=0.5, stroke_opacity=0.25
    )
    assert c.circle(0, 0, 1).style.fill is INHERIT


def test_batch_per_item_colors() -> None:
    c = Canvas(10, 10)
    colors = bytes(range(8))
    b = c.circles(cx=[0, 1], cy=0, r=1, fill=colors)
    assert isinstance(b, CircleBatch)
    assert b.fill_colors == colors
    assert b.style.fill is INHERIT
    b2 = c.circles(cx=[0, 1], cy=0, r=1, fill=[Color(1, 2, 3), "red"])
    assert b2.fill_colors == bytes([1, 2, 3, 255, 255, 0, 0, 255])
    b3 = c.circles(cx=[0, 1], cy=0, r=1, fill="red")
    assert b3.fill_colors is None
    assert b3.style.fill == Color(255, 0, 0)
    ln = c.lines(x1=[0, 1], y1=0, x2=1, y2=1, stroke=colors, stroke_width=2)
    assert ln.stroke_colors == colors
    assert ln.style.stroke == Stroke(INHERIT, width=2)


def test_nested_groups() -> None:
    c = Canvas(10, 10)
    c.circle(0, 0, 1)
    with c.group(transform=Affine.scale(2), fill="blue"):
        c.circle(1, 1, 1)
        with c.group():
            c.rect(0, 0, 1, 1)
        c.circle(2, 2, 1)
    doc = c.document
    outer = doc.children[1]
    assert isinstance(outer, Group)
    assert outer.transform == Affine.scale(2)
    assert outer.style.fill == Color(0, 0, 255)
    assert len(outer.children) == 3
    inner = outer.children[1]
    assert isinstance(inner, Group)
    assert inner.children == (Rect(0, 0, 1, 1),)


def test_error_paths_point_into_document() -> None:
    c = Canvas(10, 10)
    c.circle(0, 0, 1)
    c.circle(0, 0, 1)
    c.circle(0, 0, 1)
    with pytest.raises(ValidationError) as info:
        c.rect(0, 0, 1, 1, stroke=Stroke("black", width=1), fill="nope")
    assert info.value.path == "Document.children[3].style.fill"
    with pytest.raises(ValidationError) as info:
        c.circle(0, 0, -1)
    assert info.value.path == "Document.children[3].r"
    assert str(info.value) == "Document.children[3].r: must be >= 0, got -1.0"
    with c.group():
        c.circle(0, 0, 1)
        with pytest.raises(ValidationError) as info:
            c.circles(cx=[0, 1], cy=[0], r=1)
        assert info.value.path == "Document.children[3].children[1].cy"
    with pytest.raises(ValidationError) as info:
        c.line(0, 0, 1, 1, stroke=Stroke("black", width=-1))
    # A Stroke built by the caller fails before it reaches the canvas.
    assert info.value.path == "Stroke.width"
    # failed calls add nothing
    assert len(c.document.children) == 4


def test_group_error_path() -> None:
    c = Canvas(10, 10)
    with pytest.raises(ValidationError) as info, c.group(opacity=2):
        pass
    assert info.value.path == "Document.children[0].style.opacity"


def test_document_is_cached_and_immutable() -> None:
    c = Canvas(10, 10)
    c.circle(0, 0, 1)
    d1 = c.document
    assert c.document is d1
    c.circle(1, 1, 1)
    d2 = c.document
    assert d2 is not d1
    assert len(d1.children) == 1
    assert len(d2.children) == 2


def test_document_while_group_open() -> None:
    c = Canvas(10, 10)
    with c.group(), pytest.raises(PrawnError, match="group"):
        _ = c.document


def test_group_closes_on_exception() -> None:
    c = Canvas(10, 10)

    def draw() -> None:
        with c.group():
            c.circle(0, 0, 1)
            raise KeyError

    with pytest.raises(KeyError):
        draw()
    assert len(c.document.children) == 0


def test_canvas_rejects_bad_size() -> None:
    with pytest.raises(ValidationError) as info:
        Canvas(-1, 10)
    assert info.value.path == "Document.width"


def test_canvas_limits() -> None:
    c = Canvas(10, 10, limits=Limits(max_batch_length=2))
    c.circles(cx=[0, 1], cy=0, r=1)
    with pytest.raises(ValidationError, match="max_batch_length"):
        c.circles(cx=[0, 1, 2], cy=0, r=1)
    c2 = Canvas(10, 10, limits=Limits(max_depth=2))
    with pytest.raises(ValidationError, match="max_depth"), c2.group(), c2.group(), c2.group():
        c2.circle(0, 0, 1)
    c3 = Canvas(10, 10, limits=Limits(max_document_nodes=2))
    c3.circle(0, 0, 1)
    with pytest.raises(ValidationError, match="max_document_nodes"):
        c3.circle(0, 0, 1)


@settings(max_examples=50)
@given(ps.circle_batches())
def test_canvas_circles_match_model(b: CircleBatch) -> None:
    c = Canvas(10, 10)
    fill = b.fill_colors if b.fill_colors is not None else b.style.fill
    stroke = b.stroke_colors if b.stroke_colors is not None else b.style.stroke
    stroke_width = None
    if b.stroke_colors is not None and isinstance(b.style.stroke, Stroke):
        # The canvas only builds Stroke(INHERIT, width) for per-item stroke colors.
        assume(b.style.stroke == Stroke(INHERIT, b.style.stroke.width))
        stroke_width = b.style.stroke.width
    got = c.circles(
        cx=b.cx, cy=b.cy, r=b.r, fill=fill, stroke=stroke, stroke_width=stroke_width,
        opacity=b.style.opacity,
    )  # fmt: skip
    assert got == b
