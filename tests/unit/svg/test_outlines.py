"""``to_svg(text="outlines")``: text written as <path> glyph outlines (DESIGN.md 4.5, 4.6)."""

import pytest

from prawn import (
    INHERIT,
    Canvas,
    Circle,
    Color,
    Document,
    Group,
    Node,
    PathShape,
    Stroke,
    Style,
    Text,
    TextBatch,
)
from prawn.font import Font, FontError
from prawn.lower import lower
from prawn.svg import parse, to_svg

FONT = Font.default()


def doc(*children: Node) -> Document:
    return Document(100, 50, children=children)


def test_text_becomes_its_outline_path() -> None:
    style = Style(fill="red", stroke=Stroke("blue", 0.5), opacity=0.5)
    t = Text(10, 20, "Hi fi", size=12, anchor="middle", baseline="central", style=style)
    out = to_svg(doc(t), text="outlines")
    assert "<text" not in out
    path = FONT.text_path("Hi fi", 12, 10, 20, anchor="middle", baseline="central")
    assert parse(out) == doc(PathShape(path, style=style))
    assert to_svg(doc(t)) != out  # the default still writes <text>


def test_outlines_render_like_the_text() -> None:
    t = Text(10, 20, "Ag", size=14, style=Style(fill="green"))
    exact = lower(doc(t), glyph_masks=False)  # the exact route: text as its outline path
    assert lower(parse(to_svg(doc(t), text="outlines"))) == exact


def test_text_batch_becomes_a_group_of_paths() -> None:
    b = TextBatch(
        x=[10, 60],
        y=[20, 40],
        texts=["ab", "Ωx"],
        size=[12, 18],
        anchor="end",
        style=Style(stroke=Stroke(INHERIT, 2), opacity=0.5),
        fill_colors=bytes((255, 0, 0, 255, 0, 0, 255, 128)),
        stroke_colors=bytes((0, 255, 0, 255, 0, 0, 0, 255)),
    )
    out = to_svg(doc(b), text="outlines")
    assert "data-prawn-batch" not in out
    labels = [
        PathShape(
            FONT.text_path(t, s, x, y, anchor="end"),
            style=Style(fill=Color(*f), stroke=Stroke(Color(*k), 2)),
        )
        for t, s, x, y, f, k in [
            ("ab", 12, 10, 20, (255, 0, 0, 255), (0, 255, 0, 255)),
            ("Ωx", 18, 60, 40, (0, 0, 255, 128), (0, 0, 0, 255)),
        ]
    ]
    assert parse(out) == doc(Group(labels, style=Style(stroke=Stroke(INHERIT, 2), opacity=0.5)))


def test_text_that_draws_nothing_is_left_out() -> None:
    d = doc(
        Text(1, 2, ""),
        Text(1, 2, "   "),
        Text(1, 2, "a", size=0),
        TextBatch(x=[1, 2], y=0, texts=["", " "]),
        Circle(1, 1, 1),
    )
    assert parse(to_svg(d, text="outlines")) == doc(Group([]), Circle(1, 1, 1))


def test_outlines_need_a_registered_font() -> None:
    with pytest.raises(FontError, match="no font registered"):
        to_svg(doc(Text(1, 2, "a", font_family="Unregistered 42")), text="outlines")
    # Text-free documents and <text> output never look at fonts.
    assert to_svg(doc(Text(1, 2, "a", font_family="Unregistered 42")))


def test_outlines_inside_groups_and_canvas() -> None:
    c = Canvas(100, 50)
    with c.group(fill="red"):
        c.text(5, 30, "x")
    out = c.to_svg(text="outlines")
    assert out == to_svg(c.document, text="outlines")
    (g,) = parse(out).children
    assert isinstance(g, Group)
    assert g.children == (PathShape(FONT.text_path("x", 16, 5, 30)),)
