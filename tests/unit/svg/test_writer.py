"""Golden-string tests for the SVG writer (DESIGN.md 4.5)."""

import pytest

from prawn import (
    INHERIT,
    Affine,
    BBox,
    Canvas,
    Circle,
    CircleBatch,
    Color,
    Document,
    Ellipse,
    Group,
    Line,
    LineBatch,
    Path,
    PathShape,
    Polygon,
    Polyline,
    PolylineBatch,
    Rect,
    RectBatch,
    Stroke,
    Style,
    Text,
    TextBatch,
)
from prawn.svg import to_svg

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">'


def doc(*children: object, **kw: object) -> Document:
    return Document(100, 50, children=children, **kw)  # type: ignore


def body(document: Document) -> list[str]:
    """The lines between the <svg> start and end tags."""
    lines = to_svg(document).split("\n")
    assert lines[0].startswith("<svg ")
    assert lines[-2] == "</svg>"
    assert lines[-1] == ""
    return lines[1:-2]


def test_empty_document() -> None:
    assert to_svg(doc()) == HEAD + "\n</svg>\n"


def test_document_size_view_box_and_background() -> None:
    d = Document(
        640.5, 480, background="white", view_box=BBox(-10, -20, 90, 30), children=[Circle(0, 0, 1)]
    )
    assert to_svg(d) == (
        '<svg xmlns="http://www.w3.org/2000/svg" width="640.5" height="480"'
        ' viewBox="-10 -20 100 50">\n'
        '  <rect data-prawn-background="true" x="-10" y="-20" width="100" height="50"'
        ' fill="#ffffff"/>\n'
        '  <circle cx="0" cy="0" r="1"/>\n'
        "</svg>\n"
    )


def test_background_without_view_box_covers_the_canvas() -> None:
    d = doc(background=Color(1, 2, 3, 4))
    assert body(d) == [
        '  <rect data-prawn-background="true" x="0" y="0" width="100" height="50"'
        ' fill="#01020304"/>'
    ]


def test_shapes() -> None:
    d = doc(
        Rect(1, 2, 3, 4),
        Rect(1, 2, 3, 4, rx=0.5),  # ry defaults to rx, as in SVG
        Circle(1.25, -2, 3),
        Ellipse(1, 2, 3, 4),
        Line(0, 0, 1e20, 1e-7),
        Polyline([(0, 0), (1, 2)]),
        Polygon([(0, 0), (1, 2), (3, -4.5)]),
        Polyline([]),
    )
    assert body(d) == [
        '  <rect x="1" y="2" width="3" height="4"/>',
        '  <rect x="1" y="2" width="3" height="4" rx="0.5" ry="0.5"/>',
        '  <circle cx="1.25" cy="-2" r="3"/>',
        '  <ellipse cx="1" cy="2" rx="3" ry="4"/>',
        '  <line x1="0" y1="0" x2="1e+20" y2="1e-07"/>',
        '  <polyline points="0,0 1,2"/>',
        '  <polygon points="0,0 1,2 3,-4.5"/>',
        '  <polyline points=""/>',
    ]


def test_floats_use_shortest_round_trip_form() -> None:
    d = doc(Circle(0.1 + 0.2, -0.0, 1 / 3))
    assert body(d) == ['  <circle cx="0.30000000000000004" cy="0" r="0.3333333333333333"/>']


def test_path_data() -> None:
    p = (
        Path()
        .move_to(0, 0)
        .line_to(1, 2)
        .hline_to(3)
        .vline_to(-4)
        .cubic_to(1, 2, 3, 4, 5, 6)
        .smooth_cubic_to(1, 2, 3, 4)
        .quad_to(1, 2, 3, 4)
        .smooth_quad_to(5, 6)
        .arc_to(5, 6, 30, True, False, 7, 8)
        .close()
    )
    assert body(doc(PathShape(p), PathShape(Path()))) == [
        '  <path d="M0 0 L1 2 H3 V-4 C1 2 3 4 5 6 S1 2 3 4 Q1 2 3 4 T5 6 A5 6 30 1 0 7 8 Z"/>',
        '  <path d=""/>',
    ]


def test_style_attributes_in_fixed_order() -> None:
    style = Style(
        opacity=0.5,
        stroke_opacity=0.25,
        stroke=Stroke(
            "red",
            2,
            cap="round",
            join="bevel",
            miter_limit=10,
            dash=(1, 2.5),
            dash_offset=-1,
        ),
        fill_rule="evenodd",
        fill_opacity=0.75,
        fill="#3a7",
    )
    assert body(doc(Circle(0, 0, 1, style=style))) == [
        '  <circle cx="0" cy="0" r="1" fill="#33aa77" fill-opacity="0.75" fill-rule="evenodd"'
        ' stroke="#ff0000" stroke-width="2" stroke-linecap="round" stroke-linejoin="bevel"'
        ' stroke-miterlimit="10" stroke-dasharray="1 2.5" stroke-dashoffset="-1"'
        ' stroke-opacity="0.25" opacity="0.5"/>'
    ]


def test_stroke_defaults_are_omitted_but_inherited_paint_keeps_width() -> None:
    d = doc(
        Line(0, 0, 1, 1, style=Style(stroke="black")),
        Line(0, 0, 1, 1, style=Style(stroke=Stroke(INHERIT))),
        Line(0, 0, 1, 1, style=Style(stroke=None, fill=None)),
    )
    assert body(d) == [
        '  <line x1="0" y1="0" x2="1" y2="1" stroke="#000000"/>',
        '  <line x1="0" y1="0" x2="1" y2="1" stroke-width="1"/>',
        '  <line x1="0" y1="0" x2="1" y2="1" fill="none" stroke="none"/>',
    ]


def test_groups_nest_with_indentation_and_transforms() -> None:
    inner = Group([Circle(0, 0, 1)], transform=Affine(1, 2, 3, 4, 5, 6))
    outer = Group(
        [inner, Group()],
        transform=Affine.translate(10, -2),
        style=Style(opacity=0.5, fill="red"),
    )
    assert body(doc(outer, Group(transform=Affine.scale(2)))) == [
        '  <g transform="translate(10 -2)" fill="#ff0000" opacity="0.5">',
        '    <g transform="matrix(1 2 3 4 5 6)">',
        '      <circle cx="0" cy="0" r="1"/>',
        "    </g>",
        "    <g/>",
        "  </g>",
        '  <g transform="matrix(2 0 0 2 0 0)"/>',
    ]


def test_text_is_escaped() -> None:
    t = Text(
        1,
        2,
        "a < b && c > \"d\" 'e'",
        font_family='Noto "Sans" & <x>',
        size=12,
        anchor="middle",
        baseline="hanging",
        style=Style(fill="black"),
    )
    assert body(doc(t)) == [
        '  <text x="1" y="2" font-family="Noto &quot;Sans&quot; &amp; &lt;x&gt;" font-size="12"'
        ' text-anchor="middle" dominant-baseline="hanging" fill="#000000">'
        "a &lt; b &amp;&amp; c &gt; \"d\" 'e'</text>"
    ]


def test_text_defaults_and_whitespace_preservation() -> None:
    d = doc(
        Text(0, 0, "plain words"),
        Text(0, 0, "  two\tspaces\r\nand lines "),
        Text(0, 0, ""),
    )
    assert to_svg(d) == (
        HEAD + "\n"
        '  <text x="0" y="0" font-family="sans-serif" font-size="16">plain words</text>\n'
        '  <text x="0" y="0" font-family="sans-serif" font-size="16" xml:space="preserve">'
        "  two\tspaces&#13;\nand lines </text>\n"
        '  <text x="0" y="0" font-family="sans-serif" font-size="16"></text>\n'
        "</svg>\n"
    )


def test_circle_batch_with_shared_style() -> None:
    b = CircleBatch(cx=[1, 2], cy=[3, 4], r=0.5, style=Style(fill="steelblue", opacity=0.5))
    assert body(doc(b)) == [
        '  <g data-prawn-batch="circle" fill="#4682b4" opacity="0.5">',
        '    <circle cx="1" cy="3" r="0.5"/>',
        '    <circle cx="2" cy="4" r="0.5"/>',
        "  </g>",
    ]


def test_batch_per_item_colors() -> None:
    b = LineBatch(
        x1=[0, 1],
        y1=0,
        x2=1,
        y2=[2, 3],
        style=Style(stroke=Stroke(INHERIT, 2, cap="round")),
        stroke_colors=bytes([255, 0, 0, 255, 0, 0, 255, 128]),
    )
    assert body(doc(b)) == [
        '  <g data-prawn-batch="line" stroke-width="2" stroke-linecap="round">',
        '    <line x1="0" y1="0" x2="1" y2="2" stroke="#ff0000"/>',
        '    <line x1="1" y1="0" x2="1" y2="3" stroke="#0000ff80"/>',
        "  </g>",
    ]


def test_rect_and_polyline_batches() -> None:
    r = RectBatch(x=[0], y=[1], w=[2], h=[3], fill_colors=bytes([1, 2, 3, 255]))
    p = PolylineBatch(x=[0, 1, 2], y=[3, 4, 5], counts=[2, 0, 1])
    assert body(doc(r, p)) == [
        '  <g data-prawn-batch="rect">',
        '    <rect x="0" y="1" width="2" height="3" fill="#010203"/>',
        "  </g>",
        '  <g data-prawn-batch="polyline">',
        '    <polyline points="0,3 1,4"/>',
        '    <polyline points=""/>',
        '    <polyline points="2,5"/>',
        "  </g>",
    ]


def test_text_batch() -> None:
    b = TextBatch(
        x=[1, 2],
        y=0,
        texts=["a<b", " x "],
        size=[10, 12],
        font_family="serif",
        anchor="end",
    )
    assert body(doc(b)) == [
        '  <g data-prawn-batch="text" font-family="serif" text-anchor="end">',
        '    <text x="1" y="0" font-size="10">a&lt;b</text>',
        '    <text x="2" y="0" font-size="12" xml:space="preserve"> x </text>',
        "  </g>",
    ]


def test_empty_batch_keeps_its_opacity_and_color_columns_on_the_group() -> None:
    b = CircleBatch(cx=[], cy=[], r=[], style=Style(opacity=0.5))
    c = RectBatch(x=[], y=[], w=[], h=[], fill_colors=b"", stroke_colors=b"")
    assert body(doc(b, c)) == [
        '  <g data-prawn-batch="circle" opacity="0.5"/>',
        '  <g data-prawn-batch="rect" data-prawn-colors="fill stroke"/>',
    ]


def test_output_is_deterministic() -> None:
    d = doc(Circle(1, 2, 3, style=Style(fill="red", stroke="blue")), Text(0, 0, "x"))
    assert to_svg(d) == to_svg(d)


def test_bad_text_mode_and_bad_document() -> None:
    with pytest.raises(ValueError, match="text"):
        to_svg(doc(), text="paths")  # type: ignore
    with pytest.raises(TypeError, match="Document"):
        to_svg(Circle(0, 0, 1))  # type: ignore


def test_canvas_to_svg_delegates() -> None:
    c = Canvas(100, 50)
    c.circle(1, 2, 3)
    assert c.to_svg() == to_svg(c.document)


def test_deep_documents_do_not_hit_the_recursion_limit() -> None:
    from prawn import Limits

    with Limits(max_depth=3000).use():
        node: object = Circle(0, 0, 1)
        for _ in range(2500):
            node = Group([node])
        d = doc(node)
    text = to_svg(d)
    assert text.count("<g>") == 2500
