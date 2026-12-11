"""The SVG reader: the supported subset, strict and lenient modes (DESIGN.md 4.5)."""

import array

import pytest

from prawn import (
    INHERIT,
    Affine,
    BBox,
    Circle,
    CircleBatch,
    Color,
    Document,
    Ellipse,
    FillRule,
    Group,
    Limits,
    Line,
    LineBatch,
    LineCap,
    LineJoin,
    Path,
    PathShape,
    Point,
    Polygon,
    Polyline,
    PolylineBatch,
    Rect,
    RectBatch,
    Stroke,
    Style,
    SvgParseError,
    Text,
    TextAnchor,
    TextBaseline,
    TextBatch,
    UnsupportedFeatureError,
)
from prawn.svg import SvgWarning, parse, parse_with_warnings, to_svg

NS = 'xmlns="http://www.w3.org/2000/svg"'


def svg(inner: str, attrs: str = 'width="100" height="50"') -> str:
    return f"<svg {NS} {attrs}>{inner}</svg>"


def one(inner: str) -> object:
    d = parse(svg(inner))
    assert len(d.children) == 1
    return d.children[0]


def lenient(inner: str, attrs: str = 'width="100" height="50"') -> tuple[Document, list[str]]:
    d, warnings = parse_with_warnings(svg(inner, attrs))
    assert all(isinstance(w, SvgWarning) for w in warnings)
    return d, [str(w) for w in warnings]


# --- document ---------------------------------------------------------------


def test_minimal_document() -> None:
    assert parse(svg("")) == Document(100, 50)


def test_bytes_input_and_xml_declaration() -> None:
    data = ('<?xml version="1.0" encoding="UTF-8"?>\n' + svg("<!-- hi -->")).encode()
    assert parse(data) == Document(100, 50)
    assert parse(b"\xef\xbb\xbf" + data) == Document(100, 50)


def test_utf16_bytes() -> None:
    data = svg('<text x="0" y="0">Δt</text>').encode("utf-16")
    d = parse(data)
    assert d.children == (Text(0, 0, "Δt"),)


def test_no_namespace_is_accepted() -> None:
    assert parse('<svg width="1" height="2"/>') == Document(1, 2)


def test_view_box_and_px_units() -> None:
    d = parse(svg("", 'width="100px" height="50" viewBox="-1, 2 10 20"'))
    assert d.view_box == BBox(-1, 2, 9, 22)
    assert d.width == 100


def test_size_defaults_to_view_box() -> None:
    d = parse(f'<svg {NS} viewBox="0 0 30 40"/>')
    assert (d.width, d.height) == (30, 40)


def test_missing_size_is_an_error() -> None:
    with pytest.raises(SvgParseError, match="width"):
        parse(f"<svg {NS}/>")


def test_background_rect() -> None:
    d = parse(
        svg(
            '<rect data-prawn-background="true" x="0" y="0" width="100" height="50" fill="red"/>'
            '<circle r="1"/>'
        )
    )
    assert d.background == Color(255, 0, 0)
    assert d.children == (Circle(0, 0, 1),)


def test_root_must_be_svg() -> None:
    with pytest.raises(SvgParseError, match="root"):
        parse(f"<g {NS}/>")


def test_root_style_wraps_children_in_a_group() -> None:
    d = parse(svg('<circle r="1"/>', 'width="1" height="1" fill="red"'))
    assert d.children == (Group([Circle(0, 0, 1)], style=Style(fill="red")),)


# --- shapes ------------------------------------------------------------------


def test_shapes() -> None:
    d = parse(
        svg(
            '<rect x="1" y="2" width="3" height="4" rx="1"/>'
            '<circle cx="1" cy="2" r="3"/>'
            '<ellipse cx="1" cy="2" rx="3" ry="4"/>'
            '<line x1="1" y1="2" x2="3" y2="4"/>'
            '<polyline points="1,2 3,4"/>'
            '<polygon points="1 2,3-4 .5.5"/>'
            '<path d="M1 2L3 4z"/>'
        )
    )
    assert d.children == (
        Rect(1, 2, 3, 4, rx=1, ry=1),
        Circle(1, 2, 3),
        Ellipse(1, 2, 3, 4),
        Line(1, 2, 3, 4),
        Polyline([(1, 2), (3, 4)]),
        Polygon([(1, 2), (3, -4), (0.5, 0.5)]),
        PathShape(Path().move_to(1, 2).line_to(3, 4).close()),
    )


def test_missing_geometry_defaults_to_zero() -> None:
    assert one("<circle/>") == Circle(0, 0, 0)
    assert one("<rect/>") == Rect(0, 0, 0, 0)
    assert one("<path/>") == PathShape(Path())
    assert one("<polyline/>") == Polyline([])


def test_ry_alone_sets_rx() -> None:
    assert one('<rect width="1" height="1" ry="0.25"/>') == Rect(0, 0, 1, 1, rx=0.25, ry=0.25)


def test_shape_transform_becomes_a_group() -> None:
    assert one('<circle r="1" transform="translate(1,2)"/>') == Group(
        [Circle(0, 0, 1)], transform=Affine.translate(1, 2)
    )


# --- style -------------------------------------------------------------------


def test_presentation_attributes() -> None:
    node = one(
        '<circle r="1" fill="#3a7" fill-opacity="0.5" fill-rule="evenodd" stroke="blue"'
        ' stroke-width="2px" stroke-linecap="round" stroke-linejoin="bevel"'
        ' stroke-miterlimit="8" stroke-dasharray="1, 2 3" stroke-dashoffset="-1"'
        ' stroke-opacity="25%" opacity="1"/>'
    )
    assert node == Circle(
        0,
        0,
        1,
        style=Style(
            fill="#3a7",
            fill_opacity=0.5,
            fill_rule=FillRule.EVENODD,
            stroke=Stroke(
                "blue",
                2,
                cap=LineCap.ROUND,
                join=LineJoin.BEVEL,
                miter_limit=8,
                dash=(1, 2, 3),
                dash_offset=-1,
            ),
            stroke_opacity=0.25,
        ),
    )


def test_style_attribute_overrides_presentation_attributes() -> None:
    node = one(
        '<circle r="1" fill="red" stroke-width="1"'
        ' style="fill: blue ; STROKE-WIDTH:3;;opacity:.5"/>'
    )
    assert isinstance(node, Circle)
    assert node.style == Style(fill="blue", stroke=Stroke(INHERIT, 3), opacity=0.5)


def test_none_and_inherit_keywords() -> None:
    node = one('<circle r="1" fill="none" stroke="inherit" fill-rule="inherit"/>')
    assert isinstance(node, Circle)
    assert node.style == Style(fill=None)


def test_stroke_subproperties_without_paint_inherit_the_paint() -> None:
    node = one('<line stroke-width="3"/>')
    assert isinstance(node, Line)
    assert node.style.stroke == Stroke(INHERIT, 3)


def test_dasharray_none_and_all_zero() -> None:
    a = one('<line stroke="red" stroke-dasharray="none"/>')
    b = one('<line stroke="red" stroke-dasharray="0 0"/>')
    assert isinstance(a, Line)
    assert isinstance(b, Line)
    assert a.style.stroke == Stroke("red")
    assert b.style.stroke == Stroke("red")


def test_opacity_out_of_range_is_clamped() -> None:
    node = one('<circle opacity="2" fill-opacity="-1"/>')
    assert isinstance(node, Circle)
    assert node.style == Style(opacity=1, fill_opacity=0)


def test_group_with_transform_list() -> None:
    node = one(
        '<g transform="translate(10) rotate(90, 1, 1) , scale(2 3)skewX(0) matrix(1,0,0,1,0,0)">'
        '<circle r="1"/></g>'
    )
    assert isinstance(node, Group)
    expected = (
        Affine.translate(10)
        @ Affine.rotate(90, (1, 1))
        @ Affine.scale(2, 3)
        @ Affine.skew_x(0)
        @ Affine()
    )
    assert node.transform == expected
    assert node.children == (Circle(0, 0, 1),)


# --- text --------------------------------------------------------------------


def test_text() -> None:
    node = one(
        '<text x="1" y="2" font-family="Noto Sans" font-size="12" text-anchor="middle"'
        ' dominant-baseline="central" fill="red">a &amp; b</text>'
    )
    assert node == Text(
        1,
        2,
        "a & b",
        font_family="Noto Sans",
        size=12,
        anchor=TextAnchor.MIDDLE,
        baseline=TextBaseline.CENTRAL,
        style=Style(fill="red"),
    )


def test_text_style_properties_and_quotes() -> None:
    node = one("<text style=\"font-family: 'My Font'; font-size: 9px\">x</text>")
    assert isinstance(node, Text)
    assert (node.font_family, node.size) == ("My Font", 9)


def test_text_whitespace_collapses_unless_preserved() -> None:
    a = one("<text>\n   hello\t  world \n</text>")
    b = one('<text xml:space="preserve">\n  hi  </text>')
    assert isinstance(a, Text)
    assert isinstance(b, Text)
    assert a.content == "hello world"
    assert b.content == "\n  hi  "


def test_text_cdata_and_character_references() -> None:
    node = one('<text xml:space="preserve"><![CDATA[<a>]]>&#13;&#x394;</text>')
    assert isinstance(node, Text)
    assert node.content == "<a>\rΔ"


def test_dominant_baseline_auto_is_alphabetic() -> None:
    node = one('<text dominant-baseline="auto">x</text>')
    assert isinstance(node, Text)
    assert node.baseline == TextBaseline.ALPHABETIC


# --- batches -----------------------------------------------------------------


def test_circle_batch_is_coalesced() -> None:
    node = one(
        '<g data-prawn-batch="circle" fill="red" opacity="0.5">'
        '<circle cx="1" cy="2" r="3"/><circle cx="4" cy="5" r="6" opacity="1"/>'
        "</g>"
    )
    assert node == CircleBatch(cx=[1, 4], cy=[2, 5], r=[3, 6], style=Style(fill="red", opacity=0.5))


def test_batch_items_with_their_own_opacity_are_not_coalesced() -> None:
    # Opacity on an item applies to that item alone, which a batch (one
    # group-like opacity, DESIGN.md 4.5) cannot express.
    items = '<circle r="1" opacity="0.5"/><circle r="2" opacity="0.5"/>'
    with pytest.raises(UnsupportedFeatureError, match="opacity"):
        parse(svg(f'<g data-prawn-batch="circle">{items}</g>'))
    d, warns = parse_with_warnings(svg(f'<g data-prawn-batch="circle" opacity="0.25">{items}</g>'))
    assert d.children == (
        Group(
            [Circle(0, 0, 1, style=Style(opacity=0.5)), Circle(0, 0, 2, style=Style(opacity=0.5))],
            style=Style(opacity=0.25),
        ),
    )
    assert any("opacity" in w.message for w in warns)


def test_batch_per_item_colors() -> None:
    node = one(
        '<g data-prawn-batch="rect" stroke-width="2">'
        '<rect width="1" height="2" fill="#01020304" stroke="red"/>'
        '<rect x="3" width="1" height="2" fill="blue" stroke="#00ff00"/>'
        "</g>"
    )
    assert node == RectBatch(
        x=[0, 3],
        y=0,
        w=1,
        h=2,
        style=Style(stroke=Stroke(INHERIT, 2)),
        fill_colors=bytes([1, 2, 3, 4, 0, 0, 255, 255]),
        stroke_colors=bytes([255, 0, 0, 255, 0, 255, 0, 255]),
    )


def test_line_polyline_and_text_batches() -> None:
    d = parse(
        svg(
            '<g data-prawn-batch="line"><line x1="1" y1="2" x2="3" y2="4"/></g>'
            '<g data-prawn-batch="polyline"><polyline points="0,1 2,3"/><polyline/>'
            '<polyline points="4,5"/></g>'
            '<g data-prawn-batch="text" font-family="serif" dominant-baseline="hanging">'
            '<text x="1" y="2" font-size="9">a</text><text>b</text></g>'
        )
    )
    assert d.children == (
        LineBatch(x1=[1], y1=[2], x2=[3], y2=[4]),
        PolylineBatch(x=[0, 2, 4], y=[1, 3, 5], counts=array.array("q", [2, 0, 1])),
        TextBatch(
            x=[1, 0],
            y=[2, 0],
            texts=["a", "b"],
            size=[9, 16],
            font_family="serif",
            baseline="hanging",
        ),
    )


def test_empty_batch_takes_opacity_from_the_group() -> None:
    node = one('<g data-prawn-batch="circle" opacity="0.5"/>')
    assert node == CircleBatch(cx=[], cy=[], r=[], style=Style(opacity=0.5))


def test_batch_group_transform_wraps_the_batch_and_opacity_stays_on_it() -> None:
    node = one(
        '<g data-prawn-batch="circle" transform="translate(1 2)" opacity="0.5"><circle r="1"/></g>'
    )
    assert node == Group(
        [CircleBatch(cx=[0], cy=[0], r=[1], style=Style(opacity=0.5))],
        transform=Affine.translate(1, 2),
    )


def test_unmarked_groups_stay_individual_nodes() -> None:
    node = one('<g><circle r="1"/><circle r="2"/></g>')
    assert node == Group([Circle(0, 0, 1), Circle(0, 0, 2)])


@pytest.mark.parametrize(
    ("inner", "match"),
    [
        ('<g data-prawn-batch="circle"><rect/></g>', "rect"),
        ('<g data-prawn-batch="circle"><circle/><circle fill="red"/></g>', "fill"),
        ('<g data-prawn-batch="circle"><circle opacity="1"/><circle opacity=".5"/></g>', "opacity"),
        ('<g data-prawn-batch="circle"><circle fill="none"/></g>', "fill"),
        ('<g data-prawn-batch="circle"><circle id="x"/></g>', "id"),
        ('<g data-prawn-batch="ellipse"/>', "ellipse"),
    ],
)
def test_malformed_batches_strict(inner: str, match: str) -> None:
    with pytest.raises((UnsupportedFeatureError, SvgParseError), match=match):
        parse(svg(inner))


def test_malformed_batch_degrades_to_a_group_when_lenient() -> None:
    d, warnings = lenient(
        '<g data-prawn-batch="circle" stroke-width="2">'
        '<circle cx="1" stroke="red"/><circle cx="2"/><rect width="1" height="1"/></g>'
    )
    assert d.children == (
        Group(
            [
                Circle(1, 0, 0, style=Style(stroke=Stroke("red", 2))),
                Circle(2, 0, 0),
                Rect(0, 0, 1, 1),
            ],
            style=Style(stroke=Stroke(INHERIT, 2)),
        ),
    )
    assert len(warnings) == 1
    assert "batch" in warnings[0]


def test_mixed_colors_degrade_when_lenient() -> None:
    d, warnings = lenient('<g data-prawn-batch="circle"><circle/><circle fill="red"/></g>')
    assert d.children == (Group([Circle(0, 0, 0), Circle(0, 0, 0, style=Style(fill="red"))]),)
    assert len(warnings) == 1


# --- strict vs lenient -------------------------------------------------------


@pytest.mark.parametrize(
    ("inner", "match"),
    [
        ("<use/>", "use"),
        ("<defs/>", "defs"),
        ("<title>x</title>", "title"),
        ('<circle id="a"/>', "id"),
        ('<circle r="1em"/>', "em"),
        ('<circle r="10%"/>', "%"),
        ('<circle fill="url(#g)"/>', "url"),
        ('<circle fill="currentColor"/>', "currentColor"),
        ('<rect xmlns:xl="http://www.w3.org/1999/xlink" xl:href="x"/>', "href"),
        ("<text>a<tspan>b</tspan></text>", "tspan"),
        ('<text x="1 2">a</text>', "x"),
        ('<g font-family="serif"/>', "font-family"),
        ('<circle style="fill: red !important"/>', "important"),
        ('<circle style="filter: blur(1px)"/>', "filter"),
        ('<line stroke-linejoin="arcs"/>', "arcs"),
        ('<line stroke="none" stroke-width="2"/>', "stroke-width"),
        ("<svg/>", "svg"),
        ("<g>stray text</g>", "text"),
    ],
)
def test_unsupported_features_strict(inner: str, match: str) -> None:
    with pytest.raises(UnsupportedFeatureError, match=match):
        parse(svg(inner))


@pytest.mark.parametrize(
    ("inner", "match"),
    [
        ('<circle r="-1"/>', "r"),
        ('<circle r="abc"/>', "r"),
        ('<circle fill="#ggg"/>', "fill"),
        ('<polyline points="1 2 3"/>', "points"),
        ('<g transform="rotate(1 2)"/>', "transform"),
        ('<g transform="translate(1"/>', "transform"),
        ('<line stroke-miterlimit="0.5"/>', "miterlimit"),
        ('<line stroke-dasharray="1 -2"/>', "dasharray"),
        ('<path d="L1 2"/>', "d"),
        ('<g data-prawn-batch="circle"><circle r="x"/></g>', "r"),
    ],
)
def test_invalid_values_strict(inner: str, match: str) -> None:
    with pytest.raises(SvgParseError, match=match):
        parse(svg(inner))


def test_errors_name_the_element() -> None:
    with pytest.raises(UnsupportedFeatureError, match=r"/svg/g\[1\]/circle\[0\]@id"):
        parse(svg('<circle/><g><circle id="x"/></g>'))


def test_lenient_drops_and_warns() -> None:
    d, warnings = lenient(
        '<use/><circle id="a" r="2" fill="url(#g)"/><circle r="1em"/>'
        '<path d="M0 0 L1 1 L2"/><text>a<tspan>b</tspan>c</text>'
    )
    assert d.children == (
        Circle(0, 0, 2),
        Circle(0, 0, 0),
        PathShape(Path().move_to(0, 0).line_to(1, 1)),
        Text(0, 0, "ac"),
    )
    assert len(warnings) == 6
    assert warnings[0].startswith("/svg/use[0]: ")
    assert any("@id" in w for w in warnings)


def test_parse_lenient_emits_python_warnings() -> None:
    with pytest.warns(SvgWarning, match="use"):
        d = parse(svg("<use/>"), strict=False)
    assert d == Document(100, 50)


def test_warning_attributes() -> None:
    _, warnings = parse_with_warnings(svg("<use/>"))
    (w,) = warnings
    assert w.location == "/svg/use[0]"
    assert "use" in w.message


def test_limits_argument() -> None:
    with pytest.raises(SvgParseError, match="max_depth"):
        parse(svg("<g><g><g/></g></g>"), limits=Limits(max_depth=2))
    assert parse(svg("<g><g/></g>"), limits=Limits(max_depth=2)) == Document(
        100, 50, children=[Group([Group()])]
    )


def test_round_trip_of_a_small_document() -> None:
    d = Document(
        10,
        20,
        background="white",
        view_box=BBox(0.1, 0.2, 0.30000000000000004, 5),
        children=[
            Group(
                [Circle(1, 2, 3), Text(0, 0, " a  b ")],
                transform=Affine.rotate(30),
                style=Style(stroke=Stroke("red", 2, dash=(1, 2))),
            ),
            Polygon([Point(0, 0), Point(1, 1)]),
        ],
    )
    assert parse(to_svg(d)) == d


def test_batch_with_group_fill_and_item_fills() -> None:
    inner = '<g data-prawn-batch="circle" fill="red"><circle fill="blue"/></g>'
    with pytest.raises(SvgParseError, match="fill"):
        parse(svg(inner))
    d, warnings = lenient(inner)
    assert d.children == (
        Group([Circle(0, 0, 0, style=Style(fill="blue"))], style=Style(fill="red")),
    )
    assert len(warnings) == 1


def test_degraded_batch_keeps_its_transform_and_text_properties() -> None:
    d, warnings = lenient(
        '<g data-prawn-batch="text" transform="translate(1 2)" font-family="serif">'
        '<text x="1" font-size="8">a</text><text fill="red">b</text></g>'
    )
    assert d.children == (
        Group(
            [
                Text(1, 0, "a", font_family="serif", size=8),
                Text(0, 0, "b", font_family="serif", style=Style(fill="red")),
            ],
            transform=Affine.translate(1, 2),
        ),
    )
    assert len(warnings) == 1


def test_data_prawn_colors_only_on_batches() -> None:
    with pytest.raises(UnsupportedFeatureError, match="data-prawn-colors"):
        parse(svg('<g data-prawn-colors="fill"/>'))
    assert one('<g data-prawn-batch="line" data-prawn-colors="stroke"/>') == LineBatch(
        x1=[], y1=[], x2=[], y2=[], stroke_colors=b""
    )


def test_unsupported_root_attributes() -> None:
    with pytest.raises(UnsupportedFeatureError, match="preserveAspectRatio"):
        parse(svg("", 'width="1" height="1" preserveAspectRatio="none"'))
    with pytest.raises(UnsupportedFeatureError, match="transform"):
        parse(svg("", 'width="1" height="1" transform="scale(2)"'))
    with pytest.raises(UnsupportedFeatureError, match="mm"):
        parse(svg("", 'width="10mm" height="1"'))


def test_lenient_root_falls_back_to_view_box_size() -> None:
    d, warnings = lenient("", 'width="10mm" height="-1" viewBox="0 0 3 4"')
    assert (d.width, d.height) == (3, 4)
    assert len(warnings) == 2
