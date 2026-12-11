"""SVG reader and writer hardening: review regressions and edge branches (DESIGN.md 4.5)."""

import array
import tracemalloc
from typing import cast

import pytest

from prawn import (
    INHERIT,
    BBox,
    Circle,
    CircleBatch,
    Color,
    Document,
    Group,
    Limits,
    Line,
    Path,
    PathShape,
    Polyline,
    PolylineBatch,
    Rect,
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
from prawn.svg import reader as svg_reader

NS = 'xmlns="http://www.w3.org/2000/svg"'


def svg(inner: str, attrs: str = 'width="100" height="50"') -> str:
    return f"<svg {NS} {attrs}>{inner}</svg>"


def lenient(inner: str, attrs: str = 'width="100" height="50"') -> tuple[Document, list[str]]:
    d, warnings = parse_with_warnings(svg(inner, attrs))
    return d, [str(w) for w in warnings]


# --- the background rect must be exactly what the writer produces ---------------

BG = 'data-prawn-background="true"'


@pytest.mark.parametrize(
    "rect",
    [
        f'<rect {BG} x="3" y="3" width="1" height="1" fill="red"/>',  # does not cover the canvas
        f'<rect {BG} x="0" y="0" width="100" height="50" fill="red" stroke="blue"/>',
        f'<rect {BG} x="0" y="0" width="100" height="50" fill="red" opacity="0.5"/>',
        f'<rect {BG} x="0" y="0" width="100" height="50" fill="red" transform="scale(2)"/>',
        f'<rect {BG} x="0" y="0" width="100" height="50" fill="red" rx="2"/>',
        f'<rect {BG} x="0" y="0" width="100" height="50"/>',  # no fill: black, not "no background"
        f'<rect {BG} x="0" y="0" width="100" height="50" fill="none"/>',
        f'<rect {BG} x="0" y="0" width="100" height="50" fill="inherit"/>',
        f'<rect {BG} x="0" y="0" width="100" fill="red"/>',
        '<rect data-prawn-background="yes" x="0" y="0" width="100" height="50" fill="red"/>',
    ],
)
def test_a_rect_that_is_not_a_writer_background_is_not_swallowed(rect: str) -> None:
    with pytest.raises(UnsupportedFeatureError, match="data-prawn-background"):
        parse(svg(rect))
    d, warnings = lenient(rect)
    assert d.background is None
    assert len(d.children) == 1
    assert isinstance(d.children[0], (Rect, Group))
    assert any("data-prawn-background" in w for w in warnings)


def test_mismatched_background_keeps_its_style_when_lenient() -> None:
    d, _ = lenient(f'<rect {BG} x="3" y="4" width="1" height="2" fill="red" stroke="blue"/>')
    assert d.children == (
        Rect(3, 4, 1, 2, style=Style(fill=Color(255, 0, 0), stroke=Stroke(Color(0, 0, 255)))),
    )


def test_background_rect_must_match_the_view_box() -> None:
    attrs = 'width="100" height="50" viewBox="-1 -2 10 20"'
    ok = f'<rect {BG} x="-1" y="-2" width="10" height="20" fill="#0000ff80"/>'
    d = parse(svg(ok, attrs))
    assert d.background == Color(0, 0, 255, 128)
    assert d.view_box == BBox(-1, -2, 9, 18)
    canvas = f'<rect {BG} x="0" y="0" width="100" height="50" fill="red"/>'
    with pytest.raises(UnsupportedFeatureError, match="data-prawn-background"):
        parse(svg(canvas, attrs))


def test_background_px_units_and_size_from_view_box() -> None:
    d = parse(
        svg(f'<rect {BG} x="0" y="0" width="4px" height="3" fill="red"/>', 'viewBox="0 0 4 3"')
    )
    assert d == Document(4, 3, background="red", view_box=BBox(0, 0, 4, 3))


def test_only_the_first_root_child_can_be_the_background() -> None:
    rect = f'<rect {BG} x="0" y="0" width="100" height="50" fill="red"/>'
    with pytest.raises(UnsupportedFeatureError, match="data-prawn-background"):
        parse(svg("<circle/>" + rect))
    with pytest.raises(UnsupportedFeatureError, match="data-prawn-background"):
        parse(svg(f"<g>{rect}</g>"))


# --- lenient warnings are bounded --------------------------------------------


def test_lenient_warnings_are_capped() -> None:
    n = svg_reader.MAX_WARNINGS + 500
    d, warnings = parse_with_warnings(svg("<x/>" * n))
    assert d == Document(100, 50)
    assert len(warnings) == svg_reader.MAX_WARNINGS + 1
    last = warnings[-1]
    assert isinstance(last, SvgWarning)
    assert "500 more" in last.message


def test_deeply_nested_warnings_do_not_amplify_memory() -> None:
    # 250 levels of <g> make every location ~2 KB long; 20k warnings would be ~40 MB.
    text = svg("<g>" * 250 + "<x/>" * 20_000 + "</g>" * 250)
    tracemalloc.start()
    try:
        parse_with_warnings(text)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20_000_000


def test_long_values_do_not_make_long_messages() -> None:
    value = "x" * 100_000
    for inner in (
        f'<circle fill="{value}"/>',
        f'<circle style="{value}"/>',
        f'<text text-anchor="{value}">a</text>',
        f'<g data-prawn-batch="{value}"/>',
    ):
        _, warnings = lenient(inner)
        assert warnings
        assert all(len(w) < 1000 for w in warnings)
        with pytest.raises((SvgParseError, UnsupportedFeatureError)) as info:
            parse(svg(inner))
        assert len(str(info.value)) < 1000


# --- limits while degrading and coalescing ------------------------------------


def test_degrading_a_batch_counts_its_items_as_nodes_first() -> None:
    items = '<circle r="1"/>' * 50
    text = svg(f'<g data-prawn-batch="circle">{items}<rect/></g>')
    with pytest.raises(SvgParseError, match="more than max_document_nodes=10"):
        parse_with_warnings(text, limits=Limits(max_document_nodes=10))


def test_polyline_batch_vertex_count_is_limited() -> None:
    text = svg('<g data-prawn-batch="polyline"><polyline points="0 0 1 1 2 2 3 3 4 4"/></g>')
    with pytest.raises(SvgParseError, match="max_batch_length=3"):
        parse(text, limits=Limits(max_batch_length=3))


def test_limits_must_be_a_limits() -> None:
    with pytest.raises(TypeError, match="Limits"):
        parse(svg(""), limits=cast(Limits, {"max_depth": 1}))


def test_expat_entity_handlers_are_a_second_line_of_defense() -> None:
    with pytest.raises(SvgParseError, match="DOCTYPE and ENTITY"):
        svg_reader._forbid("svg", None, None, 0)


# --- 'inherit' means "not specified" for text properties too -------------------


def test_inherit_on_text_properties_is_unspecified() -> None:
    d = parse(
        svg(
            '<text font-family="inherit" font-size="inherit" text-anchor="inherit"'
            ' dominant-baseline="inherit">a</text>'
        )
    )
    assert d.children == (Text(0, 0, "a"),)


# --- branches that were not covered ------------------------------------------


@pytest.mark.parametrize(
    ("data", "content"),
    [
        (svg("<text>é</text>").encode("utf-16-le"), "é"),
        (svg("<text>é</text>").encode("utf-16-be"), "é"),
        (
            ('<?xml version="1.0" encoding="ISO-8859-1"?>' + svg("<text>é</text>")).encode(
                "latin-1"
            ),
            "é",
        ),
    ],
)
def test_encodings(data: bytes, content: str) -> None:
    (t,) = parse(data).children
    assert isinstance(t, Text)
    assert t.content == content


def test_unknown_declared_encoding_is_rejected() -> None:
    data = ('<?xml version="1.0" encoding="cp1252"?>' + svg("")).encode()
    with pytest.raises(SvgParseError, match="encoding"):
        parse(data)


@pytest.mark.parametrize(
    ("inner", "error", "match"),
    [
        ('<text xml:space="keep">a</text>', SvgParseError, "xml:space"),
        ('<circle style="fill:red /* c */"/>', UnsupportedFeatureError, "comments"),
        ('<circle style="fill:\\72 ed"/>', UnsupportedFeatureError, "escapes"),
        ('<circle style="fill"/>', SvgParseError, "invalid declaration"),
        ('<circle style=":red"/>', SvgParseError, "invalid declaration"),
        ('<polyline points="1 2 3"/>', SvgParseError, "odd number"),
        ('<circle stroke="none" stroke-width="2"/>', UnsupportedFeatureError, "stroke='none'"),
        ('<text font-family=" ">a</text>', SvgParseError, "empty font family"),
        ('<g data-prawn-batch="ellipse"/>', UnsupportedFeatureError, "unknown batch kind"),
        ('<g data-prawn-batch="circle" data-prawn-colors="fill red"/>', SvgParseError, "colors"),
        ('<g data-prawn-batch="rect"><rect rx="1"/></g>', UnsupportedFeatureError, "rounded"),
        ('<circle stroke-linejoin="arcs"/>', UnsupportedFeatureError, "arcs"),
        ('<circle stroke-linejoin="pointy"/>', SvgParseError, "expected one of"),
        ('<text dominant-baseline="ideographic">a</text>', UnsupportedFeatureError, "ideographic"),
        ('<text dominant-baseline="nope">a</text>', SvgParseError, "dominant-baseline"),
        ('<circle r=" "/>', SvgParseError, "expected a length"),
        ('<circle opacity="x%"/>', SvgParseError, "expected a number"),
        ('<circle stroke-miterlimit="0.5"/>', SvgParseError, "miterlimit"),
        ('<circle stroke-dasharray="1 -1"/>', SvgParseError, "dasharray"),
        ('<circle stroke-dasharray="1, "/>', SvgParseError, "lengths"),
        ('<circle fill="#12"/>', SvgParseError, "hex"),
        ('<circle fill="currentColor"/>', UnsupportedFeatureError, "currentColor"),
        ('<polyline points=",1 2"/>', SvgParseError, "comma"),
        ('<polyline points="1 2,"/>', SvgParseError, "comma"),
        ('<circle transform="rotate(1 2)"/>', SvgParseError, "arguments"),
        ('<circle transform="translate(1"/>', SvgParseError, r"\)"),
        ('<circle transform="matrix(1 0 0 1 0 0),"/>', SvgParseError, "trailing comma"),
    ],
)
def test_invalid_and_unsupported_values(inner: str, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        parse(svg(inner))
    _, warnings = lenient(inner)
    assert warnings


@pytest.mark.parametrize(
    ("attrs", "match"),
    [
        ('viewBox="0 0 1"', "four numbers"),
        ('viewBox="0 0 0 1"', "must be > 0"),
        ('viewBox="1e308 0 1e308 1"', "out of range"),
        ('width="0" height="1"', "> 0"),
    ],
)
def test_invalid_root_geometry(attrs: str, match: str) -> None:
    with pytest.raises(SvgParseError, match=match):
        parse(svg("", attrs))


def test_lenient_invalid_element_is_dropped() -> None:
    # Each value is fine on its own, but Text rejects a control character.
    d, warnings = lenient("<text>a&#127;b</text>")
    assert d.children == ()
    assert any("invalid element" in w for w in warnings)


def test_degraded_line_rect_and_polyline_batches() -> None:
    d, warnings = lenient(
        '<g data-prawn-batch="line" stroke-width="2">'
        '<line x1="1" y1="2" x2="3" y2="4" stroke="red"/><circle/></g>'
        '<g data-prawn-batch="rect">'
        '<rect x="1" y="2" width="3" height="4" fill="red"/><circle/></g>'
        '<g data-prawn-batch="polyline"><polyline points="1 2 3 4"/>'
        '<polyline points="5 6"/><circle/></g>'
    )
    assert len(warnings) == 3
    red = Color(255, 0, 0)
    g1, g2, g3 = d.children
    assert isinstance(g1, Group)
    assert isinstance(g2, Group)
    assert isinstance(g3, Group)
    assert g1.children[0] == Line(1, 2, 3, 4, style=Style(stroke=Stroke(red, 2)))
    assert g2.children[0] == Rect(1, 2, 3, 4, style=Style(fill=red))
    assert g3.children[:2] == (Polyline([(1, 2), (3, 4)]), Polyline([(5, 6)]))
    assert g1.style.stroke == Stroke(INHERIT, 2)


def test_item_style_attribute_decides_batching() -> None:
    d = parse(svg('<g data-prawn-batch="circle"><circle r="1" style="fill: red"/></g>'))
    (b,) = d.children
    assert isinstance(b, CircleBatch)
    assert b.fill_colors == bytes([255, 0, 0, 255])
    with pytest.raises(UnsupportedFeatureError, match="none"):
        parse(svg('<g data-prawn-batch="circle"><circle r="1" style="FILL: none"/></g>'))


def test_text_props_on_text_batch_group() -> None:
    d = parse(
        svg(
            '<g data-prawn-batch="text" font-family="serif" font-size="9" text-anchor="end"'
            ' dominant-baseline="hanging"><text x="1">a</text><text font-size="3">b</text></g>'
        )
    )
    (b,) = d.children
    assert isinstance(b, TextBatch)
    assert b.font_family == "serif"
    assert b.anchor is TextAnchor.END
    assert b.baseline is TextBaseline.HANGING
    assert b.size.tolist() == [9.0, 3.0]


# --- writer branches -----------------------------------------------------------


def test_writer_view_box_extent_that_needs_adjusting() -> None:
    # 0.1 + (0.3 - 0.1) != 0.3 in float64: the writer must nudge the width.
    vb = BBox(0.1, 0.1, 0.3, 0.7)
    doc = Document(1, 1, view_box=vb, background="red")
    assert parse(to_svg(doc)) == doc


def test_writer_empty_path_and_empty_polyline_batch() -> None:
    doc = Document(
        1,
        1,
        children=[
            PathShape(Path()),
            PolylineBatch(x=array.array("d"), y=array.array("d"), counts=[0, 0]),
            Group([Circle(0, 0, 1)]),
        ],
    )
    text = to_svg(doc)
    assert '<path d=""/>' in text
    assert parse(text) == doc


# --- concurrency ----------------------------------------------------------------


def test_parallel_parsing_with_different_limits_is_isolated() -> None:
    from concurrent.futures import ThreadPoolExecutor

    deep = svg("<g>" * 6 + "</g>" * 6)
    doc = Document(1, 1, children=[Circle(i, 0, 1) for i in range(50)])
    text = to_svg(doc)

    def work(i: int) -> bool:
        if i % 2:
            try:
                parse(deep, limits=Limits(max_depth=3))
            except SvgParseError:
                return True
            return False
        return parse(text) == doc and parse(deep) is not None

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(64)))
