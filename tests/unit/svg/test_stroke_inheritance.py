"""Stroke geometry inheritance: the model bundles it, SVG inherits each property.

In the model (and in lowering, DESIGN.md 5) a ``Stroke`` carries its whole
geometry: a node's ``Stroke("red")`` has width 1 even inside a group with
``Stroke(INHERIT, 2)``. In SVG every stroke property inherits on its own,
so ``<g stroke-width="2"><circle stroke="red"/></g>`` draws width 2. The
writer therefore writes every geometry property that differs from the
value an SVG viewer would inherit, and the reader fills unspecified
properties from the inherited ones, so both agree with SVG viewers.
"""

from prawn import (
    INHERIT,
    Circle,
    CircleBatch,
    Document,
    Group,
    Stroke,
    Style,
)
from prawn.svg import parse, parse_with_warnings, to_svg

NS = 'xmlns="http://www.w3.org/2000/svg"'


def kids(node: object) -> tuple[object, ...]:
    assert isinstance(node, Group)
    return node.children


def svg(inner: str) -> str:
    return f'<svg {NS} width="100" height="50">{inner}</svg>'


def test_reader_fills_unspecified_stroke_properties_from_the_parent() -> None:
    d = parse(
        svg(
            '<g stroke-width="2" stroke-linecap="round" stroke-dasharray="1 2">'
            '<circle r="1" stroke="red"/><circle r="2" stroke-width="3"/></g>'
        )
    )
    (g,) = d.children
    assert isinstance(g, Group)
    assert g.style.stroke == Stroke(INHERIT, 2, cap="round", dash=(1, 2))
    assert g.children == (
        Circle(0, 0, 1, style=Style(stroke=Stroke("red", 2, cap="round", dash=(1, 2)))),
        Circle(0, 0, 2, style=Style(stroke=Stroke(INHERIT, 3, cap="round", dash=(1, 2)))),
    )


def test_reader_inherits_through_unstyled_groups_and_stroke_none() -> None:
    d = parse(
        svg('<g stroke-width="4"><g stroke="none"><g><circle r="1" stroke="blue"/></g></g></g>')
    )
    inner = kids(kids(kids(d.children[0])[0])[0])
    assert inner == (Circle(0, 0, 1, style=Style(stroke=Stroke("blue", 4))),)


def test_writer_writes_properties_that_differ_from_the_inherited_ones() -> None:
    d = Document(
        100,
        50,
        children=[
            Group(
                [
                    Circle(0, 0, 1, style=Style(stroke=Stroke("red"))),
                    Circle(0, 0, 2, style=Style(stroke=Stroke("red", 2, cap="round"))),
                ],
                style=Style(stroke=Stroke(INHERIT, 2, cap="round")),
            )
        ],
    )
    lines = to_svg(d).split("\n")[1:-2]
    assert lines == [
        '  <g stroke-width="2" stroke-linecap="round">',
        '    <circle cx="0" cy="0" r="1" stroke="#ff0000" stroke-width="1" stroke-linecap="butt"/>',
        '    <circle cx="0" cy="0" r="2" stroke="#ff0000"/>',
        "  </g>",
    ]
    assert parse(to_svg(d)) == d


def test_batch_items_and_degraded_batches_inherit_geometry() -> None:
    b = CircleBatch(cx=[1, 2], cy=0, r=1, stroke_colors=bytes((255, 0, 0, 255, 0, 0, 255, 255)))
    d = Document(100, 50, children=[Group([b], style=Style(stroke=Stroke(INHERIT, 5)))])
    assert parse(to_svg(d)) == d
    # A foreign element degrades the batch; its items keep the inherited width.
    text = svg(
        '<g stroke-width="5"><g data-prawn-batch="circle">'
        '<circle r="1" stroke="red"/><rect/></g></g>'
    )
    degraded, _ = parse_with_warnings(text)
    items = kids(kids(degraded.children[0])[0])
    assert items[0] == Circle(0, 0, 1, style=Style(stroke=Stroke("red", 5)))
