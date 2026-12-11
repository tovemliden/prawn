"""SVG writer: Document -> SVG text (DESIGN.md 4.5).

The output is deterministic, so it can be used in golden tests:

* attributes are written in a fixed order per element: geometry first, then
  text properties, then style properties;
* numbers use the shortest form that round-trips (``repr``, with a trailing
  ``.0`` dropped, and ``0`` for both zeros);
* colors are lowercase ``#rrggbb``, or ``#rrggbbaa`` when not opaque;
* there are no timestamps, ids or comments; children are indented by two
  spaces per level and every line ends with ``\\n``.

The traversal uses an explicit stack, so deep documents cannot hit Python's
recursion limit.
"""

import math
from collections.abc import Iterator
from typing import Literal

from prawn.color import Color
from prawn.geometry import Affine, BBox
from prawn.model.batches import CircleBatch, LineBatch, PolylineBatch, RectBatch, TextBatch
from prawn.model.nodes import (
    Circle,
    Document,
    Ellipse,
    Group,
    Line,
    Node,
    PathShape,
    Polygon,
    Polyline,
    Rect,
    Text,
)
from prawn.model.path import Path
from prawn.model.style import (
    INHERIT,
    FillRule,
    LineCap,
    LineJoin,
    Stroke,
    Style,
    TextAnchor,
    TextBaseline,
)

__all__ = ["to_svg"]

SVG_NS = "http://www.w3.org/2000/svg"

type Attrs = list[tuple[str, str]]


def fmt(x: float) -> str:
    """Shortest round-trip form of a float: ``1``, ``0.5``, ``1e+20``, never ``-0``."""
    if x == 0:
        return "0"
    s = repr(float(x))
    return s[:-2] if s.endswith(".0") else s


def _escape_text(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\r", "&#13;")


def _escape_attr(s: str) -> str:
    return _escape_text(s).replace('"', "&quot;").replace("\t", "&#9;").replace("\n", "&#10;")


def collapse_whitespace(s: str) -> str:
    """What an SVG viewer shows for text with ``xml:space="default"`` (SVG 1.1, 10.15)."""
    s = s.replace("\n", "").replace("\r", "").replace("\t", " ").strip(" ")
    while "  " in s:
        s = s.replace("  ", " ")
    return s


def _hex(rgba: bytes) -> str:
    return "#" + (rgba[:3].hex() if rgba[3] == 255 else rgba.hex())


def _start(tag: str, attrs: Attrs) -> str:
    parts = [f"<{tag}"]
    parts.extend(f' {k}="{v}"' for k, v in attrs)
    return "".join(parts)


def _transform(t: Affine) -> Attrs:
    if t.is_identity:
        return []
    if (t.a, t.b, t.c, t.d) == (1.0, 0.0, 0.0, 1.0):
        return [("transform", f"translate({fmt(t.e)} {fmt(t.f)})")]
    return [("transform", "matrix(" + " ".join(fmt(v) for v in t) + ")")]


type StrokeGeometry = tuple[float, LineCap, LineJoin, float, tuple[float, ...], float]
"""width, cap, join, miter limit, dash array, dash offset."""

INITIAL_GEOMETRY: StrokeGeometry = (1.0, LineCap.BUTT, LineJoin.MITER, 4.0, (), 0.0)
"""The SVG initial values of the stroke geometry properties."""


def stroke_geometry(style: Style, inherited: StrokeGeometry) -> StrokeGeometry:
    """The stroke geometry an SVG viewer computes for an element with ``style``.

    A ``Stroke`` in the model carries its whole geometry; ``INHERIT`` and
    ``None`` (``stroke="none"``) keep the inherited one.
    """
    s = style.stroke
    if isinstance(s, Stroke):
        return (s.width, s.cap, s.join, s.miter_limit, s.dash, s.dash_offset)
    return inherited


def _stroke(stroke: Stroke, inherited: StrokeGeometry) -> Attrs:
    """Stroke attributes. SVG inherits each geometry property on its own, while a
    model ``Stroke`` carries all of them, so every property that differs from the
    inherited value is written."""
    out: Attrs = []
    width, cap, join, miter_limit, dash, dash_offset = inherited
    if isinstance(stroke.paint, Color):
        out.append(("stroke", stroke.paint.to_hex()))
    if stroke.paint is INHERIT or stroke.width != width:
        # A Stroke whose paint is inherited is marked by its width.
        out.append(("stroke-width", fmt(stroke.width)))
    if stroke.cap is not cap:
        out.append(("stroke-linecap", stroke.cap.value))
    if stroke.join is not join:
        out.append(("stroke-linejoin", stroke.join.value))
    if stroke.miter_limit != miter_limit:
        out.append(("stroke-miterlimit", fmt(stroke.miter_limit)))
    if stroke.dash != dash:
        out.append(("stroke-dasharray", " ".join(fmt(v) for v in stroke.dash) or "none"))
    if stroke.dash_offset != dash_offset:
        out.append(("stroke-dashoffset", fmt(stroke.dash_offset)))
    return out


def style_attrs(
    style: Style, inherited: StrokeGeometry = INITIAL_GEOMETRY, *, opacity: bool = True
) -> Attrs:
    out: Attrs = []
    fill = style.fill
    if fill is None:
        out.append(("fill", "none"))
    elif isinstance(fill, Color):
        out.append(("fill", fill.to_hex()))
    if style.fill_opacity is not INHERIT:
        out.append(("fill-opacity", fmt(style.fill_opacity)))
    if isinstance(style.fill_rule, FillRule):
        out.append(("fill-rule", style.fill_rule.value))
    stroke = style.stroke
    if stroke is None:
        out.append(("stroke", "none"))
    elif isinstance(stroke, Stroke):
        out.extend(_stroke(stroke, inherited))
    if style.stroke_opacity is not INHERIT:
        out.append(("stroke-opacity", fmt(style.stroke_opacity)))
    if opacity and style.opacity != 1.0:
        out.append(("opacity", fmt(style.opacity)))
    return out


def path_data(path: Path) -> str:
    parts: list[str] = []
    for cmd, args in path.segments:
        parts.append(cmd + " ".join(fmt(v) for v in args) if args else cmd)
    return " ".join(parts)


def _points(points: Iterator[tuple[float, float]]) -> str:
    return " ".join(f"{fmt(x)},{fmt(y)}" for x, y in points)


def _text_props(
    font_family: str | None, size: float | None, anchor: TextAnchor, baseline: TextBaseline
) -> Attrs:
    out: Attrs = []
    if font_family is not None:
        out.append(("font-family", _escape_attr(font_family)))
    if size is not None:
        out.append(("font-size", fmt(size)))
    if anchor is not TextAnchor.START:
        out.append(("text-anchor", anchor.value))
    if baseline is not TextBaseline.ALPHABETIC:
        out.append(("dominant-baseline", baseline.value))
    return out


def _text_element(attrs: Attrs, content: str) -> str:
    if collapse_whitespace(content) != content:
        attrs.append(("xml:space", "preserve"))
    return f"{_start('text', attrs)}>{_escape_text(content)}</text>"


def _leaf(node: Node, inherited: StrokeGeometry) -> str:
    """One line of SVG for a non-group, non-batch node."""
    match node:
        case Rect():
            attrs = [
                ("x", fmt(node.x)),
                ("y", fmt(node.y)),
                ("width", fmt(node.w)),
                ("height", fmt(node.h)),
            ]
            if node.rx or node.ry:
                attrs += [("rx", fmt(node.rx)), ("ry", fmt(node.ry))]
            tag = "rect"
        case Circle():
            attrs = [("cx", fmt(node.cx)), ("cy", fmt(node.cy)), ("r", fmt(node.r))]
            tag = "circle"
        case Ellipse():
            attrs = [
                ("cx", fmt(node.cx)),
                ("cy", fmt(node.cy)),
                ("rx", fmt(node.rx)),
                ("ry", fmt(node.ry)),
            ]
            tag = "ellipse"
        case Line():
            attrs = [
                ("x1", fmt(node.x1)),
                ("y1", fmt(node.y1)),
                ("x2", fmt(node.x2)),
                ("y2", fmt(node.y2)),
            ]
            tag = "line"
        case Polyline() | Polygon():
            attrs = [("points", _points((p.x, p.y) for p in node.points))]
            tag = "polyline" if isinstance(node, Polyline) else "polygon"
        case PathShape():
            attrs = [("d", path_data(node.path))]
            tag = "path"
        case Text():
            attrs = [("x", fmt(node.x)), ("y", fmt(node.y))]
            attrs += _text_props(node.font_family, node.size, node.anchor, node.baseline)
            attrs += style_attrs(node.style, inherited)
            return _text_element(attrs, node.content)
        case _:  # pragma: no cover - the model admits no other node types
            raise TypeError(f"cannot serialize {type(node).__name__}")
    return _start(tag, attrs + style_attrs(node.style, inherited)) + "/>"


type Batch = CircleBatch | LineBatch | RectBatch | PolylineBatch | TextBatch

_BATCH_KIND: dict[type, str] = {
    CircleBatch: "circle",
    LineBatch: "line",
    RectBatch: "rect",
    PolylineBatch: "polyline",
    TextBatch: "text",
}


def _batch_items(batch: Batch) -> Iterator[str]:
    """The child elements of a batch group, one string each."""
    n = len(batch)
    fills = batch.fill_colors
    strokes = batch.stroke_colors
    tail: list[str] = []

    def extras(i: int) -> str:
        tail.clear()
        if fills is not None:
            tail.append(f' fill="{_hex(fills[4 * i : 4 * i + 4])}"')
        if strokes is not None:
            tail.append(f' stroke="{_hex(strokes[4 * i : 4 * i + 4])}"')
        return "".join(tail)

    match batch:
        case CircleBatch():
            cx, cy, r = batch.cx.tolist(), batch.cy.tolist(), batch.r.tolist()
            for i in range(n):
                yield f'<circle cx="{fmt(cx[i])}" cy="{fmt(cy[i])}" r="{fmt(r[i])}"{extras(i)}/>'
        case LineBatch():
            x1, y1 = batch.x1.tolist(), batch.y1.tolist()
            x2, y2 = batch.x2.tolist(), batch.y2.tolist()
            for i in range(n):
                yield (
                    f'<line x1="{fmt(x1[i])}" y1="{fmt(y1[i])}" x2="{fmt(x2[i])}"'
                    f' y2="{fmt(y2[i])}"{extras(i)}/>'
                )
        case RectBatch():
            x, y = batch.x.tolist(), batch.y.tolist()
            w, h = batch.w.tolist(), batch.h.tolist()
            for i in range(n):
                yield (
                    f'<rect x="{fmt(x[i])}" y="{fmt(y[i])}" width="{fmt(w[i])}"'
                    f' height="{fmt(h[i])}"{extras(i)}/>'
                )
        case PolylineBatch():
            xs, ys = batch.x.tolist(), batch.y.tolist()
            j = 0
            for i, count in enumerate(batch.counts.tolist()):
                pts = _points(zip(xs[j : j + count], ys[j : j + count], strict=True))
                j += count
                yield f'<polyline points="{pts}"{extras(i)}/>'
        case TextBatch():
            x, y, size = batch.x.tolist(), batch.y.tolist(), batch.size.tolist()
            for i in range(n):
                attrs = [("x", fmt(x[i])), ("y", fmt(y[i])), ("font-size", fmt(size[i]))]
                line = _text_element(attrs, batch.texts[i])
                # Per-item extras go before the content: splice them into the start tag.
                head, sep, rest = line.partition(">")
                yield head + extras(i) + sep + rest


def _batch_attrs(batch: Batch, inherited: StrokeGeometry) -> Attrs:
    attrs: Attrs = [("data-prawn-batch", _BATCH_KIND[type(batch)])]
    if isinstance(batch, TextBatch):
        attrs += _text_props(batch.font_family, None, batch.anchor, batch.baseline)
    empty = len(batch) == 0
    if empty:
        # Per-item color columns are visible on the items; an empty batch
        # records them on the group so that they survive a round trip.
        names = [
            name
            for name, value in (("fill", batch.fill_colors), ("stroke", batch.stroke_colors))
            if value is not None
        ]
        if names:
            attrs.append(("data-prawn-colors", " ".join(names)))
    # Batch opacity applies to the batch as a whole, like a group's opacity
    # (DESIGN.md 4.5 and 6), so it is written on the group.
    attrs += style_attrs(batch.style, inherited)
    return attrs


def _view_box(vb: BBox) -> tuple[float, float]:
    """Width and height w, h with x0 + w == x1 and y0 + h == y1 exactly, if possible."""
    return _extent(vb.x0, vb.x1), _extent(vb.y0, vb.y1)


def _extent(lo: float, hi: float) -> float:
    d = hi - lo
    if lo + d == hi:
        return d
    for direction in (math.inf, -math.inf):
        c = d
        for _ in range(8):
            c = math.nextafter(c, direction)
            if lo + c == hi:
                return c
    return d


def _outline(
    family: str,
    content: str,
    size: float,
    x: float,
    y: float,
    anchor: TextAnchor,
    baseline: TextBaseline,
) -> str | None:
    """Path data of a text's glyph outlines, or None if it draws nothing."""
    if not content or size == 0.0:
        return None
    from prawn.font import get  # only needed for outline output

    path = get(family).text_path(content, size, x, y, anchor=anchor, baseline=baseline)
    return path_data(path) if path.segments else None


def _text_outlines(node: Text | TextBatch, inherited: StrokeGeometry, indent: str) -> list[str]:
    """Lines for a text node written as outlines: a ``<path>``, or a ``<g>`` of them."""
    if isinstance(node, Text):
        d = _outline(
            node.font_family, node.content, node.size, node.x, node.y, node.anchor, node.baseline
        )
        if d is None:
            return []
        return [f"{indent}{_start('path', [('d', d), *style_attrs(node.style, inherited)])}/>\n"]
    head = _start("g", style_attrs(node.style, inherited))
    fills, strokes = node.fill_colors, node.stroke_colors
    x, y, size = node.x.tolist(), node.y.tolist(), node.size.tolist()
    items: list[str] = []
    for i, content in enumerate(node.texts):
        d = _outline(node.font_family, content, size[i], x[i], y[i], node.anchor, node.baseline)
        if d is None:
            continue
        attrs: Attrs = [("d", d)]
        if fills is not None:
            attrs.append(("fill", _hex(fills[4 * i : 4 * i + 4])))
        if strokes is not None:
            attrs.append(("stroke", _hex(strokes[4 * i : 4 * i + 4])))
        items.append(f"{indent}  {_start('path', attrs)}/>\n")
    if not items:
        return [f"{indent}{head}/>\n"]
    return [f"{indent}{head}>\n", *items, f"{indent}</g>\n"]


def to_svg(doc: Document, *, text: Literal["text", "outlines"] = "text") -> str:
    """Serialize a Document to SVG text.

    ``text="text"`` (the default) writes ``Text`` nodes as ``<text>``
    elements. ``text="outlines"`` writes their glyph outlines instead, as
    ``<path>`` elements that look exactly like prawn's raster output (a
    ``TextBatch`` becomes a ``<g>`` of paths, and text that draws nothing
    is left out). Outline output resolves fonts through ``prawn.font``, so
    an unregistered ``font_family`` raises ``prawn.font.FontError``.
    """
    if text not in ("text", "outlines"):
        raise ValueError(f"text must be 'text' or 'outlines', got {text!r}")
    outlines = text == "outlines"
    if not isinstance(doc, Document):
        raise TypeError(f"expected a Document, got {type(doc).__name__}")

    out: list[str] = []
    attrs: Attrs = [("xmlns", SVG_NS), ("width", fmt(doc.width)), ("height", fmt(doc.height))]
    vb = doc.view_box
    if vb is not None:
        w, h = _view_box(vb)
        attrs.append(("viewBox", f"{fmt(vb.x0)} {fmt(vb.y0)} {fmt(w)} {fmt(h)}"))
    out.append(_start("svg", attrs) + ">\n")
    if doc.background is not None:
        x, y, w, h = (
            (vb.x0, vb.y0, *_view_box(vb)) if vb is not None else (0.0, 0.0, doc.width, doc.height)
        )
        out.append(
            f'  <rect data-prawn-background="true" x="{fmt(x)}" y="{fmt(y)}"'
            f' width="{fmt(w)}" height="{fmt(h)}" fill="{doc.background.to_hex()}"/>\n'
        )

    # Explicit stack of (indent, iterator over children, inherited stroke
    # geometry) instead of recursion.
    stack: list[tuple[str, Iterator[Node], StrokeGeometry]] = [
        ("  ", iter(doc.children), INITIAL_GEOMETRY)
    ]
    while stack:
        indent, children, inherited = stack[-1]
        node = next(children, None)
        if node is None:
            stack.pop()
            if stack:
                out.append(f"{stack[-1][0]}</g>\n")
            continue
        if isinstance(node, Group):
            head = _start("g", _transform(node.transform) + style_attrs(node.style, inherited))
            if node.children:
                out.append(f"{indent}{head}>\n")
                geometry = stroke_geometry(node.style, inherited)
                stack.append((indent + "  ", iter(node.children), geometry))
            else:
                out.append(f"{indent}{head}/>\n")
        elif outlines and isinstance(node, (Text, TextBatch)):
            out.extend(_text_outlines(node, inherited, indent))
        elif isinstance(node, (CircleBatch, LineBatch, RectBatch, PolylineBatch, TextBatch)):
            head = _start("g", _batch_attrs(node, inherited))
            if len(node) == 0:
                out.append(f"{indent}{head}/>\n")
            else:
                out.append(f"{indent}{head}>\n")
                inner = indent + "  "
                out.extend(f"{inner}{item}\n" for item in _batch_items(node))
                out.append(f"{indent}</g>\n")
        else:
            out.append(f"{indent}{_leaf(node, inherited)}\n")
    out.append("</svg>\n")
    return "".join(out)
