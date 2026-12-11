"""Hardened SVG reader: SVG text -> Document (DESIGN.md 4.5).

Hardening:

* the input size is checked against ``Limits.max_svg_bytes`` before anything
  else; bytes are decoded here (UTF-8, UTF-16 or Latin-1 only), so the
  checks below see the real text;
* any ``<!DOCTYPE`` or ``<!ENTITY`` in the text is rejected before parsing
  (no DTDs means no entity expansion, so no billion laughs and no XXE). The
  expat handlers for doctypes and entity declarations also raise, as a second
  line of defense, and parameter entities and external entities are never
  resolved;
* nothing is ever fetched: elements and attributes that reference other
  resources (``<use>``, ``<image>``, ``href``, ``url(...)``) are unsupported;
* the document is built while streaming (expat callbacks, an explicit stack
  of frames, no recursion), and nesting depth, node count, batch length,
  text length and path segments are checked against ``Limits`` as they grow.

The supported subset is what the writer produces plus common hand-written
forms: presentation attributes and ``style=""`` declarations for the
supported properties, transform lists, the full path data grammar, ``px``
units and ``viewBox``. With ``strict=True`` anything else raises
``UnsupportedFeatureError`` (valid SVG outside the subset) or
``SvgParseError`` (malformed input). With ``strict=False`` the offending
element or attribute is dropped and an ``SvgWarning`` is recorded. Errors
and warnings name the place as ``/svg/g[1]/circle[0]@r``: element names with
their index among the parent's element children, then the attribute.

Violations of ``Limits`` and malformed XML are errors in both modes.
"""

import array
import re
import warnings
from collections.abc import Buffer, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pyexpat import ExpatError, ParserCreate
from typing import Any

from prawn.color import Color
from prawn.errors import SvgParseError, UnsupportedFeatureError, ValidationError
from prawn.geometry import Affine, BBox, Point
from prawn.limits import Limits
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
    Inherit,
    LineCap,
    LineJoin,
    Stroke,
    Style,
    TextAnchor,
    TextBaseline,
)
from prawn.svg import _values as v
from prawn.svg._pathdata import SegmentLimit, parse_path_data
from prawn.svg.writer import INITIAL_GEOMETRY, StrokeGeometry, collapse_whitespace, stroke_geometry

__all__ = ["SvgWarning", "parse", "parse_with_warnings"]

SVG_NS = "http://www.w3.org/2000/svg"
XML_NS = "http://www.w3.org/XML/1998/namespace"
_KNOWN_PREFIXES = {
    XML_NS: "xml",
    "http://www.w3.org/1999/xlink": "xlink",
    "http://www.inkscape.org/namespaces/inkscape": "inkscape",
    "http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd": "sodipodi",
}
_XML_PARAM_ENTITY_PARSING_NEVER = 0
MAX_WARNINGS = 1000
"""Lenient parsing keeps at most this many warnings, then one that counts the rest."""
_MAX_MESSAGE = 300


class SvgWarning(UserWarning):
    """Something in the input that lenient parsing dropped or changed.

    ``location`` names the element (and attribute) as ``/svg/g[1]/circle[0]@r``;
    ``message`` says what was wrong. ``str(w)`` is ``"<location>: <message>"``.
    """

    location: str
    message: str

    def __init__(self, location: str, message: str) -> None:
        super().__init__(f"{location}: {message}" if location else message)
        self.location = location
        self.message = message


# --- input decoding and pre-parse checks ---------------------------------------

_FORBIDDEN = re.compile(r"<!(DOCTYPE|ENTITY)", re.IGNORECASE | re.ASCII)
_ENCODING = re.compile(rb"^<\?xml[^>]*?encoding[ \t\r\n]*=[ \t\r\n]*[\"']([A-Za-z0-9._-]+)[\"']")
_UTF8 = {"utf-8", "utf8", "us-ascii", "ascii"}
_LATIN1 = {"iso-8859-1", "latin-1", "latin1", "iso8859-1"}


def _decode(data: object, limit: int) -> str:
    if isinstance(data, str):
        n = len(data)
        if n > limit or (4 * n > limit and len(data.encode("utf-8", "surrogatepass")) > limit):
            raise SvgParseError(f"input is larger than max_svg_bytes={limit}")
        return data
    if not isinstance(data, Buffer):
        raise TypeError(f"expected str or bytes, got {type(data).__name__}")
    mv = memoryview(data)
    if mv.nbytes > limit:
        raise SvgParseError(f"input is larger than max_svg_bytes={limit}")
    raw = mv.tobytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        encoding, raw = "utf-8", raw[3:]
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    elif raw.startswith(b"<\x00"):
        encoding = "utf-16-le"
    elif raw.startswith(b"\x00<"):
        encoding = "utf-16-be"
    else:
        m = _ENCODING.match(raw[:1024])
        declared = m.group(1).decode("ascii").lower() if m else "utf-8"
        if declared in _UTF8:
            encoding = "utf-8"
        elif declared in _LATIN1:
            encoding = "latin-1"
        else:
            raise SvgParseError(
                f"unsupported encoding {declared!r} (use UTF-8, UTF-16 or ISO-8859-1)"
            )
    try:
        return raw.decode(encoding)
    except UnicodeDecodeError as err:
        raise SvgParseError(f"cannot decode input: {err}") from None


# --- attribute tables -------------------------------------------------------------

STYLE_PROPS = frozenset(
    {
        "fill",
        "fill-opacity",
        "fill-rule",
        "stroke",
        "stroke-width",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-miterlimit",
        "stroke-dasharray",
        "stroke-dashoffset",
        "stroke-opacity",
        "opacity",
    }
)
TEXT_PROPS = frozenset({"font-family", "font-size", "text-anchor", "dominant-baseline"})
_STROKE_SUBS = (
    "stroke-width",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-miterlimit",
    "stroke-dasharray",
    "stroke-dashoffset",
)
GEOMETRY: dict[str, tuple[str, ...]] = {
    "rect": ("x", "y", "width", "height", "rx", "ry"),
    "circle": ("cx", "cy", "r"),
    "ellipse": ("cx", "cy", "rx", "ry"),
    "line": ("x1", "y1", "x2", "y2"),
    "polyline": ("points",),
    "polygon": ("points",),
    "path": ("d",),
    "text": ("x", "y"),
}
_NON_NEGATIVE = frozenset({"width", "height", "r", "rx", "ry"})
BATCH_KINDS = ("circle", "line", "rect", "polyline", "text")
_SVG_KNOWN_BASELINES = frozenset(
    {"ideographic", "mathematical", "text-after-edge", "text-before-edge", "use-script"}
)


@dataclass(slots=True)
class _Attrs:
    """One element's attributes, sorted into kinds."""

    geometry: dict[str, str] = field(default_factory=dict)
    props: dict[str, str] = field(default_factory=dict)
    special: dict[str, str] = field(default_factory=dict)


def _display(name: str) -> str:
    uri, sep, local = name.rpartition(" ")
    if not sep or uri == SVG_NS:
        return local
    prefix = _KNOWN_PREFIXES.get(uri)
    return f"{prefix}:{local}" if prefix else f"{{{uri}}}{local}"


# --- frames ----------------------------------------------------------------------


@dataclass(slots=True)
class _Batch:
    kind: str
    g_style: Style
    g_transform: Affine
    g_opacity: float | None  # explicitly set on the group
    g_geom: StrokeGeometry  # the stroke geometry the items inherit
    empty_colors: frozenset[str] = frozenset()
    font_family: str = "sans-serif"
    font_size: float = 16.0
    anchor: TextAnchor = TextAnchor.START
    baseline: TextBaseline = TextBaseline.ALPHABETIC
    cols: dict[str, array.array[float]] = field(default_factory=dict)
    counts: array.array[int] = field(default_factory=lambda: array.array("q"))
    fill: bytearray = field(default_factory=bytearray)
    fill_has: bytearray = field(default_factory=bytearray)
    stroke: bytearray = field(default_factory=bytearray)
    stroke_has: bytearray = field(default_factory=bytearray)
    opacity: array.array[float] = field(default_factory=lambda: array.array("d"))
    texts: list[str] = field(default_factory=list)
    n: int = 0
    degraded: bool = False


@dataclass(slots=True)
class _Frame:
    kind: str  # root | group | batch | item | shape | skip
    tag: str
    loc: str
    children: list[Node] = field(default_factory=list)
    text: list[str] | None = None
    text_len: int = 0
    next_index: int = 0
    stray_reported: bool = False
    node: Node | None = None
    build: Callable[[str], Node | None] | None = None
    transform: Affine | None = None
    style: Style | None = None
    batch: _Batch | None = None
    attrs: _Attrs | None = None
    preserve: bool = False
    root: dict[str, Any] | None = None
    geom: StrokeGeometry = INITIAL_GEOMETRY  # stroke geometry the children inherit


class _Reader:
    def __init__(self, strict: bool, limits: Limits) -> None:
        self.strict = strict
        self.limits = limits
        self.warnings: list[SvgWarning] = []
        self.suppressed = 0
        self.stack: list[_Frame] = []
        self.count = 0
        self.doc: Document | None = None

    # --- reporting ---

    def problem(self, loc: str, message: str, *, unsupported: bool) -> None:
        if len(message) > _MAX_MESSAGE:  # messages may quote input values
            message = message[: _MAX_MESSAGE - 3] + "..."
        if self.strict:
            cls = UnsupportedFeatureError if unsupported else SvgParseError
            raise cls(f"{loc}: {message}")
        # Locations grow with nesting depth, so an unbounded list of warnings
        # would let a small hostile input use a lot of memory.
        if len(self.warnings) < MAX_WARNINGS:
            self.warnings.append(SvgWarning(loc, message))
        else:
            self.suppressed += 1

    def value[T](self, loc: str, name: str, raw: str, parse: Callable[[str], T], default: T) -> T:
        try:
            return parse(raw)
        except v.BadValue as err:
            self.problem(f"{loc}@{name}", f"invalid value: {err}", unsupported=False)
        except v.Unsupported as err:
            self.problem(f"{loc}@{name}", str(err), unsupported=True)
        return default

    def make[T](self, loc: str, build: Callable[[], T]) -> T | None:
        """Run a model constructor; limits are fatal, other errors drop the element."""
        try:
            return build()
        except ValidationError as err:
            if "max_" in err.message:
                raise SvgParseError(f"{loc}: {err.message}") from None
            self.problem(loc, f"invalid element: {err}", unsupported=False)
            return None

    # --- attributes ---

    def collect(
        self,
        loc: str,
        attrs: dict[str, str],
        *,
        geometry: tuple[str, ...] = (),
        props: frozenset[str] = STYLE_PROPS,
        special: tuple[str, ...] = (),
    ) -> _Attrs:
        out = _Attrs()
        style_raw: str | None = None
        for name, raw in attrs.items():
            if name == f"{XML_NS} space" and "xml:space" in special:
                if raw not in ("default", "preserve"):
                    self.problem(f"{loc}@xml:space", f"invalid value {raw!r}", unsupported=False)
                else:
                    out.special["xml:space"] = raw
            elif " " in name:
                self.problem(f"{loc}@{_display(name)}", "unsupported attribute", unsupported=True)
            elif name == "style":
                style_raw = raw
            elif name in geometry:
                out.geometry[name] = raw
            elif name in props:
                out.props[name] = raw
            elif name in special:
                out.special[name] = raw
            else:
                self.problem(f"{loc}@{name}", "unsupported attribute", unsupported=True)
        if style_raw is not None:
            self._style_attr(loc, style_raw, props, out.props)
        return out

    def _style_attr(self, loc: str, raw: str, allowed: frozenset[str], out: dict[str, str]) -> None:
        here = f"{loc}@style"
        if "/*" in raw or "\\" in raw:
            self.problem(here, "CSS comments and escapes are not supported", unsupported=True)
            return
        for decl in raw.split(";"):
            if not decl.strip(v.WSP):
                continue
            name, colon, value = decl.partition(":")
            name = name.strip(v.WSP).lower()
            value = value.strip(v.WSP)
            if not colon or not name or not value:
                self.problem(here, f"invalid declaration {decl.strip(v.WSP)!r}", unsupported=False)
            elif "!" in value:
                self.problem(here, f"'!important' is not supported ({name})", unsupported=True)
            elif name not in allowed:
                self.problem(here, f"unsupported property {name!r}", unsupported=True)
            else:
                if name == "font-family" and len(value) >= 2 and value[0] == value[-1] in "'\"":
                    value = value[1:-1]
                out[name] = value

    def number(self, loc: str, a: _Attrs, name: str, default: float = 0.0) -> float:
        raw = a.geometry.get(name)
        if raw is None:
            return default
        parse = v.non_negative_length if name in _NON_NEGATIVE else v.length
        return self.value(loc, name, raw, parse, default)

    def points(self, loc: str, a: _Attrs) -> list[Point]:
        raw = a.geometry.get("points")
        if raw is None:
            return []
        values = self.value(loc, "points", raw, v.number_list, [])
        if len(values) % 2:
            self.problem(f"{loc}@points", "odd number of coordinates", unsupported=False)
            values.pop()
        return [Point(values[i], values[i + 1]) for i in range(0, len(values), 2)]

    def transform(self, loc: str, a: _Attrs) -> Affine:
        raw = a.special.get("transform")
        if raw is None:
            return Affine()
        return self.value(loc, "transform", raw, v.transform, Affine())

    # --- style ---

    def style(
        self, loc: str, props: dict[str, str], inherited: StrokeGeometry = INITIAL_GEOMETRY
    ) -> Style:
        """The element's style. SVG inherits each stroke geometry property on its
        own, but a model ``Stroke`` carries all of them, so a ``Stroke`` takes the
        properties the element does not set from ``inherited``."""

        def get[T](name: str, parse: Callable[[str], T], default: T) -> T | Inherit:
            raw = props.get(name)
            if raw is None or raw.strip(v.WSP) == "inherit":
                return INHERIT
            return self.value(loc, name, raw, parse, default)

        fill = get("fill", v.paint, INHERIT)
        fill_opacity = get("fill-opacity", v.opacity, INHERIT)
        fill_rule = get("fill-rule", _enum(FillRule), INHERIT)
        paint = get("stroke", v.paint, INHERIT)
        subs: dict[str, Any] = {}
        for name, key, parse in (
            ("stroke-width", "width", v.non_negative_length),
            ("stroke-linecap", "cap", _enum(LineCap)),
            ("stroke-linejoin", "join", _enum(LineJoin, unsupported=("arcs", "miter-clip"))),
            ("stroke-miterlimit", "miter_limit", _miter_limit),
            ("stroke-dasharray", "dash", _dasharray),
            ("stroke-dashoffset", "dash_offset", v.length),
        ):
            value = get(name, parse, INHERIT)
            if value is not INHERIT:
                subs[key] = value
        stroke: Stroke | Inherit | None
        if subs and paint is None:
            first = next(n for n in _STROKE_SUBS if n in props)
            self.problem(
                f"{loc}@{first}",
                "stroke properties cannot be combined with stroke='none'",
                unsupported=True,
            )
            stroke = None
        elif paint is not None and (subs or isinstance(paint, Color)):
            width, cap, join, miter_limit, dash, dash_offset = inherited
            base: dict[str, Any] = {
                "width": width,
                "cap": cap,
                "join": join,
                "miter_limit": miter_limit,
                "dash": dash,
                "dash_offset": dash_offset,
            }
            stroke = Stroke(paint, **(base | subs))
        else:
            stroke = paint
        opacity = get("opacity", v.opacity, 1.0)
        return Style(
            fill=fill,
            fill_opacity=fill_opacity,
            fill_rule=fill_rule,
            stroke=stroke,
            stroke_opacity=get("stroke-opacity", v.opacity, INHERIT),
            opacity=1.0 if opacity is INHERIT else opacity,
        )

    def text_props(
        self, loc: str, props: dict[str, str]
    ) -> tuple[str | None, float | None, TextAnchor | None, TextBaseline | None]:
        props = {k: raw for k, raw in props.items() if raw.strip(v.WSP) != "inherit"}
        family = props.get("font-family")
        if family is not None and not family.strip(v.WSP):
            self.problem(f"{loc}@font-family", "empty font family", unsupported=False)
            family = None
        size = None
        if (raw := props.get("font-size")) is not None:
            size = self.value(loc, "font-size", raw, v.non_negative_length, None)
        anchor = None
        if (raw := props.get("text-anchor")) is not None:
            anchor = self.value(loc, "text-anchor", raw, _enum(TextAnchor), None)
        baseline = None
        if (raw := props.get("dominant-baseline")) is not None:
            baseline = self.value(loc, "dominant-baseline", raw, _baseline, None)
        return family, size, anchor, baseline

    # --- expat callbacks ---

    def start(self, name: str, attrs: dict[str, str]) -> None:
        stack = self.stack
        limits = self.limits
        if len(stack) >= limits.max_depth + 2:
            raise SvgParseError(f"nesting depth exceeds max_depth={limits.max_depth}")
        uri, sep, tag = name.rpartition(" ")
        svg_ns = not sep or uri == SVG_NS
        if not stack:
            if tag != "svg" or not svg_ns:
                raise SvgParseError(f"the root element must be <svg>, got <{_display(name)}>")
            stack.append(self.root_frame(attrs))
            self.count = 1
            return
        parent = stack[-1]
        index = parent.next_index
        parent.next_index += 1
        loc = f"{parent.loc}/{_display(name)}[{index}]"
        batch = parent.batch
        if batch is not None and not batch.degraded and parent.kind == "batch":
            if svg_ns and tag == batch.kind:
                reason = self.item_problem(attrs)
                if reason is None:
                    stack.append(self.batch_item(parent, batch, loc, attrs))
                    return
            else:
                reason = f"<{_display(name)}> in a {batch.kind} batch"
            self.problem(loc, f"cannot coalesce batch: {reason}", unsupported=True)
            self.degrade(parent, batch, f"{reason}")
        self.count += 1
        if self.count > limits.max_document_nodes:
            raise SvgParseError(f"more than max_document_nodes={limits.max_document_nodes} nodes")
        if parent.kind == "skip":
            stack.append(_Frame("skip", tag, loc))
            return
        if parent.kind in ("shape", "item"):
            self.problem(loc, f"element <{_display(name)}> inside <{parent.tag}>", unsupported=True)
            stack.append(_Frame("skip", tag, loc))
            return
        if not svg_ns or (tag not in GEOMETRY and tag != "g"):
            self.problem(loc, f"unsupported element <{_display(name)}>", unsupported=True)
            stack.append(_Frame("skip", tag, loc))
            return
        if tag == "g":
            stack.append(self.group_frame(loc, attrs))
        else:
            background = (
                tag == "rect"
                and parent.kind == "root"
                and index == 0
                and "data-prawn-background" in attrs
            )
            stack.append(self.shape_frame(tag, loc, attrs, background=background))

    def end(self, name: str) -> None:
        frame = self.stack.pop()
        parent = self.stack[-1] if self.stack else None
        match frame.kind:
            case "root":
                self.doc = self.finish_root(frame)
                return
            case "skip":
                return
            case "group":
                node = self.make(
                    frame.loc,
                    lambda: Group(
                        frame.children,
                        transform=frame.transform or Affine(),
                        style=frame.style or Style(),
                    ),
                )
            case "batch":
                node = self.finish_batch(frame)
            case "item":
                if parent is not None and parent.batch is not None and parent.batch.kind == "text":
                    parent.batch.texts.append(self.content(frame))
                return
            case _:  # shape
                node = frame.node if frame.build is None else frame.build(self.content(frame))
        if node is not None and parent is not None:
            if frame.transform is not None and frame.kind == "shape":
                transform = frame.transform
                inner: Node = node
                node = self.make(frame.loc, lambda: Group([inner], transform=transform))
            if node is not None:
                parent.children.append(node)

    def chars(self, data: str) -> None:
        frame = self.stack[-1]
        if frame.text is not None:
            frame.text.append(data)
            frame.text_len += len(data)
            if frame.text_len > self.limits.max_text_length:
                raise SvgParseError(
                    f"{frame.loc}: text longer than max_text_length={self.limits.max_text_length}"
                )
        elif frame.kind != "skip" and not frame.stray_reported and data.strip(v.WSP):
            frame.stray_reported = True
            self.problem(frame.loc, f"text content in <{frame.tag}>", unsupported=True)

    def content(self, frame: _Frame) -> str:
        raw = "".join(frame.text or ())
        return raw if frame.preserve else collapse_whitespace(raw)

    # --- frames ---

    def root_frame(self, attrs: dict[str, str]) -> _Frame:
        loc = "/svg"
        a = self.collect(
            loc,
            attrs,
            special=("width", "height", "viewBox", "version", "preserveAspectRatio"),
        )
        root: dict[str, Any] = {}
        for name in ("width", "height"):
            raw = a.special.get(name)
            if raw is not None:
                root[name] = self.value(loc, name, raw, _positive_length, None)
        if (raw := a.special.get("viewBox")) is not None:
            root["view_box"] = self.value(loc, "viewBox", raw, _view_box, None)
        par = a.special.get("preserveAspectRatio")
        if par is not None and par.split() not in (["xMidYMid"], ["xMidYMid", "meet"]):
            self.problem(
                f"{loc}@preserveAspectRatio", f"unsupported value {par!r}", unsupported=True
            )
        frame = _Frame("root", "svg", loc, root=root)
        if a.props:
            frame.style = self.style(loc, a.props)
            frame.geom = stroke_geometry(frame.style, INITIAL_GEOMETRY)
        return frame

    def finish_root(self, frame: _Frame) -> Document:
        root = frame.root or {}
        vb: BBox | None = root.get("view_box")
        width = root.get("width")
        height = root.get("height")
        if width is None:
            width = vb.width if vb is not None else None
        if height is None:
            height = vb.height if vb is not None else None
        if width is None or height is None or width <= 0 or height <= 0:
            raise SvgParseError("/svg: the document needs a positive width and height")
        children = frame.children
        if frame.style is not None and children:
            style = frame.style
            wrapped = self.make(frame.loc, lambda: Group(children, style=style))
            children = [wrapped] if wrapped is not None else []
        background = root.get("background")
        doc = self.make(
            frame.loc,
            lambda: Document(width, height, children=children, background=background, view_box=vb),
        )
        if doc is None:  # pragma: no cover - every part was validated already
            raise SvgParseError("/svg: invalid document")
        return doc

    def group_frame(self, loc: str, attrs: dict[str, str]) -> _Frame:
        kind = attrs.get("data-prawn-batch")
        text_kind = kind == "text"
        a = self.collect(
            loc,
            attrs,
            props=STYLE_PROPS | TEXT_PROPS if text_kind else STYLE_PROPS,
            special=("transform", "data-prawn-batch", "data-prawn-colors"),
        )
        transform = self.transform(loc, a)
        inherited = self.stack[-1].geom
        style = self.style(loc, a.props, inherited)
        geom = stroke_geometry(style, inherited)
        frame = _Frame("group", "g", loc, transform=transform, style=style, geom=geom)
        if kind is None:
            if "data-prawn-colors" in a.special:
                self.problem(
                    f"{loc}@data-prawn-colors", "only allowed on a batch group", unsupported=True
                )
            return frame
        if kind not in BATCH_KINDS:
            self.problem(
                f"{loc}@data-prawn-batch", f"unknown batch kind {kind!r}", unsupported=True
            )
            return frame
        g_opacity = style.opacity if "opacity" in a.props else None
        batch = _Batch(kind, style, transform, g_opacity, geom)
        if (raw := a.special.get("data-prawn-colors")) is not None:
            names = raw.split()
            if not set(names) <= {"fill", "stroke"}:
                self.problem(
                    f"{loc}@data-prawn-colors", f"invalid value {raw!r}", unsupported=False
                )
            batch.empty_colors = frozenset(names) & {"fill", "stroke"}
        if text_kind:
            family, size, anchor, baseline = self.text_props(loc, a.props)
            batch.font_family = family or batch.font_family
            batch.font_size = batch.font_size if size is None else size
            batch.anchor = anchor or batch.anchor
            batch.baseline = baseline or batch.baseline
        frame.kind = "batch"
        frame.batch = batch
        return frame

    def shape_frame(self, tag: str, loc: str, attrs: dict[str, str], *, background: bool) -> _Frame:
        special: tuple[str, ...] = ("transform",)
        if tag == "text":
            special += ("xml:space",)
        if background:
            special += ("data-prawn-background",)
        a = self.collect(
            loc,
            attrs,
            geometry=GEOMETRY[tag],
            props=STYLE_PROPS | TEXT_PROPS if tag == "text" else STYLE_PROPS,
            special=special,
        )
        frame = _Frame("shape", tag, loc)
        if background:
            color, reason = self.background(a)
            if color is not None:
                root = self.stack[0].root
                if root is not None:
                    root["background"] = color
                return frame
            self.problem(
                f"{loc}@data-prawn-background",
                f"not a document background: {reason}",
                unsupported=True,
            )
        if "transform" in a.special:
            frame.transform = self.transform(loc, a)
        style = self.style(loc, a.props, self.stack[-1].geom)
        if tag == "text":
            frame.text = []
            frame.preserve = a.special.get("xml:space") == "preserve"
            family, size, anchor, baseline = self.text_props(loc, a.props)
            x = self.number(loc, a, "x")
            y = self.number(loc, a, "y")

            def build(content: str) -> Node | None:
                return self.make(
                    loc,
                    lambda: Text(
                        x,
                        y,
                        content,
                        font_family=family or "sans-serif",
                        size=16.0 if size is None else size,
                        anchor=anchor or TextAnchor.START,
                        baseline=baseline or TextBaseline.ALPHABETIC,
                        style=style,
                    ),
                )

            frame.build = build
            return frame
        frame.node = self.make(loc, lambda: self.shape(tag, loc, a, style))
        return frame

    def background(self, a: _Attrs) -> tuple[Color | None, str]:
        """The color of a background rect as the writer makes it, or None and why not.

        It must cover the viewBox (or the canvas) exactly and set nothing but
        an opaque or translucent ``fill`` color, so that no information is lost.
        """
        if a.special.get("data-prawn-background") != "true":
            return None, "the value must be 'true'"
        if set(a.props) != {"fill"} or len(a.special) != 1:
            return None, "only 'fill' may be set"
        try:
            fill = v.paint(a.props["fill"])
            x, y, w, h = (v.length(a.geometry[k]) for k in ("x", "y", "width", "height"))
        except v.BadValue, v.Unsupported, KeyError:
            return None, "it needs x, y, width, height and a fill color"
        if not isinstance(fill, Color) or set(a.geometry) != {"x", "y", "width", "height"}:
            return None, "it needs x, y, width, height and a fill color"
        root = self.stack[0].root or {}
        vb: BBox | None = root.get("view_box")
        if vb is not None:
            expected = (vb.x0, vb.y0, vb.x1, vb.y1)
        else:
            width = root.get("width")
            height = root.get("height")
            expected = (0.0, 0.0, width, height)
        if (x, y, x + w, y + h) != expected:
            return None, "it does not cover the viewBox"
        return fill, ""

    def shape(self, tag: str, loc: str, a: _Attrs, style: Style) -> Node:
        n = self.number
        match tag:
            case "rect":
                rx = a.geometry.get("rx")
                ry = a.geometry.get("ry")
                rxv = n(loc, a, "rx")
                ryv = n(loc, a, "ry")
                if rx is not None and ry is None:
                    ryv = rxv
                elif ry is not None and rx is None:
                    rxv = ryv
                return Rect(
                    n(loc, a, "x"),
                    n(loc, a, "y"),
                    n(loc, a, "width"),
                    n(loc, a, "height"),
                    rx=rxv,
                    ry=ryv,
                    style=style,
                )
            case "circle":
                return Circle(n(loc, a, "cx"), n(loc, a, "cy"), n(loc, a, "r"), style=style)
            case "ellipse":
                return Ellipse(
                    n(loc, a, "cx"), n(loc, a, "cy"), n(loc, a, "rx"), n(loc, a, "ry"), style=style
                )
            case "line":
                return Line(
                    n(loc, a, "x1"), n(loc, a, "y1"), n(loc, a, "x2"), n(loc, a, "y2"), style=style
                )
            case "polyline":
                return Polyline(self.points(loc, a), style=style)
            case "polygon":
                return Polygon(self.points(loc, a), style=style)
            case _:
                return PathShape(self.path(loc, a.geometry.get("d", "")), style=style)

    def path(self, loc: str, data: str) -> Path:
        limit = self.limits.max_path_segments
        try:
            segments, error = parse_path_data(data, limit)
        except SegmentLimit:
            raise SvgParseError(
                f"{loc}@d: path has more than max_path_segments={limit} segments"
            ) from None
        if error is not None:
            self.problem(f"{loc}@d", f"invalid path data: {error}", unsupported=False)
        return Path([(cmd, *args) for cmd, args in segments])

    # --- batches ---

    def item_problem(self, attrs: dict[str, str]) -> str | None:
        """A reason why this item cannot be part of a batch, or None."""
        props: dict[str, str] = {}
        for name in ("fill", "stroke"):
            if name in attrs:
                props[name] = attrs[name]
        style = attrs.get("style")
        if style is not None:
            for decl in style.split(";"):
                key, _, value = decl.partition(":")
                key = key.strip(v.WSP).lower()
                if key in ("fill", "stroke"):
                    props[key] = value
        for name, raw in props.items():
            if raw.strip(v.WSP).lower() == "none":
                return f"per-item {name} 'none'"
        return None

    def batch_item(self, parent: _Frame, b: _Batch, loc: str, attrs: dict[str, str]) -> _Frame:
        limit = self.limits.max_batch_length
        if b.n >= limit:
            raise SvgParseError(f"{parent.loc}: batch has more than max_batch_length={limit} items")
        kind = b.kind
        text_kind = kind == "text"
        a = self.collect(
            loc,
            attrs,
            geometry=GEOMETRY[kind],
            props=frozenset(
                {"fill", "stroke", "opacity"} | ({"font-size"} if text_kind else set())
            ),
            special=("xml:space",) if text_kind else (),
        )
        cols = b.cols
        if kind == "polyline":
            pts = self.points(loc, a)
            cols.setdefault("x", array.array("d")).extend(p.x for p in pts)
            cols.setdefault("y", array.array("d")).extend(p.y for p in pts)
            b.counts.append(len(pts))
        else:
            for name in GEOMETRY[kind]:
                if kind == "rect" and name in ("rx", "ry"):
                    if name in a.geometry:
                        self.problem(
                            f"{loc}@{name}", "rounded corners in a rect batch", unsupported=True
                        )
                    continue
                cols.setdefault(name, array.array("d")).append(self.number(loc, a, name))
        if text_kind:
            size = b.font_size
            if (raw := a.props.get("font-size")) is not None:
                size = self.value(loc, "font-size", raw, v.non_negative_length, size)
            cols.setdefault("size", array.array("d")).append(size)
        for name, data, has in (("fill", b.fill, b.fill_has), ("stroke", b.stroke, b.stroke_has)):
            raw = a.props.get(name)
            c = None if raw is None else self.value(loc, name, raw, v.paint, None)
            if isinstance(c, Color):
                data.extend((c.r, c.g, c.b, c.a))
                has.append(1)
            else:
                data.extend(b"\0\0\0\0")
                has.append(0)
        op = 1.0
        if (raw := a.props.get("opacity")) is not None:
            op = self.value(loc, "opacity", raw, v.opacity, 1.0)
        b.opacity.append(op)
        b.n += 1
        frame = _Frame("item", kind, loc)
        if text_kind:
            frame.text = []
            frame.preserve = a.special.get("xml:space") == "preserve"
        return frame

    def degrade(self, frame: _Frame, b: _Batch, reason: str) -> None:
        """Turn the items read so far into individual nodes; the batch becomes a group."""
        b.degraded = True
        self.count += b.n  # the items become nodes of their own
        if self.count > self.limits.max_document_nodes:
            raise SvgParseError(
                f"{frame.loc}: more than max_document_nodes={self.limits.max_document_nodes} nodes"
            )
        nodes: list[Node] = []
        cols = b.cols
        width, cap, join, miter_limit, dash, dash_offset = b.g_geom
        j = 0
        for i in range(b.n):
            fill = Color(*b.fill[4 * i : 4 * i + 4]) if b.fill_has[i] else INHERIT
            stroke: Stroke | Inherit = INHERIT
            if b.stroke_has[i]:
                c = Color(*b.stroke[4 * i : 4 * i + 4])
                stroke = Stroke(
                    c,
                    width,
                    cap=cap,
                    join=join,
                    miter_limit=miter_limit,
                    dash=dash,
                    dash_offset=dash_offset,
                )
            style = Style(fill=fill, stroke=stroke, opacity=b.opacity[i])
            node: Node
            match b.kind:
                case "circle":
                    node = Circle(cols["cx"][i], cols["cy"][i], cols["r"][i], style=style)
                case "line":
                    node = Line(
                        cols["x1"][i], cols["y1"][i], cols["x2"][i], cols["y2"][i], style=style
                    )
                case "rect":
                    node = Rect(
                        cols["x"][i], cols["y"][i], cols["width"][i], cols["height"][i], style=style
                    )
                case "polyline":
                    k = b.counts[i]
                    pts = list(zip(cols["x"][j : j + k], cols["y"][j : j + k], strict=True))
                    j += k
                    node = Polyline(pts, style=style)
                case _:
                    node = Text(
                        cols["x"][i],
                        cols["y"][i],
                        b.texts[i],
                        font_family=b.font_family,
                        size=cols["size"][i],
                        anchor=b.anchor,
                        baseline=b.baseline,
                        style=style,
                    )
            nodes.append(node)
        frame.children = nodes

    def finish_batch(self, frame: _Frame) -> Node | None:
        b = frame.batch
        if b is None:  # pragma: no cover - batch frames always carry their state
            return None
        if not b.degraded:
            reason = _mixed(b)
            if reason is not None:
                self.problem(frame.loc, f"cannot coalesce batch: {reason}", unsupported=True)
                self.degrade(frame, b, reason)
        if b.degraded:
            return self.make(
                frame.loc, lambda: Group(frame.children, transform=b.g_transform, style=b.g_style)
            )
        g = b.g_style
        opacity = 1.0 if b.g_opacity is None else b.g_opacity
        style = self.make(
            frame.loc,
            lambda: Style(
                fill=g.fill,
                fill_opacity=g.fill_opacity,
                fill_rule=g.fill_rule,
                stroke=g.stroke,
                stroke_opacity=g.stroke_opacity,
                opacity=opacity,
            ),
        )
        if style is None:  # pragma: no cover - values were validated already
            return None
        if b.n:
            fill_colors = bytes(b.fill) if all(b.fill_has) else None
            stroke_colors = bytes(b.stroke) if all(b.stroke_has) else None
        else:  # an empty batch says on the group which color columns it has
            fill_colors = b"" if "fill" in b.empty_colors else None
            stroke_colors = b"" if "stroke" in b.empty_colors else None
        cols = b.cols
        kw: dict[str, Any] = {
            "style": style,
            "fill_colors": fill_colors,
            "stroke_colors": stroke_colors,
        }

        def col(name: str) -> array.array[float]:
            return cols.get(name, array.array("d"))

        batch_node: Node
        try:
            match b.kind:
                case "circle":
                    batch_node = CircleBatch(cx=col("cx"), cy=col("cy"), r=col("r"), **kw)
                case "line":
                    batch_node = LineBatch(
                        x1=col("x1"), y1=col("y1"), x2=col("x2"), y2=col("y2"), **kw
                    )
                case "rect":
                    batch_node = RectBatch(
                        x=col("x"), y=col("y"), w=col("width"), h=col("height"), **kw
                    )
                case "polyline":
                    batch_node = PolylineBatch(x=col("x"), y=col("y"), counts=b.counts, **kw)
                case _:
                    batch_node = TextBatch(
                        x=col("x"),
                        y=col("y"),
                        texts=b.texts,
                        size=col("size"),
                        font_family=b.font_family,
                        anchor=b.anchor,
                        baseline=b.baseline,
                        **kw,
                    )
        except ValidationError as err:
            if "max_" in err.message:
                raise SvgParseError(f"{frame.loc}: {err.message}") from None
            self.problem(frame.loc, f"cannot coalesce batch: {err}", unsupported=False)
            self.degrade(frame, b, str(err))
            return self.make(
                frame.loc, lambda: Group(frame.children, transform=b.g_transform, style=b.g_style)
            )
        if not b.g_transform.is_identity:
            return self.make(frame.loc, lambda: Group([batch_node], transform=b.g_transform))
        return batch_node


def _mixed(b: _Batch) -> str | None:
    if b.n == 0:
        return None
    for name, has in (("fill", b.fill_has), ("stroke", b.stroke_has)):
        if 0 < sum(has) < b.n:
            return f"some items have a {name} color and some do not"
    if any(op != 1.0 for op in b.opacity):
        return "items have their own opacity (batch opacity belongs on the group)"
    return None


# --- small value parsers that need model types ----------------------------------


def _enum[E: StrEnum](cls: type[E], *, unsupported: tuple[str, ...] = ()) -> Callable[[str], E]:
    def parse(text: str) -> E:
        s = text.strip(v.WSP)
        try:
            return cls(s)
        except ValueError:
            pass
        if s in unsupported:
            raise v.Unsupported(f"value {s!r} is not supported")
        choices = ", ".join(repr(m.value) for m in cls)
        raise v.BadValue(f"expected one of {choices}, got {s!r}")

    return parse


def _baseline(text: str) -> TextBaseline:
    s = text.strip(v.WSP)
    if s == "auto":
        return TextBaseline.ALPHABETIC
    try:
        return TextBaseline(s)
    except ValueError:
        pass
    if s in _SVG_KNOWN_BASELINES:
        raise v.Unsupported(f"dominant-baseline {s!r} is not supported")
    raise v.BadValue(f"invalid dominant-baseline {s!r}")


def _miter_limit(text: str) -> float:
    value = v.number(text)
    if value < 1:
        raise v.BadValue(f"stroke-miterlimit must be >= 1, got {text.strip(v.WSP)!r}")
    return value


def _dasharray(text: str) -> tuple[float, ...]:
    if text.strip(v.WSP) == "none":
        return ()
    values = v.length_list(text)
    if any(x < 0 for x in values):
        raise v.BadValue("stroke-dasharray values must be >= 0")
    if not any(values):
        return ()  # all zero: a solid line
    return tuple(values)


def _positive_length(text: str) -> float:
    value = v.length(text)
    if value <= 0:
        raise v.BadValue(f"must be > 0, got {text.strip(v.WSP)!r}")
    return value


def _view_box(text: str) -> BBox:
    values = v.number_list(text)
    if len(values) != 4:
        raise v.BadValue("viewBox needs four numbers")
    x, y, w, h = values
    if w <= 0 or h <= 0:
        raise v.BadValue("viewBox width and height must be > 0")
    try:
        return BBox(x, y, x + w, y + h)
    except ValidationError:
        raise v.BadValue("viewBox out of range") from None


# --- entry points --------------------------------------------------------------


def _forbid(*_: object) -> int:
    raise SvgParseError("DOCTYPE and ENTITY declarations are not allowed")


def _run(
    data: str | Buffer, strict: bool, limits: Limits | None
) -> tuple[Document, list[SvgWarning]]:
    lim = Limits.current() if limits is None else limits
    if not isinstance(lim, Limits):
        raise TypeError(f"limits must be a Limits, got {type(lim).__name__}")
    text = _decode(data, lim.max_svg_bytes)
    m = _FORBIDDEN.search(text)
    if m is not None:
        raise SvgParseError(
            f"DOCTYPE and ENTITY declarations are not allowed (found {m.group()!r})"
        )
    reader = _Reader(strict, lim)
    parser = ParserCreate(namespace_separator=" ")
    parser.buffer_text = True
    parser.SetParamEntityParsing(_XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartDoctypeDeclHandler = _forbid
    parser.EntityDeclHandler = _forbid
    parser.UnparsedEntityDeclHandler = _forbid
    parser.ExternalEntityRefHandler = _forbid
    parser.StartElementHandler = reader.start
    parser.EndElementHandler = reader.end
    parser.CharacterDataHandler = reader.chars
    with lim.use():
        try:
            parser.Parse(text, True)
        except ExpatError as err:
            raise SvgParseError(f"malformed XML: {err}") from None
        except UnicodeError as err:
            raise SvgParseError(f"cannot encode input: {err}") from None
        except RecursionError:  # pragma: no cover - the reader does not recurse
            raise SvgParseError("document is nested too deeply") from None
    if reader.doc is None:  # pragma: no cover - expat reports an unclosed root
        raise SvgParseError("no <svg> element")
    found = reader.warnings
    if reader.suppressed:
        found.append(SvgWarning("", f"{reader.suppressed} more warnings were not reported"))
    return reader.doc, found


def parse(data: str | Buffer, *, strict: bool = True, limits: Limits | None = None) -> Document:
    """Parse SVG text (``str``, or ``bytes`` in UTF-8, UTF-16 or ISO-8859-1) into a Document.

    ``strict=True`` raises ``UnsupportedFeatureError`` for valid SVG outside
    prawn's subset and ``SvgParseError`` for malformed input. ``strict=False``
    drops what it cannot represent and reports each drop as an
    ``SvgWarning`` through ``warnings.warn``; use ``parse_with_warnings`` to
    get them as a list instead. ``limits`` (default: ``Limits.current()``)
    bounds the input; exceeding a limit is always an ``SvgParseError``.
    """
    doc, found = _run(data, strict, limits)
    for w in found:
        warnings.warn(w, stacklevel=2)
    return doc


def parse_with_warnings(
    data: str | Buffer, *, limits: Limits | None = None
) -> tuple[Document, list[SvgWarning]]:
    """Parse leniently (``strict=False``) and return the Document and the warnings."""
    return _run(data, False, limits)
