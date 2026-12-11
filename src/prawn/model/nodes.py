"""Model nodes: a typed, validated, immutable DOM for prawn's SVG subset (DESIGN.md 4.1)."""

from collections.abc import Buffer, Iterable, Sequence
from dataclasses import dataclass, field

from prawn._validate import (
    describe,
    instance,
    member,
    non_negative,
    number,
    positive,
    validating,
)
from prawn.color import Color
from prawn.errors import ValidationError
from prawn.geometry import Affine, BBox, Point
from prawn.limits import Limits
from prawn.model.batches import CircleBatch, LineBatch, PolylineBatch, RectBatch, TextBatch
from prawn.model.columns import to_points
from prawn.model.path import Path
from prawn.model.style import Style, TextAnchor, TextBaseline, to_paint
from prawn.model.text import check_font_family, check_text

__all__ = [
    "Circle",
    "Document",
    "Ellipse",
    "Group",
    "Line",
    "Node",
    "PathShape",
    "Polygon",
    "Polyline",
    "Rect",
    "Text",
]

_DEFAULT_STYLE = Style()


def _set(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


def _style(obj: object, style: object) -> None:
    _set(obj, "style", instance(Style, style, "style"))


@dataclass(frozen=True, slots=True, init=False)
class Rect:
    """``<rect>``: corner (x, y), size (w, h) >= 0, corner radii rx, ry >= 0.

    As in SVG, a radius that is not given equals the other one (both
    default to 0): ``Rect(0, 0, 10, 10, rx=3)`` has circular corners.
    """

    x: float
    y: float
    w: float
    h: float
    rx: float
    ry: float
    style: Style

    def __init__(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        rx: float | None = None,
        ry: float | None = None,
        style: Style = _DEFAULT_STYLE,
    ) -> None:
        with validating("Rect"):
            _set(self, "x", number(x, "x"))
            _set(self, "y", number(y, "y"))
            _set(self, "w", non_negative(w, "w"))
            _set(self, "h", non_negative(h, "h"))
            rxv = 0.0 if rx is None else non_negative(rx, "rx")
            ryv = rxv if ry is None else non_negative(ry, "ry")
            if rx is None:
                rxv = ryv
            _set(self, "rx", rxv)
            _set(self, "ry", ryv)
            _style(self, style)


@dataclass(frozen=True, slots=True, init=False)
class Circle:
    """``<circle>``: center (cx, cy), radius r >= 0."""

    cx: float
    cy: float
    r: float
    style: Style

    def __init__(self, cx: float, cy: float, r: float, *, style: Style = _DEFAULT_STYLE) -> None:
        with validating("Circle"):
            _set(self, "cx", number(cx, "cx"))
            _set(self, "cy", number(cy, "cy"))
            _set(self, "r", non_negative(r, "r"))
            _style(self, style)


@dataclass(frozen=True, slots=True, init=False)
class Ellipse:
    """``<ellipse>``: center (cx, cy), radii rx, ry >= 0."""

    cx: float
    cy: float
    rx: float
    ry: float
    style: Style

    def __init__(
        self, cx: float, cy: float, rx: float, ry: float, *, style: Style = _DEFAULT_STYLE
    ) -> None:
        with validating("Ellipse"):
            _set(self, "cx", number(cx, "cx"))
            _set(self, "cy", number(cy, "cy"))
            _set(self, "rx", non_negative(rx, "rx"))
            _set(self, "ry", non_negative(ry, "ry"))
            _style(self, style)


@dataclass(frozen=True, slots=True, init=False)
class Line:
    """``<line>`` from (x1, y1) to (x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    style: Style

    def __init__(
        self, x1: float, y1: float, x2: float, y2: float, *, style: Style = _DEFAULT_STYLE
    ) -> None:
        with validating("Line"):
            _set(self, "x1", number(x1, "x1"))
            _set(self, "y1", number(y1, "y1"))
            _set(self, "x2", number(x2, "x2"))
            _set(self, "y2", number(y2, "y2"))
            _style(self, style)


type PointsInput = Iterable[Point | tuple[float, float] | Sequence[float]] | Buffer
"""(x, y) pairs, or a buffer of shape (N, 2) such as a NumPy array."""


def _points(value: object) -> tuple[Point, ...]:
    if not isinstance(value, (str, bytes, bytearray)):
        try:
            mv = memoryview(value)  # type: ignore
        except TypeError:
            mv = None
        if mv is not None:  # an (N, 2) array, e.g. from NumPy
            flat = to_points(mv, "points")
            return tuple(Point(flat[i], flat[i + 1]) for i in range(0, len(flat), 2))
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise ValidationError(
            f"expected a sequence of (x, y) pairs, got {describe(value)}", "points"
        )
    out: list[Point] = []
    for i, p in enumerate(value):
        if isinstance(p, Point):
            out.append(p)
            continue
        if isinstance(p, (str, bytes)) or not isinstance(p, Sequence) or len(p) != 2:
            raise ValidationError(f"expected an (x, y) pair, got {describe(p)}", f"points[{i}]")
        out.append(Point(number(p[0], f"points[{i}].x"), number(p[1], f"points[{i}].y")))
    return tuple(out)


@dataclass(frozen=True, slots=True, init=False)
class Polyline:
    """``<polyline>``: an open sequence of points."""

    points: tuple[Point, ...]
    style: Style

    def __init__(self, points: PointsInput, *, style: Style = _DEFAULT_STYLE) -> None:
        with validating("Polyline"):
            _set(self, "points", _points(points))
            _style(self, style)


@dataclass(frozen=True, slots=True, init=False)
class Polygon:
    """``<polygon>``: a closed sequence of points."""

    points: tuple[Point, ...]
    style: Style

    def __init__(self, points: PointsInput, *, style: Style = _DEFAULT_STYLE) -> None:
        with validating("Polygon"):
            _set(self, "points", _points(points))
            _style(self, style)


@dataclass(frozen=True, slots=True, init=False)
class PathShape:
    """``<path>``: a ``Path`` (the geometry value type) plus a style."""

    path: Path
    style: Style

    def __init__(self, path: Path, *, style: Style = _DEFAULT_STYLE) -> None:
        with validating("PathShape"):
            _set(self, "path", instance(Path, path, "path"))
            _style(self, style)


@dataclass(frozen=True, slots=True, init=False)
class Text:
    """``<text>``: a string drawn at (x, y).

    ``font_family`` names the bundled font or a registered one (resolved
    later, at layout time); ``size`` is the font size in user units.
    """

    x: float
    y: float
    content: str
    font_family: str
    size: float
    anchor: TextAnchor
    baseline: TextBaseline
    style: Style

    def __init__(
        self,
        x: float,
        y: float,
        content: str,
        *,
        font_family: str = "sans-serif",
        size: float = 16.0,
        anchor: TextAnchor | str = TextAnchor.START,
        baseline: TextBaseline | str = TextBaseline.ALPHABETIC,
        style: Style = _DEFAULT_STYLE,
    ) -> None:
        with validating("Text"):
            _set(self, "x", number(x, "x"))
            _set(self, "y", number(y, "y"))
            _set(self, "content", check_text(content, "content"))
            _set(self, "font_family", check_font_family(font_family, "font_family"))
            _set(self, "size", non_negative(size, "size"))
            _set(self, "anchor", member(TextAnchor, anchor, "anchor"))
            _set(self, "baseline", member(TextBaseline, baseline, "baseline"))
            _style(self, style)


@dataclass(frozen=True, slots=True, init=False)
class Group:
    """``<g>``: children with a shared transform and style.

    ``opacity`` (``style.opacity``) is group opacity: the children are
    composited as one layer (DESIGN.md 6).
    """

    children: tuple[Node, ...]
    transform: Affine
    style: Style
    depth: int = field(init=False, repr=False, compare=False)
    """Nesting depth: 1 for a group without child groups."""
    node_count: int = field(init=False, repr=False, compare=False)
    """Number of nodes in this subtree, including the group itself."""

    def __init__(
        self,
        children: Iterable[Node] = (),
        *,
        transform: Affine = Affine(),  # noqa: B008 - Affine is immutable
        style: Style = _DEFAULT_STYLE,
    ) -> None:
        with validating("Group"):
            kids, depth, count = _children(children)
            limits = Limits.current()
            if depth + 1 > limits.max_depth:
                raise ValidationError(
                    f"nesting depth {depth + 1} exceeds max_depth={limits.max_depth}"
                )
            if count + 1 > limits.max_document_nodes:
                raise ValidationError(
                    f"{count + 1} nodes exceed max_document_nodes={limits.max_document_nodes}"
                )
            _set(self, "children", kids)
            _set(self, "transform", instance(Affine, transform, "transform"))
            _style(self, style)
            _set(self, "depth", depth + 1)
            _set(self, "node_count", count + 1)

    @property
    def opacity(self) -> float:
        """The group's opacity (``style.opacity``), applied to the group as a whole."""
        return self.style.opacity


@dataclass(frozen=True, slots=True, init=False)
class Document:
    """``<svg>``: the root. Size in pixels, optional viewBox and background."""

    width: float
    height: float
    children: tuple[Node, ...]
    background: Color | None
    view_box: BBox | None

    def __init__(
        self,
        width: float,
        height: float,
        *,
        children: Iterable[Node] = (),
        background: Color | str | None = None,
        view_box: BBox | None = None,
    ) -> None:
        with validating("Document"):
            _set(self, "width", positive(width, "width"))
            _set(self, "height", positive(height, "height"))
            kids, depth, count = _children(children)
            limits = Limits.current()
            if depth > limits.max_depth:
                raise ValidationError(f"nesting depth {depth} exceeds max_depth={limits.max_depth}")
            if count + 1 > limits.max_document_nodes:
                raise ValidationError(
                    f"{count + 1} nodes exceed max_document_nodes={limits.max_document_nodes}"
                )
            _set(self, "children", kids)
            bg = to_paint(background, "background")
            if not (bg is None or isinstance(bg, Color)):
                raise ValidationError(f"expected a Color or None, got {bg!r}", "background")
            _set(self, "background", bg)
            if view_box is not None:
                vb = instance(BBox, view_box, "view_box")
                if vb.width <= 0 or vb.height <= 0:
                    raise ValidationError(
                        f"width and height must be > 0, got {vb.width!r} x {vb.height!r}",
                        "view_box",
                    )
            _set(self, "view_box", view_box)


type Node = (
    Group
    | Rect
    | Circle
    | Ellipse
    | Line
    | Polyline
    | Polygon
    | PathShape
    | Text
    | CircleBatch
    | LineBatch
    | RectBatch
    | PolylineBatch
    | TextBatch
)
"""Any node that can be a child of a Group or Document."""

NODE_TYPES: tuple[type, ...] = (
    Group,
    Rect,
    Circle,
    Ellipse,
    Line,
    Polyline,
    Polygon,
    PathShape,
    Text,
    CircleBatch,
    LineBatch,
    RectBatch,
    PolylineBatch,
    TextBatch,
)


def _children(value: object) -> tuple[tuple[Node, ...], int, int]:
    """Validate children; return them with the max group depth and node count below."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ValidationError(f"expected a sequence of nodes, got {describe(value)}", "children")
    kids = tuple(value)
    depth = 0
    count = 0
    for i, child in enumerate(kids):
        if isinstance(child, Group):
            depth = max(depth, child.depth)
            count += child.node_count
        elif isinstance(child, NODE_TYPES):
            count += 1
        else:
            raise ValidationError(f"expected a node, got {describe(child)}", f"children[{i}]")
    return kids, depth, count
