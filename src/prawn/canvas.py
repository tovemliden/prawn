"""Canvas: the mutable builder for an immutable Document (DESIGN.md 3).

Each drawing call validates its input at once and appends one node.
Errors are ``ValidationError`` with a path into the document being built,
for example ``Document.children[3].style.fill``. A failed call adds nothing.

A Canvas is a plain mutable object: use one per thread (or lock it).
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from prawn._validate import describe, instance, reroot
from prawn.color import Color
from prawn.errors import PrawnError, ValidationError
from prawn.font._font import Font
from prawn.font._registry import use as use_font
from prawn.geometry import Affine, BBox
from prawn.limits import Limits, using
from prawn.model.batches import (
    CircleBatch,
    ColumnInput,
    LineBatch,
    PolylineBatch,
    RectBatch,
    TextBatch,
)
from prawn.model.nodes import (
    Circle,
    Document,
    Ellipse,
    Group,
    Line,
    Node,
    PathShape,
    PointsInput,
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
    Stroke,
    Style,
    TextAnchor,
    TextBaseline,
    to_paint,
)
from prawn.raster.backend import Backend
from prawn.raster.image import Image

__all__ = ["Canvas"]

type PaintLike = Color | str | Inherit | None
type StrokeLike = Stroke | Color | str | Inherit | None
type BatchPaint = PaintLike | bytes | Sequence[Color | str] | Any
"""A shared paint, or per-item colors (a uint8 RGBA buffer or a sequence of colors)."""


@dataclass(slots=True)
class _Frame:
    index: int
    transform: Affine
    style: Style
    children: list[Node] = field(default_factory=list)


def _with_font[N: Node](font: object, make: Callable[[str], N]) -> N:
    """Build a text node for ``font`` (a family name or a Font; see ``Canvas.text``).

    The node is validated before a Font is registered, so a failed call
    leaves the registry unchanged.
    """
    if isinstance(font, str):
        return make(font)
    if not isinstance(font, Font):
        raise ValidationError(
            f"expected a font family name (str) or prawn.Font, got {describe(font)}", "Text.font"
        )
    node = make(font.family)
    try:
        use_font(font)
    except ValidationError as err:
        raise ValidationError(err.message, "Text.font") from None
    return node


def _is_shared(value: object) -> bool:
    return value is None or value is INHERIT or isinstance(value, (str, Color, Stroke))


class Canvas:
    """Builds a Document with drawing calls; ``canvas.document`` is the result.

    ``Canvas(width, height, *, background=None, view_box=None, limits=None)``:
    ``width`` and ``height`` are the output size in pixels; ``view_box`` maps
    a user-space rectangle onto it (default: the same size, origin top left,
    y down). ``background`` (a color, default transparent) fills the image
    before drawing.

    Every drawing method validates its arguments at once, adds one node
    and returns it. Style arguments are keyword-only and the same on every
    method: ``fill``, ``stroke`` (a color, or a ``Stroke`` for width, caps,
    joins and dashes), ``stroke_width``, ``opacity``, ``fill_rule``,
    ``fill_opacity`` and ``stroke_opacity``; left out, they inherit from
    the enclosing group (SVG semantics). ``None`` means no paint.

    ``limits`` applies to everything this canvas builds; by default the
    limits current when the canvas is created (``Limits.current()``) apply.
    """

    __slots__ = (
        "_background",
        "_cached",
        "_count",
        "_height",
        "_limits",
        "_root",
        "_stack",
        "_view_box",
        "_width",
    )

    def __init__(
        self,
        width: float,
        height: float,
        *,
        background: Color | str | None = None,
        view_box: BBox | None = None,
        limits: Limits | None = None,
    ) -> None:
        self._limits = (
            Limits.current() if limits is None else instance(Limits, limits, "Canvas.limits")
        )
        with using(self._limits):
            empty = Document(width, height, background=background, view_box=view_box)
        self._width = empty.width
        self._height = empty.height
        self._background = empty.background
        self._view_box = empty.view_box
        self._root: list[Node] = []
        self._stack: list[_Frame] = []
        self._count = 1  # the document itself
        self._cached: Document | None = empty

    # --- internals ---

    def _current(self) -> list[Node]:
        return self._stack[-1].children if self._stack else self._root

    def _prefix(self) -> str:
        parts = ["Document"]
        parts += [f".children[{f.index}]" for f in self._stack]
        parts.append(f".children[{len(self._current())}]")
        return "".join(parts)

    def _style(
        self,
        prefix: str,
        *,
        fill: object,
        stroke: object,
        stroke_width: float | None,
        opacity: float,
        fill_rule: object = INHERIT,
        fill_opacity: object = INHERIT,
        stroke_opacity: object = INHERIT,
    ) -> Style:
        try:
            if stroke_width is not None:
                if isinstance(stroke, Stroke):
                    raise ValidationError(
                        "give the width in the Stroke, not as stroke_width", "Style.stroke"
                    )
                paint = INHERIT if stroke is INHERIT else to_paint(stroke, "Style.stroke")
                if paint is None:
                    raise ValidationError("stroke_width given with stroke=None", "Style.stroke")
                try:
                    stroke = Stroke(paint, stroke_width)
                except ValidationError as err:
                    raise reroot(err, "Style.stroke") from None
            return Style(
                fill=fill,  # type: ignore
                stroke=stroke,  # type: ignore
                fill_rule=fill_rule,  # type: ignore
                opacity=opacity,
                fill_opacity=fill_opacity,  # type: ignore
                stroke_opacity=stroke_opacity,  # type: ignore
            )
        except ValidationError as err:
            raise reroot(err, f"{prefix}.style") from None

    def _reserve(self, prefix: str, n: int = 1) -> None:
        limit = self._limits.max_document_nodes
        if self._count + n > limit:
            raise ValidationError(f"document would exceed max_document_nodes={limit}", prefix)

    def _add[N: Node](self, prefix: str, make: Callable[[], N]) -> N:
        self._reserve(prefix)
        with using(self._limits):
            try:
                node = make()
            except ValidationError as err:
                raise reroot(err, prefix) from None
        self._current().append(node)
        self._count += 1
        self._cached = None
        return node

    def _shape[N: Node](
        self,
        make: Callable[[Style], N],
        fill: object,
        stroke: object,
        stroke_width: float | None,
        opacity: float,
        fill_rule: object,
        fill_opacity: object,
        stroke_opacity: object,
    ) -> N:
        prefix = self._prefix()
        style = self._style(
            prefix,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
            opacity=opacity,
            fill_rule=fill_rule,
            fill_opacity=fill_opacity,
            stroke_opacity=stroke_opacity,
        )
        return self._add(prefix, lambda: make(style))

    def _batch[N: Node](
        self,
        make: Callable[[Style, object, object], N],
        fill: object,
        stroke: object,
        stroke_width: float | None,
        opacity: float,
        fill_opacity: object,
        stroke_opacity: object,
    ) -> N:
        prefix = self._prefix()
        fill_colors: object = None
        stroke_colors: object = None
        if not _is_shared(fill):
            fill_colors, fill = fill, INHERIT
        if not _is_shared(stroke):
            stroke_colors, stroke = stroke, INHERIT
        style = self._style(
            prefix,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
            opacity=opacity,
            fill_opacity=fill_opacity,
            stroke_opacity=stroke_opacity,
        )
        return self._add(prefix, lambda: make(style, fill_colors, stroke_colors))

    # --- single primitives ---

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        rx: float | None = None,
        ry: float | None = None,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Rect:
        """Add a rectangle. A radius not given equals the other one (as in SVG)."""
        return self._shape(
            lambda s: Rect(x, y, w, h, rx=rx, ry=ry, style=s),
            fill, stroke, stroke_width, opacity, fill_rule, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Circle:
        """Add a circle with center ``(cx, cy)`` and radius ``r``."""
        return self._shape(
            lambda s: Circle(cx, cy, r, style=s),
            fill, stroke, stroke_width, opacity, fill_rule, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        *,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Ellipse:
        """Add an axis-aligned ellipse with center ``(cx, cy)`` and radii ``rx``, ``ry``."""
        return self._shape(
            lambda s: Ellipse(cx, cy, rx, ry, style=s),
            fill, stroke, stroke_width, opacity, fill_rule, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Line:
        """Add a line segment from ``(x1, y1)`` to ``(x2, y2)`` (it needs a ``stroke``)."""
        return self._shape(
            lambda s: Line(x1, y1, x2, y2, style=s),
            fill, stroke, stroke_width, opacity, fill_rule, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def polyline(
        self,
        points: PointsInput,
        *,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Polyline:
        """Add an open polyline through ``points`` (pairs, or an (N, 2) buffer)."""
        return self._shape(
            lambda s: Polyline(points, style=s),
            fill, stroke, stroke_width, opacity, fill_rule, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def polygon(
        self,
        points: PointsInput,
        *,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Polygon:
        """Add a closed polygon through ``points`` (pairs, or an (N, 2) buffer)."""
        return self._shape(
            lambda s: Polygon(points, style=s),
            fill, stroke, stroke_width, opacity, fill_rule, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def path(
        self,
        path: Path,
        *,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> PathShape:
        """Add a ``prawn.Path`` (lines, Béziers, arcs) as a shape."""
        return self._shape(
            lambda s: PathShape(path, style=s),
            fill, stroke, stroke_width, opacity, fill_rule, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        font: str | Font = "sans-serif",
        size: float = 16.0,
        anchor: TextAnchor | str = TextAnchor.START,
        baseline: TextBaseline | str = TextBaseline.ALPHABETIC,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Text:
        """Add one line of text, placed at ``(x, y)`` by ``anchor`` and ``baseline``.

        ``anchor`` and ``baseline`` work as SVG's ``text-anchor`` and
        ``dominant-baseline``; ``size`` is the font size in user units.

        ``font`` is a family name (or CSS-style list, resolved through
        ``prawn.font.get`` when the text is rendered) or a ``prawn.Font``.
        A ``Font`` is stored by its family name and registered under it if
        that name is free; passing it again, or another ``Font`` loaded
        from the same bytes, changes nothing. If the name already belongs
        to a different font, the call raises ``ValidationError`` instead of
        replacing it: register such a font under a name of its own with
        ``prawn.font.register(font, name)`` and pass ``font=name``.
        """
        return self._shape(
            lambda s: _with_font(
                font,
                lambda family: Text(
                    x, y, content, font_family=family, size=size, anchor=anchor,
                    baseline=baseline, style=s,
                ),
            ),
            fill, stroke, stroke_width, opacity, INHERIT, fill_opacity, stroke_opacity,
        )  # fmt: skip

    # --- batches ---

    def circles(
        self,
        cx: ColumnInput,
        cy: ColumnInput,
        r: ColumnInput,
        *,
        fill: BatchPaint = INHERIT,
        stroke: BatchPaint = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> CircleBatch:
        """Add N circles. Columns broadcast; ``fill``/``stroke`` may be per-item colors."""
        return self._batch(
            lambda s, fc, sc: CircleBatch(
                cx=cx, cy=cy, r=r, style=s, fill_colors=fc, stroke_colors=sc
            ),
            fill, stroke, stroke_width, opacity, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def lines(
        self,
        x1: ColumnInput,
        y1: ColumnInput,
        x2: ColumnInput,
        y2: ColumnInput,
        *,
        stroke: BatchPaint = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> LineBatch:
        """Add N line segments. ``stroke`` may be per-item colors."""
        return self._batch(
            lambda s, fc, sc: LineBatch(
                x1=x1, y1=y1, x2=x2, y2=y2, style=s, fill_colors=fc, stroke_colors=sc
            ),
            INHERIT, stroke, stroke_width, opacity, INHERIT, stroke_opacity,
        )  # fmt: skip

    def rects(
        self,
        x: ColumnInput,
        y: ColumnInput,
        w: ColumnInput,
        h: ColumnInput,
        *,
        fill: BatchPaint = INHERIT,
        stroke: BatchPaint = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> RectBatch:
        """Add N axis-aligned rectangles.

        Columns broadcast; ``fill``/``stroke`` may be per-item colors.
        """
        return self._batch(
            lambda s, fc, sc: RectBatch(
                x=x, y=y, w=w, h=h, style=s, fill_colors=fc, stroke_colors=sc
            ),
            fill, stroke, stroke_width, opacity, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def polylines(
        self,
        x: ColumnInput,
        y: ColumnInput,
        counts: Sequence[int] | Any,
        *,
        fill: BatchPaint = INHERIT,
        stroke: BatchPaint = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> PolylineBatch:
        """Add N polylines: concatenated vertices ``x``, ``y`` and per-polyline ``counts``."""
        return self._batch(
            lambda s, fc, sc: PolylineBatch(
                x=x, y=y, counts=counts, style=s, fill_colors=fc, stroke_colors=sc
            ),
            fill, stroke, stroke_width, opacity, fill_opacity, stroke_opacity,
        )  # fmt: skip

    def texts(
        self,
        x: ColumnInput,
        y: ColumnInput,
        texts: Sequence[str],
        *,
        font: str | Font = "sans-serif",
        size: ColumnInput = 16.0,
        anchor: TextAnchor | str = TextAnchor.START,
        baseline: TextBaseline | str = TextBaseline.ALPHABETIC,
        fill: BatchPaint = INHERIT,
        stroke: BatchPaint = INHERIT,
        stroke_width: float | None = None,
        opacity: float = 1.0,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> TextBatch:
        """Add N text labels (e.g. plot tick labels) in one font.

        ``x``, ``y`` and ``size`` broadcast; ``fill``/``stroke`` may be
        per-item colors. ``font`` works as in :meth:`text`.
        """
        return self._batch(
            lambda s, fc, sc: _with_font(
                font,
                lambda family: TextBatch(
                    x=x, y=y, texts=texts, font_family=family, size=size, anchor=anchor,
                    baseline=baseline, style=s, fill_colors=fc, stroke_colors=sc,
                ),
            ),
            fill, stroke, stroke_width, opacity, fill_opacity, stroke_opacity,
        )  # fmt: skip

    # --- groups ---

    @contextmanager
    def group(
        self,
        transform: Affine | None = None,
        *,
        opacity: float = 1.0,
        fill: PaintLike = INHERIT,
        stroke: StrokeLike = INHERIT,
        stroke_width: float | None = None,
        fill_rule: FillRule | str | Inherit = INHERIT,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> Generator[None]:
        """Draw calls inside the ``with`` block go into a new ``Group``.

        The group is added when the block ends. If the block raises, the
        group and everything drawn in it are discarded.
        """
        prefix = self._prefix()
        style = self._style(
            prefix,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
            opacity=opacity,
            fill_rule=fill_rule,
            fill_opacity=fill_opacity,
            stroke_opacity=stroke_opacity,
        )
        tf = Affine() if transform is None else instance(Affine, transform, f"{prefix}.transform")
        depth = len(self._stack) + 1
        if depth > self._limits.max_depth:
            raise ValidationError(
                f"nesting depth {depth} exceeds max_depth={self._limits.max_depth}", prefix
            )
        self._reserve(prefix)
        saved_count = self._count
        frame = _Frame(len(self._current()), tf, style)
        self._stack.append(frame)
        self._count += 1
        self._cached = None
        try:
            yield
        except BaseException:
            self._stack.pop()
            self._count = saved_count
            raise
        self._stack.pop()
        with using(self._limits):
            try:
                g = Group(frame.children, transform=frame.transform, style=frame.style)
            except ValidationError as err:
                self._count = saved_count
                raise reroot(err, prefix) from None
        self._current().append(g)

    # --- result ---

    def to_svg(self, *, text: Literal["text", "outlines"] = "text") -> str:
        """The document drawn so far as SVG text (see ``prawn.svg.to_svg``)."""
        from prawn.svg import to_svg

        return to_svg(self.document, text=text)

    def render(
        self,
        *,
        backend: str | Backend = "auto",
        antialias: bool = True,
        tolerance: float = 0.1,
    ) -> Image:
        """Rasterize the document drawn so far (see ``prawn.render``).

        The canvas's limits apply (``Limits.max_image_pixels`` among them).
        """
        from prawn.raster.render import render

        document = self.document
        with using(self._limits):
            return render(document, backend=backend, antialias=antialias, tolerance=tolerance)

    @property
    def document(self) -> Document:
        """The immutable, validated Document drawn so far."""
        if self._stack:
            raise PrawnError("cannot build the document while a group is still open")
        if self._cached is None:
            with using(self._limits):
                self._cached = Document(
                    self._width,
                    self._height,
                    children=self._root,
                    background=self._background,
                    view_box=self._view_box,
                )
        return self._cached
