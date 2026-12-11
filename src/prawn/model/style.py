"""Style values: paints, strokes, fill rules and opacities (DESIGN.md 4.2).

Each style property is one of:

* a value (a ``Color``, a ``Stroke``, a ``FillRule``, a float), which was
  specified for this node;
* ``None`` for ``fill`` and ``stroke``: no paint (SVG ``"none"``);
* ``INHERIT``: not specified here. The lowering pass resolves it from the
  parent, or uses the SVG initial value (fill black, no stroke, nonzero,
  opacities 1).

``opacity`` is not inherited in SVG, so it is always a float (default 1).
"""

from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Final

from prawn._validate import (
    describe,
    member,
    non_negative,
    number,
    unit_interval,
    validating,
)
from prawn.color import Color
from prawn.errors import ValidationError

__all__ = [
    "INHERIT",
    "FillRule",
    "Inherit",
    "LineCap",
    "LineJoin",
    "Paint",
    "Stroke",
    "Style",
    "TextAnchor",
    "TextBaseline",
]


class Inherit(Enum):
    """Marker type for "not specified here; inherit from the parent"."""

    INHERIT = "inherit"

    def __repr__(self) -> str:
        return "INHERIT"


INHERIT: Final = Inherit.INHERIT

type Paint = Color
"""A paint server. Only solid colors in v1; gradients are a later variant."""


class FillRule(StrEnum):
    """How the inside of a self-overlapping shape is decided (SVG ``fill-rule``)."""

    NONZERO = "nonzero"
    EVENODD = "evenodd"


class LineCap(StrEnum):
    """The shape of the ends of an open stroked subpath (SVG ``stroke-linecap``)."""

    BUTT = "butt"
    ROUND = "round"
    SQUARE = "square"


class LineJoin(StrEnum):
    """The shape of a stroke's corners (SVG ``stroke-linejoin``)."""

    MITER = "miter"
    ROUND = "round"
    BEVEL = "bevel"


class TextAnchor(StrEnum):
    """Which point of a text run lies at its x (SVG ``text-anchor``)."""

    START = "start"
    MIDDLE = "middle"
    END = "end"


class TextBaseline(StrEnum):
    """Values of SVG ``dominant-baseline`` that prawn supports."""

    ALPHABETIC = "alphabetic"
    MIDDLE = "middle"
    CENTRAL = "central"
    HANGING = "hanging"
    TEXT_TOP = "text-top"
    TEXT_BOTTOM = "text-bottom"


def to_color(value: object, path: str) -> Color:
    if isinstance(value, Color):
        return value
    if isinstance(value, str):
        try:
            return Color.parse(value)
        except ValidationError as err:
            raise ValidationError(err.message, path) from None
    raise ValidationError(f"expected a Color or a color string, got {describe(value)}", path)


def to_paint(value: object, path: str) -> Color | Inherit | None:
    """Color, color string, None or "none" (no paint), or INHERIT."""
    if value is None or value is INHERIT:
        return value
    if isinstance(value, str) and value.strip(" \t\n\r\f").lower() == "none":
        return None
    return to_color(value, path)


def _maybe_unit(value: object, path: str) -> float | Inherit:
    return INHERIT if value is INHERIT else unit_interval(value, path)


@dataclass(frozen=True, slots=True, init=False)
class Stroke:
    """Stroke properties: paint, width, caps, joins and dashes.

    ``paint`` may be ``INHERIT`` (the stroke color comes from the parent, or
    from a batch's per-item colors). Use ``Style(stroke=None)`` for "no
    stroke".
    """

    paint: Color | Inherit
    width: float
    cap: LineCap
    join: LineJoin
    miter_limit: float
    dash: tuple[float, ...]
    dash_offset: float

    def __init__(
        self,
        paint: Color | str | Inherit,
        width: float = 1.0,
        *,
        cap: LineCap | str = LineCap.BUTT,
        join: LineJoin | str = LineJoin.MITER,
        miter_limit: float = 4.0,
        dash: tuple[float, ...] | list[float] = (),
        dash_offset: float = 0.0,
    ) -> None:
        with validating("Stroke"):
            p = INHERIT if paint is INHERIT else to_color(paint, "paint")
            object.__setattr__(self, "paint", p)
            object.__setattr__(self, "width", non_negative(width, "width"))
            object.__setattr__(self, "cap", member(LineCap, cap, "cap"))
            object.__setattr__(self, "join", member(LineJoin, join, "join"))
            ml = number(miter_limit, "miter_limit")
            if ml < 1.0:
                raise ValidationError(f"must be >= 1, got {ml!r}", "miter_limit")
            object.__setattr__(self, "miter_limit", ml)
            object.__setattr__(self, "dash", _dash(dash))
            object.__setattr__(self, "dash_offset", number(dash_offset, "dash_offset"))


def _dash(value: object) -> tuple[float, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValidationError(f"expected a tuple or list of numbers, got {describe(value)}", "dash")
    out = tuple(non_negative(v, f"dash[{i}]") for i, v in enumerate(value))
    if out and not any(out):
        raise ValidationError("dash lengths must not all be zero", "dash")
    return out


def to_stroke(value: object, path: str) -> Stroke | Inherit | None:
    """Stroke, or a paint (Color / color string) for a default-width stroke, None, INHERIT."""
    if isinstance(value, Stroke):
        return value
    paint = to_paint(value, path)
    if paint is None or paint is INHERIT:
        return paint
    return Stroke(paint)


@dataclass(frozen=True, slots=True, init=False)
class Style:
    """The style of one node. Keyword-only; every field defaults to "not specified".

    ``fill`` and ``stroke`` accept color strings (``"red"``, ``"#3a7"``) and
    ``"none"``; a color given as ``stroke`` becomes ``Stroke(color)``.
    """

    fill: Color | Inherit | None
    stroke: Stroke | Inherit | None
    fill_rule: FillRule | Inherit
    opacity: float
    fill_opacity: float | Inherit
    stroke_opacity: float | Inherit

    def __init__(
        self,
        *,
        fill: Color | str | Inherit | None = INHERIT,
        stroke: Stroke | Color | str | Inherit | None = INHERIT,
        fill_rule: FillRule | str | Inherit = INHERIT,
        opacity: float = 1.0,
        fill_opacity: float | Inherit = INHERIT,
        stroke_opacity: float | Inherit = INHERIT,
    ) -> None:
        with validating("Style"):
            object.__setattr__(self, "fill", to_paint(fill, "fill"))
            object.__setattr__(self, "stroke", to_stroke(stroke, "stroke"))
            rule = INHERIT if fill_rule is INHERIT else member(FillRule, fill_rule, "fill_rule")
            object.__setattr__(self, "fill_rule", rule)
            object.__setattr__(self, "opacity", unit_interval(opacity, "opacity"))
            object.__setattr__(self, "fill_opacity", _maybe_unit(fill_opacity, "fill_opacity"))
            object.__setattr__(
                self, "stroke_opacity", _maybe_unit(stroke_opacity, "stroke_opacity")
            )
