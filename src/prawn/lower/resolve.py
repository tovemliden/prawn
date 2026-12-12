"""Resolve: inherited style, opacity and the current transform matrix (DESIGN.md 5, step 1).

The model stores what was specified (``INHERIT`` means "not specified
here"); this module computes the values in effect, following SVG:

* ``fill``, ``fill_rule``, ``fill_opacity``, ``stroke_opacity`` and the
  stroke are inherited; the initial values are fill black, nonzero, 1, 1 and
  no stroke.
* A ``Stroke`` bundles the stroke paint with its geometry (width, caps,
  joins, dashes). ``Style(stroke=None)`` turns the paint off but keeps the
  inherited geometry, as SVG ``stroke="none"`` does; a ``Stroke`` whose paint
  is ``INHERIT`` takes the parent's paint and its own geometry.
* ``opacity`` is not inherited. Folding it into colors or emitting a layer
  is the lowering pass's job (DESIGN.md 6).
"""

import math
from dataclasses import dataclass

from prawn.color import Color
from prawn.geometry import Affine
from prawn.model.nodes import Document
from prawn.model.style import FillRule, Inherit, LineCap, LineJoin, Style

__all__ = [
    "ROOT",
    "Resolved",
    "StrokeGeometry",
    "axis_aligned",
    "document_transform",
    "finite",
    "resolve",
    "scale_alpha",
    "similarity_scale",
    "singular",
    "singular_values",
    "user_tolerance",
]


@dataclass(frozen=True, slots=True)
class StrokeGeometry:
    """The geometric stroke properties, in user units."""

    width: float = 1.0
    cap: LineCap = LineCap.BUTT
    join: LineJoin = LineJoin.MITER
    miter_limit: float = 4.0
    dash: tuple[float, ...] = ()
    dash_offset: float = 0.0


_BLACK = Color(0, 0, 0)
_DEFAULT_GEOMETRY = StrokeGeometry()


@dataclass(frozen=True, slots=True)
class Resolved:
    """Inherited style values in effect for one node."""

    fill: Color | None = _BLACK
    fill_rule: FillRule = FillRule.NONZERO
    fill_opacity: float = 1.0
    stroke_paint: Color | None = None
    stroke: StrokeGeometry = _DEFAULT_GEOMETRY
    stroke_opacity: float = 1.0


ROOT = Resolved()
"""SVG initial values: black nonzero fill, no stroke, opacities 1."""


def resolve(parent: Resolved, style: Style) -> Resolved:
    """The values in effect for a node with ``style`` under ``parent``."""
    fill = parent.fill if isinstance(style.fill, Inherit) else style.fill
    rule = parent.fill_rule if isinstance(style.fill_rule, Inherit) else style.fill_rule
    fo = parent.fill_opacity if isinstance(style.fill_opacity, Inherit) else style.fill_opacity
    so = (
        parent.stroke_opacity if isinstance(style.stroke_opacity, Inherit) else style.stroke_opacity
    )
    s = style.stroke
    if isinstance(s, Inherit):
        paint, geom = parent.stroke_paint, parent.stroke
    elif s is None:
        paint, geom = None, parent.stroke
    else:
        paint = parent.stroke_paint if isinstance(s.paint, Inherit) else s.paint
        geom = StrokeGeometry(s.width, s.cap, s.join, s.miter_limit, s.dash, s.dash_offset)
    if (
        fill is parent.fill
        and rule is parent.fill_rule
        and fo == parent.fill_opacity
        and so == parent.stroke_opacity
        and paint is parent.stroke_paint
        and geom is parent.stroke
    ):
        return parent
    return Resolved(fill, rule, fo, paint, geom, so)


def scale_alpha(alpha: int, k: float) -> int:
    """``alpha * k`` rounded half up, for k in [0, 1]."""
    if k >= 1.0:
        return alpha
    return math.floor(alpha * k + 0.5)


# --- transforms ---


def _qr(m: Affine) -> tuple[float, float]:
    """The rotation-like (Q) and reflection-like (R) parts of the linear map.

    With E = (a + d) / 2, F = (a - d) / 2, G = (b + c) / 2, H = (b - c) / 2,
    Q = hypot(E, H) and R = hypot(F, G); the singular values are Q + R and
    |Q - R|. This is numerically stable, unlike the eigenvalues of M^T M.
    """
    return (
        math.hypot((m.a + m.d) / 2.0, (m.b - m.c) / 2.0),
        math.hypot((m.a - m.d) / 2.0, (m.b + m.c) / 2.0),
    )


def singular_values(m: Affine) -> tuple[float, float]:
    """The singular values (largest first) of the linear part of ``m``."""
    q, r = _qr(m)
    return q + r, abs(q - r)


def singular(m: Affine) -> bool:
    """True if the linear part of ``m`` maps the plane onto a line or a point.

    Unlike ``m.determinant == 0``, this is scale invariant: the determinant
    of ``Affine.scale(1e-200)`` underflows to 0, yet the transform is
    invertible and what it draws can be visible. The entries are normalized
    by the largest one first, so only a determinant that is zero relative
    to the entries counts. Non-finite entries are not singular (the caller
    rejects them).
    """
    hi = max(abs(m.a), abs(m.b), abs(m.c), abs(m.d))
    if hi == 0.0:
        return True
    if not math.isfinite(hi):
        return False
    a, b, c, d = m.a / hi, m.b / hi, m.c / hi, m.d / hi
    return a * d == b * c


def finite(m: Affine) -> bool:
    """True if every entry of ``m`` is finite."""
    return all(math.isfinite(v) for v in (m.a, m.b, m.c, m.d, m.e, m.f))


def user_tolerance(m: Affine, tol: float) -> float:
    """A user-space tolerance that maps to at most ``tol`` in device space under ``m``."""
    hi, _ = singular_values(m)
    if hi == 0.0:
        return math.inf
    return tol / hi


def similarity_scale(m: Affine) -> float | None:
    """The uniform scale factor if ``m`` is a similarity (rotation, reflection, uniform scale).

    Returns None for transforms that distort circles into ellipses (relative
    anisotropy above 1e-12) and for singular ones.
    """
    q, r = _qr(m)
    hi, lo = max(q, r), min(q, r)
    if not (math.isfinite(hi) and hi > 0.0) or lo > 1e-12 * hi:
        return None
    return hi


def axis_aligned(m: Affine) -> bool:
    """True if ``m`` maps axis-aligned rectangles to axis-aligned rectangles."""
    return (m.b == 0.0 and m.c == 0.0) or (m.a == 0.0 and m.d == 0.0)


_IDENTITY = Affine()  # immutable


def document_transform(doc: Document) -> Affine:
    """The viewBox transform: user space to device pixels.

    prawn's ``Document`` has no ``preserveAspectRatio``, so the SVG default
    ``xMidYMid meet`` applies: uniform scale to fit, centered.
    """
    vb = doc.view_box
    if vb is None:
        return _IDENTITY
    s = min(doc.width / vb.width, doc.height / vb.height)
    tx = (doc.width - vb.width * s) / 2.0 - vb.x0 * s
    ty = (doc.height - vb.height * s) / 2.0 - vb.y0 * s
    return Affine(s, 0.0, 0.0, s, tx, ty)
