"""Geometry value types: Point, BBox and Affine. All coordinates are float64."""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Self

from prawn._validate import number, validating
from prawn.errors import ValidationError

__all__ = ["Affine", "BBox", "Point"]


@dataclass(frozen=True, slots=True)
class Point:
    """A 2D point with finite float coordinates. Unpacks as ``x, y = p``."""

    x: float
    y: float

    def __post_init__(self) -> None:
        with validating("Point"):
            object.__setattr__(self, "x", number(self.x, "x"))
            object.__setattr__(self, "y", number(self.y, "y"))

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y


@dataclass(frozen=True, slots=True)
class BBox:
    """An axis-aligned box from (x0, y0) to (x1, y1), with x0 <= x1 and y0 <= y1."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        with validating("BBox"):
            for name in ("x0", "y0", "x1", "y1"):
                object.__setattr__(self, name, number(getattr(self, name), name))
            if self.x1 < self.x0:
                raise ValidationError(f"must be >= x0 ({self.x0!r}), got {self.x1!r}", "x1")
            if self.y1 < self.y0:
                raise ValidationError(f"must be >= y0 ({self.y0!r}), got {self.y1!r}", "y1")

    @property
    def width(self) -> float:
        """x1 - x0."""
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        """y1 - y0."""
        return self.y1 - self.y0

    @classmethod
    def from_points(cls, points: Iterable[Point | tuple[float, float]]) -> Self:
        """The smallest box containing all points. Raises on an empty iterable."""
        xs: list[float] = []
        ys: list[float] = []
        for x, y in points:
            xs.append(x)
            ys.append(y)
        if not xs:
            raise ValidationError("needs at least one point", "BBox")
        return cls(min(xs), min(ys), max(xs), max(ys))

    def union(self, other: BBox) -> BBox:
        """The smallest box containing both boxes."""
        return BBox(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )


def _cos_sin(degrees: float) -> tuple[float, float]:
    """cos and sin of an angle in degrees, exact at multiples of 90."""
    d = number(degrees, "degrees") % 360.0
    exact = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}
    if d in exact:
        return exact[d]
    rad = math.radians(d)
    return math.cos(rad), math.sin(rad)


def _tan(degrees: float) -> float:
    d = number(degrees, "degrees") % 180.0
    if d == 90.0:
        raise ValidationError(
            f"skew angle must not be an odd multiple of 90, got {degrees!r}", "degrees"
        )
    if d == 0.0:
        return 0.0
    return math.tan(math.radians(d))


@dataclass(frozen=True, slots=True)
class Affine:
    """A 2x3 affine matrix, as in SVG ``matrix(a b c d e f)``.

    It maps ``(x, y)`` to ``(a*x + c*y + e, b*x + d*y + f)``.

    Composition: ``A @ B`` is the matrix product, which applies ``B`` first
    and then ``A``. This is the order of SVG transform lists:
    ``transform="translate(100,0) rotate(30)"`` equals
    ``Affine.translate(100, 0) @ Affine.rotate(30)``.

    Angles are in degrees. With SVG's y-down axis, positive angles rotate
    clockwise on screen (from +x towards +y).
    """

    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    def __post_init__(self) -> None:
        with validating("Affine"):
            for name in ("a", "b", "c", "d", "e", "f"):
                object.__setattr__(self, name, number(getattr(self, name), name))

    # --- constructors ---

    @classmethod
    def identity(cls) -> Self:
        """The transform that changes nothing."""
        return cls()

    @classmethod
    def translate(cls, tx: float, ty: float = 0.0) -> Self:
        """Translation by (tx, ty)."""
        return cls(1.0, 0.0, 0.0, 1.0, tx, ty)

    @classmethod
    def scale(cls, sx: float, sy: float | None = None) -> Self:
        """Scaling by sx horizontally and sy (default: sx) vertically, about the origin."""
        return cls(sx, 0.0, 0.0, sx if sy is None else sy, 0.0, 0.0)

    @classmethod
    def rotate(cls, degrees: float, center: Point | tuple[float, float] | None = None) -> Self:
        """Rotation by ``degrees``, about the origin or about ``center``."""
        with validating("Affine.rotate"):
            cos, sin = _cos_sin(degrees)
        if center is None:
            return cls(cos, sin, -sin, cos, 0.0, 0.0)
        cx, cy = Point(*center)
        # translate(cx, cy) @ rotate @ translate(-cx, -cy)
        return cls(cos, sin, -sin, cos, cx - cos * cx + sin * cy, cy - sin * cx - cos * cy)

    @classmethod
    def skew_x(cls, degrees: float) -> Self:
        """SVG ``skewX``: x += tan(degrees) * y."""
        with validating("Affine.skew_x"):
            return cls(1.0, 0.0, _tan(degrees), 1.0, 0.0, 0.0)

    @classmethod
    def skew_y(cls, degrees: float) -> Self:
        """SVG ``skewY``: y += tan(degrees) * x."""
        with validating("Affine.skew_y"):
            return cls(1.0, _tan(degrees), 0.0, 1.0, 0.0, 0.0)

    # --- operations ---

    def __matmul__(self, other: Affine) -> Affine:
        if not isinstance(other, Affine):
            return NotImplemented
        a, b, c, d, e, f = self.a, self.b, self.c, self.d, self.e, self.f
        return Affine(
            a * other.a + c * other.b,
            b * other.a + d * other.b,
            a * other.c + c * other.d,
            b * other.c + d * other.d,
            a * other.e + c * other.f + e,
            b * other.e + d * other.f + f,
        )

    def apply(self, x: float, y: float) -> Point:
        """Transform the point (x, y)."""
        return Point(self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f)

    def apply_point(self, p: Point) -> Point:
        """Transform the point ``p``."""
        return self.apply(p.x, p.y)

    @property
    def determinant(self) -> float:
        """a d - b c: the factor by which the transform scales areas (negative if it mirrors)."""
        return self.a * self.d - self.b * self.c

    @property
    def is_identity(self) -> bool:
        """Whether this is exactly the identity."""
        return (self.a, self.b, self.c, self.d, self.e, self.f) == (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

    def inverse(self) -> Affine:
        """The inverse transform. Raises ``ValidationError`` if it is singular or overflows."""
        det = self.determinant
        if det == 0.0 or not math.isfinite(1.0 / det):
            raise ValidationError(f"matrix is not invertible (determinant {det!r})", "Affine")
        a, b, c, d, e, f = self.a, self.b, self.c, self.d, self.e, self.f
        return Affine(
            d / det,
            -b / det,
            -c / det,
            a / det,
            (c * f - d * e) / det,
            (b * e - a * f) / det,
        )

    def __iter__(self) -> Iterator[float]:
        """Yields a, b, c, d, e, f."""
        yield from (self.a, self.b, self.c, self.d, self.e, self.f)
