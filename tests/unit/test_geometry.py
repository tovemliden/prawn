import math

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import strategies as ps
from prawn import Affine, BBox, Point, ValidationError


def close(p: Point, q: Point, tol: float = 1e-9) -> bool:
    scale = max(1.0, abs(p.x), abs(p.y), abs(q.x), abs(q.y))
    return abs(p.x - q.x) <= tol * scale and abs(p.y - q.y) <= tol * scale


# --- Point ---


def test_point() -> None:
    p = Point(1, 2)
    assert (p.x, p.y) == (1.0, 2.0)
    assert isinstance(p.x, float)
    x, y = p
    assert (x, y) == (1.0, 2.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "1", None])
def test_point_rejects(bad: object) -> None:
    with pytest.raises(ValidationError) as info:
        Point(bad, 0)  # type: ignore
    assert info.value.path == "Point.x"


# --- Affine ---


def test_identity() -> None:
    i = Affine.identity()
    assert i == Affine()
    assert i.is_identity
    assert tuple(i) == (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    assert i.determinant == 1.0


def test_translate_scale() -> None:
    assert Affine.translate(3, 4).apply(1, 1) == Point(4, 5)
    assert Affine.translate(3).apply(0, 0) == Point(3, 0)
    assert Affine.scale(2, 3).apply(1, 1) == Point(2, 3)
    assert Affine.scale(2).apply(1, 1) == Point(2, 2)


def test_rotate_y_down_clockwise() -> None:
    # SVG: positive angles rotate from +x towards +y (clockwise on screen).
    assert Affine.rotate(90).apply(1, 0) == Point(0, 1)
    assert Affine.rotate(180).apply(1, 0) == Point(-1, 0)
    assert Affine.rotate(-90).apply(1, 0) == Point(0, -1)
    assert Affine.rotate(360) == Affine.identity()


def test_rotate_about_center() -> None:
    r = Affine.rotate(90, center=(10, 10))
    assert r.apply(11, 10) == Point(10, 11)
    assert r.apply(10, 10) == Point(10, 10)
    assert r == Affine.translate(10, 10) @ Affine.rotate(90) @ Affine.translate(-10, -10)


def test_skew() -> None:
    assert close(Affine.skew_x(45).apply(0, 1), Point(1, 1))
    assert close(Affine.skew_y(45).apply(1, 0), Point(1, 1))
    with pytest.raises(ValidationError):
        Affine.skew_x(90)
    with pytest.raises(ValidationError):
        Affine.skew_y(-270)


def test_composition_order_matches_svg_transform_lists() -> None:
    # transform="translate(100,0) rotate(90)" rotates first, then translates.
    m = Affine.translate(100, 0) @ Affine.rotate(90)
    assert m.apply(1, 0) == Point(100, 1)


def test_apply_point() -> None:
    assert Affine.translate(1, 2).apply_point(Point(1, 1)) == Point(2, 3)


def test_matrix_semantics() -> None:
    # SVG matrix(a b c d e f): x' = a x + c y + e, y' = b x + d y + f
    m = Affine(1, 2, 3, 4, 5, 6)
    assert m.apply(1, 1) == Point(1 + 3 + 5, 2 + 4 + 6)
    assert m.determinant == 1 * 4 - 2 * 3


def test_inverse() -> None:
    m = Affine(2, 0, 0, 4, 1, 1)
    assert m.inverse() @ m == Affine.identity()
    with pytest.raises(ValidationError, match="invertible"):
        Affine(1, 2, 2, 4, 0, 0).inverse()


@pytest.mark.parametrize("field", ["a", "b", "c", "d", "e", "f"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, True, "x"])
def test_affine_rejects(field: str, bad: object) -> None:
    kwargs: dict[str, object] = dict(zip("abcdef", (1, 0, 0, 1, 0, 0), strict=True))
    kwargs[field] = bad
    with pytest.raises(ValidationError) as info:
        Affine(**kwargs)  # type: ignore
    assert info.value.path == f"Affine.{field}"


def test_affine_overflow_rejected() -> None:
    big = Affine.scale(1e200)
    with pytest.raises(ValidationError):
        big @ big


def test_rotate_rejects_non_finite() -> None:
    with pytest.raises(ValidationError):
        Affine.rotate(math.nan)


@given(ps.affines(), ps.affines(), ps.affines())
def test_associative(a: Affine, b: Affine, c: Affine) -> None:
    p = Point(1.5, -2.5)
    assert close(((a @ b) @ c).apply_point(p), (a @ (b @ c)).apply_point(p), 1e-6)


@given(ps.affines(), ps.affines(), ps.points())
def test_composition_applies_right_first(a: Affine, b: Affine, p: Point) -> None:
    assert close((a @ b).apply_point(p), a.apply_point(b.apply_point(p)), 1e-6)


@given(ps.affines(), ps.points())
def test_inverse_round_trip(m: Affine, p: Point) -> None:
    assume(abs(m.determinant) > 1e-3)
    assert close(m.inverse().apply_point(m.apply_point(p)), p, 1e-6)


@given(st.floats(-720, 720), ps.points())
def test_rotation_preserves_length(deg: float, p: Point) -> None:
    q = Affine.rotate(deg).apply_point(p)
    assert math.isclose(math.hypot(*q), math.hypot(*p), rel_tol=1e-9, abs_tol=1e-9)


# --- BBox ---


def test_bbox() -> None:
    b = BBox(0, 1, 10, 21)
    assert (b.width, b.height) == (10.0, 20.0)
    assert BBox.from_points([Point(1, 5), (3, -1)]) == BBox(1, -1, 3, 5)
    assert b.union(BBox(-5, 0, 1, 1)) == BBox(-5, 0, 10, 21)


def test_bbox_rejects() -> None:
    with pytest.raises(ValidationError) as info:
        BBox(1, 0, 0, 0)
    assert info.value.path == "BBox.x1"
    with pytest.raises(ValidationError) as info:
        BBox(0, 0, 1, math.nan)
    assert info.value.path == "BBox.y1"
    with pytest.raises(ValidationError):
        BBox.from_points([])
