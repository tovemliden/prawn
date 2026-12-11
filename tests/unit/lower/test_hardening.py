"""Adversarial cases found in review: each one failed before its fix."""

import array
import math
from typing import Any, cast

import pytest
from lowerchecks import filled_area

import prawn as pw
from prawn.lower import DisplayListError, lower
from prawn.lower.displaylist import MAX_LAYER_DEPTH, Builder, DisplayList, FillPolygons
from prawn.lower.flatten import Subpath
from prawn.lower.resolve import StrokeGeometry, singular
from prawn.lower.stroke import stroke_subpaths

RED = pw.Color(255, 0, 0)


def doc(*children: pw.Node) -> pw.Document:
    return pw.Document(100, 100, children=children)


def red_stroke(**kw: Any) -> pw.Style:
    return pw.Style(fill=None, stroke=pw.Stroke(RED, **kw))


# --- layers deeper than the format allows ---


def test_builder_rejects_layers_deeper_than_the_format_allows() -> None:
    b = Builder(1.0, 1.0, None)
    for _ in range(MAX_LAYER_DEPTH):
        b.layer_begin(0.5)
    with pytest.raises(DisplayListError, match="deeper"):
        b.layer_begin(0.5)


def test_lower_never_returns_a_list_that_fails_validation_for_deep_layers() -> None:
    n = MAX_LAYER_DEPTH + 5
    node: pw.Node = pw.Rect(0, 0, 1, 1)
    with pw.Limits(max_depth=n + 10).use():
        for _ in range(n):
            node = pw.Group([node, pw.Rect(0, 0, 1, 1)], style=pw.Style(opacity=0.5))
        d = doc(node)
    with pytest.raises(DisplayListError, match="deeper"):
        lower(d)


# --- tiny but invertible transforms ---


def test_singular_is_scale_invariant() -> None:
    assert not singular(pw.Affine.scale(1e-300))
    assert not singular(pw.Affine.scale(1e-200, 1e-200))
    assert singular(pw.Affine(0, 0, 0, 0, 1, 2))
    assert singular(pw.Affine(1, 2, 2, 4, 0, 0))
    assert singular(pw.Affine(1e-300, 2e-300, 2e-300, 4e-300, 0, 0))
    assert not singular(pw.Affine(1, 0, 0, 1e-17, 0, 0))


def test_tiny_scale_of_huge_geometry_is_not_dropped() -> None:
    # det = 1e-600 underflows to 0, but the transform is a plain scale
    d = doc(pw.Group([pw.Rect(0, 0, 50e300, 50e300)], transform=pw.Affine.scale(1e-300)))
    ((_, _, contours),) = [it for op in lower(d).decode() for it in cast(FillPolygons, op).items()]
    assert filled_area([list(c) for c in contours]) == pytest.approx(2500, rel=1e-6)


def test_tiny_scale_inside_nested_groups() -> None:
    inner = pw.Group([pw.Circle(0, 0, 1e300)], transform=pw.Affine.scale(1e-150))
    d = doc(pw.Group([inner], transform=pw.Affine.scale(1e-150)))
    ops = lower(d, supported_ops={"FillPolygons"}).decode()
    assert len(ops) == 1


# --- non-finite geometry must not vanish silently ---


def test_stroke_overflow_raises_instead_of_vanishing() -> None:
    line = pw.Line(-1e308, 0, 1e308, 0, style=red_stroke(width=1))
    with pytest.raises(DisplayListError):
        lower(doc(line))


def test_stroke_pieces_with_overflowing_area_are_kept() -> None:
    sub = Subpath([1e200, 1e200, 2e200, 3e200], False)
    pieces = stroke_subpaths([sub], StrokeGeometry(width=1.0), 0.1)
    assert pieces  # not silently dropped; the builder rejects them later


def test_non_finite_transform_raises_early() -> None:
    big = pw.Affine.scale(1e200)
    d = doc(pw.Group([pw.Group([pw.Circle(0, 0, 1)], transform=big)], transform=big))
    with pytest.raises(DisplayListError, match="overflows"):
        lower(d)


def test_overflowing_view_box_raises() -> None:
    d = pw.Document(
        1e300, 1e300, view_box=pw.BBox(0, 0, 1e-300, 1e-300), children=[pw.Rect(0, 0, 1, 1)]
    )
    with pytest.raises(DisplayListError):
        lower(d)


# --- arguments: only prawn errors escape ---


@pytest.mark.parametrize("tol", [10**400, -(10**400)])
def test_huge_int_tolerance_is_a_validation_error(tol: int) -> None:
    with pytest.raises(pw.ValidationError):
        lower(doc(), tolerance=tol)


def test_unhashable_supported_ops_is_a_validation_error() -> None:
    with pytest.raises(pw.ValidationError):
        lower(doc(), supported_ops=cast(Any, [["FillPolygons"]]))


# --- in-memory display lists handed to native code ---


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ops", array.array("L", [2, 2]) if array.array("L").itemsize != 4 else array.array("d")),
        ("f32", array.array("d")),
        ("u32", array.array("H")),
        ("u8", array.array("H")),
        ("u8", "abc"),
        ("ops", [1, 2]),
    ],
)
def test_validate_checks_section_types(field: str, value: Any) -> None:
    dl = Builder(1.0, 1.0, None).finish()
    setattr(dl, field, value)
    with pytest.raises(DisplayListError):
        dl.validate()


def test_validate_accepts_bytes_u8() -> None:
    dl = Builder(1.0, 1.0, None).finish()
    dl.u8 = cast(bytearray, b"")
    dl.validate()
    assert isinstance(DisplayList.from_bytes(dl.to_bytes()), DisplayList)


def test_lowered_ops_are_fill_polygons_without_batches() -> None:
    ops = lower(doc(pw.Circle(5, 5, 2)), supported_ops={"FillPolygons"}).decode()
    assert all(isinstance(op, FillPolygons) for op in ops)


# --- dash patterns: the cap is per stroke and the pattern is prepared once ---


def test_dash_cap_applies_to_the_whole_stroke() -> None:
    from prawn.lower.stroke import MAX_DASHES

    # each subpath alone is under the cap, together they are over it: solid
    n = 3
    length = 0.4 * MAX_DASHES
    subs = [Subpath([0.0, 10.0 * i, length, 10.0 * i], False) for i in range(n)]
    pieces = stroke_subpaths(subs, StrokeGeometry(width=1.0, dash=(0.5, 0.5)), 0.1)
    assert len(pieces) == n  # one quad per subpath, no dashes


def test_long_pattern_on_many_subpaths_is_not_quadratic() -> None:
    import time

    k = 20_000
    dash = tuple([1.0, 1.0] * (k // 2))
    subs = [Subpath([float(i), 0.0, float(i), 0.5], False) for i in range(k)]
    t = time.perf_counter()
    pieces = stroke_subpaths(subs, StrokeGeometry(width=0.1, dash=dash, dash_offset=k - 1.5), 0.1)
    assert time.perf_counter() - t < 5.0  # was O(k * subpaths): minutes
    assert len(pieces) == k


# --- angular resolution is capped by sweep, so caps multiply linearly, not quadratically ---


@pytest.mark.parametrize("sweep", [1e-6, 1e-4, 0.5, math.pi, 2 * math.pi])
@pytest.mark.parametrize("radius", [1.0, 1e6, 1e20, 1e300])
def test_arc_segments_never_finer_than_a_capped_full_circle(radius: float, sweep: float) -> None:
    from prawn.lower.flatten import MAX_CURVE_SEGMENTS, arc_segments

    n = arc_segments(radius, sweep, 0.05)
    assert 1 <= n <= math.ceil(MAX_CURVE_SEGMENTS * sweep / (2 * math.pi)) + 1


def test_thick_stroke_of_huge_circle_is_linear_in_the_segment_cap() -> None:
    from prawn.lower.flatten import MAX_CURVE_SEGMENTS, ellipse

    tol = 0.05
    sub = ellipse(0.0, 0.0, 1e12, 1e12, tol)
    assert len(sub.xy) // 2 == MAX_CURVE_SEGMENTS  # flattening hits its cap
    pieces = stroke_subpaths([sub], StrokeGeometry(width=1e12), tol)
    # one quad and one small join per vertex; was ~100 points per join
    assert sum(len(p) // 2 for p in pieces) <= 8 * MAX_CURVE_SEGMENTS
