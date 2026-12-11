import math
from typing import Any, cast

import pytest
from lowerchecks import contains, filled_area, shoelace

import prawn as pw
from prawn.font import FontError
from prawn.lower import ALL_OPS, DisplayListError, lower
from prawn.lower.displaylist import (
    Circles,
    FillPolygons,
    LayerBegin,
    LayerEnd,
    Lines,
    Polylines,
    Rects,
)

RED = pw.Color(255, 0, 0)
BLUE = pw.Color(0, 0, 255)
ONLY_FILL = frozenset({"FillPolygons"})


def doc(*children: pw.Node, **kw: Any) -> pw.Document:
    return pw.Document(100, 100, children=children, **kw)


def ops(d: pw.Document, **kw: Any) -> list[Any]:
    return lower(d, **kw).decode()


def fill_items(d: pw.Document, **kw: Any) -> list[tuple[bytes, str, list[list[float]]]]:
    out = []
    for op in ops(d, **kw):
        assert isinstance(op, FillPolygons), op
        out += [(c, r, [list(x) for x in cs]) for c, r, cs in op.items()]
    return out


def rgba(c: pw.Color, a: int | None = None) -> bytes:
    return bytes((c.r, c.g, c.b, c.a if a is None else a))


# --- basics ---


def test_empty_document() -> None:
    dl = lower(pw.Document(10, 20))
    assert dl.n_ops == 0
    assert (dl.width, dl.height, dl.background) == (10, 20, None)
    assert lower(pw.Document(1, 1, background="red")).background == RED


def test_rect_default_fill_is_black() -> None:
    ((color, rule, (contour,)),) = fill_items(doc(pw.Rect(10, 20, 30, 40)))
    assert color == bytes((0, 0, 0, 255))
    assert rule == "nonzero"
    assert contour == [10, 20, 40, 20, 40, 60, 10, 60]


def test_shapes_with_zero_size_draw_nothing() -> None:
    st = pw.Style(stroke=pw.Stroke("red", 2))
    for node in (
        pw.Rect(0, 0, 0, 10, style=st),
        pw.Circle(5, 5, 0, style=st),
        pw.Ellipse(5, 5, 3, 0, style=st),
        pw.Polyline([(1, 1)], style=st),
        pw.Polygon([], style=st),
        pw.PathShape(pw.Path().move_to(1, 1), style=st),
    ):
        assert ops(doc(node)) == [], node


def test_fill_rule_and_none() -> None:
    poly = pw.Polygon([(0, 0), (10, 0), (10, 10)], style=pw.Style(fill="red", fill_rule="evenodd"))
    ((color, rule, _),) = fill_items(doc(poly))
    assert (color, rule) == (rgba(RED), "evenodd")
    assert ops(doc(pw.Rect(0, 0, 5, 5, style=pw.Style(fill=None)))) == []


def test_style_inheritance() -> None:
    g = pw.Group(
        [
            pw.Rect(0, 0, 5, 5),
            pw.Rect(0, 0, 5, 5, style=pw.Style(fill=None, stroke=pw.Stroke(pw.INHERIT, 4))),
            pw.Group(
                [pw.Rect(0, 0, 5, 5, style=pw.Style(stroke=None))], style=pw.Style(fill="blue")
            ),
        ],
        style=pw.Style(fill="red", stroke=pw.Stroke("blue", 1), fill_opacity=0.5),
    )
    items = fill_items(doc(g))
    # rect 1: red fill at half alpha + blue stroke; rect 2: inherited blue paint, width 4;
    # rect 3: blue fill, no stroke
    assert [c for c, _, _ in items] == [rgba(RED, 128), rgba(BLUE), rgba(BLUE), rgba(BLUE, 128)]
    wide = items[2][2]
    xs = [v for c in wide for v in c[0::2]]
    assert min(xs) == -2


def test_stroke_none_keeps_inherited_geometry() -> None:
    g = pw.Group(
        [pw.Group([pw.Line(0, 50, 100, 50, style=pw.Style(stroke=pw.Stroke(pw.INHERIT, 6)))])],
        style=pw.Style(stroke=None),
    )
    assert ops(doc(g)) == []  # the paint is inherited: none


# --- opacity ---


def test_opacity_folds_into_single_children() -> None:
    inner = pw.Group(
        [pw.Rect(0, 0, 5, 5, style=pw.Style(fill="red", opacity=0.5))], style=pw.Style(opacity=0.5)
    )
    outer = pw.Group([inner], style=pw.Style(opacity=0.8))
    ((color, _, _),) = fill_items(doc(outer))
    assert color == rgba(RED, round(255 * 0.2))


def test_group_opacity_with_several_children_uses_a_layer() -> None:
    g = pw.Group([pw.Rect(0, 0, 5, 5), pw.Rect(2, 2, 5, 5)], style=pw.Style(opacity=0.5))
    result = ops(doc(pw.Group([g], style=pw.Style(opacity=0.5))))
    assert [op.name for op in result] == ["LayerBegin", "FillPolygons", "FillPolygons", "LayerEnd"]
    assert isinstance(result[0], LayerBegin)
    assert result[0].opacity == 0.25  # the outer single-child opacity folds into the layer
    assert all(c[3] == 255 for op in result[1:3] for c, _, _ in op.items())


def test_shape_with_fill_and_stroke_and_opacity_uses_a_layer() -> None:
    r = pw.Rect(0, 0, 5, 5, style=pw.Style(fill="red", stroke="blue", opacity=0.5))
    result = ops(doc(r))
    assert [op.name for op in result] == ["LayerBegin", "FillPolygons", "LayerEnd"]
    # fill only: folded
    r = pw.Rect(0, 0, 5, 5, style=pw.Style(fill="red", stroke=None, opacity=0.5))
    ((c, _, _),) = fill_items(doc(r))
    assert c[3] == 128


def test_invisible_things_are_skipped() -> None:
    assert (
        ops(doc(pw.Group([pw.Rect(0, 0, 5, 5), pw.Rect(0, 0, 1, 1)], style=pw.Style(opacity=0))))
        == []
    )
    assert ops(doc(pw.Rect(0, 0, 5, 5, style=pw.Style(fill_opacity=0)))) == []
    assert ops(doc(pw.Rect(0, 0, 5, 5, style=pw.Style(fill=pw.Color(1, 2, 3, 0))))) == []
    assert ops(doc(pw.Group([pw.Rect(0, 0, 5, 5)], transform=pw.Affine.scale(0, 1)))) == []


# --- transforms ---


def test_group_transforms_compose() -> None:
    g = pw.Group(
        [pw.Group([pw.Rect(0, 0, 1, 1)], transform=pw.Affine.scale(2))],
        transform=pw.Affine.translate(10, 20),
    )
    ((_, _, (c,)),) = fill_items(doc(g))
    assert c == [10, 20, 12, 20, 12, 22, 10, 22]


def test_view_box() -> None:
    d = pw.Document(200, 100, children=[pw.Rect(0, 0, 10, 10)], view_box=pw.BBox(0, 0, 10, 10))
    ((_, _, (c,)),) = fill_items(d)
    # meet: scale 10, centered horizontally
    assert c == [50, 0, 150, 0, 150, 100, 50, 100]


def test_stroke_width_under_non_uniform_scale() -> None:
    line = pw.Line(0, 10, 10, 10, style=pw.Style(stroke=pw.Stroke("red", 2)))
    g = pw.Group([line], transform=pw.Affine.scale(1, 3))
    ((_, _, cs),) = fill_items(doc(g))
    ys = [v for c in cs for v in c[1::2]]
    assert (min(ys), max(ys)) == (27, 33)
    assert sum(abs(shoelace(c)) for c in cs) == pytest.approx(60)


def test_curve_tolerance_is_in_device_space() -> None:
    circle = pw.Circle(0, 0, 1)
    small = fill_items(doc(circle))[0][2][0]
    big = fill_items(doc(pw.Group([circle], transform=pw.Affine.scale(100))))[0][2][0]
    assert len(big) > 4 * len(small)
    for i in range(0, len(big), 2):
        assert math.hypot(big[i], big[i + 1]) == pytest.approx(100, abs=1e-4)
    # polygon area within the tolerance band of the true circle
    assert math.pi * 100**2 - 2 * math.pi * 100 * 0.1 <= shoelace(big) <= math.pi * 100**2
    coarse = fill_items(doc(circle), tolerance=0.5)[0][2][0]
    assert len(coarse) <= len(small)


def test_overflowing_geometry_is_an_error() -> None:
    g = pw.Group([pw.Rect(0, 0, 1e30, 1e30)], transform=pw.Affine.scale(1e10))
    with pytest.raises(DisplayListError):
        lower(doc(g))


def test_arguments_are_validated() -> None:
    bads: list[Any] = [0, -1, math.inf, math.nan, "0.1", True]
    for bad in bads:
        with pytest.raises(pw.ValidationError, match="tolerance"):
            lower(doc(), tolerance=bad)
    with pytest.raises(pw.ValidationError, match="FillPolygons"):
        lower(doc(), supported_ops=frozenset({"Circles"}))
    with pytest.raises(pw.ValidationError, match="supported_ops"):
        lower(doc(), supported_ops=cast(Any, "FillPolygons"))
    lower(doc(), supported_ops={"FillPolygons", "Glyphs"})  # unknown names are ignored


# --- text ---


def test_text_hook_is_called(monkeypatch: pytest.MonkeyPatch) -> None:
    import prawn.lower.lowering as lowering

    seen = []

    def hook(lw, node, ctm, parent, alpha):  # type: ignore[no-untyped-def]
        seen.append((type(node).__name__, ctm, alpha))
        lw.paint_path(
            pw.Path().move_to(0, 0).line_to(4, 0).line_to(4, 4).close(),
            ctm,
            parent,
            node.style,
            alpha,
        )

    monkeypatch.setattr(lowering, "lower_text", hook)
    g = pw.Group(
        [pw.Text(10, 10, "hi", style=pw.Style(fill="red"))], transform=pw.Affine.translate(1, 2)
    )
    ((color, _, (c,)),) = fill_items(doc(g))
    assert seen == [("Text", pw.Affine.translate(1, 2), 1.0)]
    assert color == rgba(RED)
    assert c == [1, 2, 5, 2, 5, 6]


# --- batch ops ---


def test_circle_batch_native() -> None:
    b = pw.CircleBatch(
        cx=[10, 20],
        cy=[30, 40],
        r=[1, 2],
        style=pw.Style(fill="red", stroke=pw.Stroke("blue", 0.5)),
    )
    g = pw.Group(
        [b], transform=pw.Affine.translate(1, 1) @ pw.Affine.rotate(90) @ pw.Affine.scale(2)
    )
    result = ops(doc(g))
    assert [op.name for op in result] == ["Circles"]
    (c,) = result
    assert isinstance(c, Circles)
    assert list(c.cx) == pytest.approx([1 - 60, 1 - 80])
    assert list(c.cy) == pytest.approx([21, 41])
    assert list(c.r) == [2, 4]
    assert c.stroke_width == 1.0
    assert c.fill.color(1) == rgba(RED)
    assert c.stroke.color(0) == rgba(BLUE)


def test_batch_opacity_uses_a_layer_for_several_items() -> None:
    b = pw.CircleBatch(cx=[1, 2], cy=1, r=1, style=pw.Style(fill="red", opacity=0.5))
    result = ops(doc(b))
    assert [op.name for op in result] == ["LayerBegin", "Circles", "LayerEnd"]
    assert result[1].fill.color(0)[3] == 255
    one = pw.CircleBatch(cx=[1], cy=1, r=1, style=pw.Style(fill="red", opacity=0.5))
    (c,) = ops(doc(one))
    assert c.fill.color(0)[3] == 128


def test_per_item_colors_get_opacity() -> None:
    colors = bytes((255, 0, 0, 255, 0, 255, 0, 100))
    b = pw.CircleBatch(cx=[1, 2], cy=1, r=1, fill_colors=colors, style=pw.Style(fill_opacity=0.5))
    (c,) = ops(doc(b))
    assert c.fill.mode == 2
    assert bytes(c.fill.rgba) == bytes((255, 0, 0, 128, 0, 255, 0, 50))
    (fp,) = ops(doc(b), supported_ops=ONLY_FILL)
    assert [col for col, _, _ in fp.items()] == [bytes((255, 0, 0, 128)), bytes((0, 255, 0, 50))]


@pytest.mark.parametrize(
    ("node", "native"),
    [
        (pw.CircleBatch(cx=[1, 2], cy=1, r=1), "Circles"),
        (pw.LineBatch(x1=0, y1=[0, 1], x2=5, y2=5, style=pw.Style(stroke="red")), "Lines"),
        (pw.RectBatch(x=[0, 5], y=0, w=2, h=3), "Rects"),
        (
            pw.PolylineBatch(
                x=[0, 1, 2], y=[0, 1, 0], counts=[3], style=pw.Style(fill=None, stroke="red")
            ),
            "Polylines",
        ),
    ],
)
def test_capability_fallback(node: pw.Node, native: str) -> None:
    assert [op.name for op in ops(doc(node))] == [native]
    assert [op.name for op in ops(doc(node), supported_ops=ONLY_FILL)] == ["FillPolygons"]
    others = ALL_OPS - {native}
    assert [op.name for op in ops(doc(node), supported_ops=others)] == ["FillPolygons"]


def test_ineligible_batches_fall_back() -> None:
    skew = pw.Affine.skew_x(20)
    dashed = pw.Stroke("red", 1, dash=(2, 1))
    cases = [
        pw.Group([pw.CircleBatch(cx=[1], cy=1, r=1)], transform=pw.Affine.scale(1, 2)),
        pw.CircleBatch(cx=[1], cy=1, r=1, style=pw.Style(stroke=dashed)),
        pw.Group(
            [pw.LineBatch(x1=0, y1=0, x2=5, y2=5, style=pw.Style(stroke="red"))], transform=skew
        ),
        pw.LineBatch(x1=0, y1=0, x2=5, y2=5, style=pw.Style(stroke=dashed)),
        pw.Group([pw.RectBatch(x=[0], y=0, w=2, h=3)], transform=pw.Affine.rotate(30)),
        pw.RectBatch(
            x=[0], y=0, w=2, h=3, style=pw.Style(stroke=pw.Stroke("red", 1, join="round"))
        ),
        pw.RectBatch(
            x=[0], y=0, w=2, h=3, style=pw.Style(stroke=pw.Stroke("red", 1, miter_limit=1.4))
        ),
        pw.PolylineBatch(x=[0, 1, 2], y=[0, 1, 0], counts=[3]),  # filled
        pw.Group(
            [
                pw.PolylineBatch(
                    x=[0, 1], y=[0, 1], counts=[2], style=pw.Style(fill=None, stroke="red")
                )
            ],
            transform=skew,
        ),
    ]
    for node in cases:
        assert [op.name for op in ops(doc(node))] == ["FillPolygons"], node


def test_rects_native_under_axis_aligned_transforms() -> None:
    st = pw.Style(fill="red", stroke=pw.Stroke("blue", 2))
    b = pw.RectBatch(x=[1], y=2, w=3, h=4, style=st)
    g = pw.Group([b], transform=pw.Affine.rotate(90) @ pw.Affine.scale(2, 3))
    (r,) = ops(doc(g))
    assert isinstance(r, Rects)
    # (x, y) -> (-3y, 2x): corners (1, 2), (4, 6) map to (-6, 2), (-18, 8)
    assert (r.x[0], r.y[0], r.w[0], r.h[0]) == (-18, 2, 12, 6)
    assert (r.stroke_wx, r.stroke_wy) == (6, 4)


def test_lines_and_polylines_native_fields() -> None:
    st = pw.Style(stroke=pw.Stroke("red", 2, cap="round", join="bevel", miter_limit=7))
    g = pw.Group(
        [
            pw.LineBatch(x1=[0], y1=0, x2=3, y2=4, style=st),
            pw.PolylineBatch(
                x=[0, 1, 2, 5, 6],
                y=[0, 1, 0, 5, 5],
                counts=[3, 0, 2],
                style=pw.Style(fill=None, stroke=st.stroke),
            ),
        ],
        transform=pw.Affine.rotate(90) @ pw.Affine.scale(3),
    )
    li, pl = ops(doc(g))
    assert isinstance(li, Lines)
    assert (li.width, li.cap) == (6, "round")
    assert (li.ux, li.uy) == pytest.approx((0, 1))
    assert (li.x2[0], li.y2[0]) == pytest.approx((-12, 9))
    assert isinstance(pl, Polylines)
    assert list(pl.counts) == [3, 0, 2]
    assert (pl.join, pl.miter_limit, pl.width) == ("bevel", 7, 6)
    assert list(pl.xy[:6]) == pytest.approx([0, 0, -3, 3, 0, 6])


def test_layers_balance_in_lowered_output() -> None:
    g = pw.Group(
        [
            pw.Group([pw.Rect(0, 0, 1, 1), pw.Circle(1, 1, 1)], style=pw.Style(opacity=0.3)),
            pw.Rect(0, 0, 2, 2),
        ],
        style=pw.Style(opacity=0.5),
    )
    names = [op.name for op in ops(doc(g))]
    assert names == [
        "LayerBegin",
        "LayerBegin",
        "FillPolygons",
        "FillPolygons",
        "LayerEnd",
        "FillPolygons",
        "LayerEnd",
    ]
    assert isinstance(ops(doc(g))[-1], LayerEnd)


def test_stroked_rect_area_through_lower() -> None:
    r = pw.Rect(10, 10, 20, 10, style=pw.Style(fill=None, stroke=pw.Stroke("red", 2)))
    ((_, _, cs),) = fill_items(doc(r))
    assert filled_area(cs) == pytest.approx(22 * 12 - 18 * 8)
    assert contains(cs, 10, 15)
    assert not contains(cs, 20, 15)


# --- properties over arbitrary documents ---

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as hst  # noqa: E402

import strategies  # noqa: E402


@pytest.mark.filterwarnings("ignore::prawn.font.MissingGlyphWarning")
@settings(deadline=None, max_examples=40, suppress_health_check=[HealthCheck.too_slow])
@given(strategies.documents(), hst.sampled_from([ALL_OPS, ONLY_FILL]))
def test_any_document_lowers_to_a_valid_display_list(
    d: pw.Document, supported: frozenset[str]
) -> None:
    from unittest import mock

    from prawn.lower import DisplayList

    # The generated coordinates are huge (up to 1e6, scaled by up to 100 per
    # group), so use a coarse tolerance and a low dash cap to keep this fast.
    try:
        with mock.patch("prawn.lower.stroke.MAX_DASHES", 200):
            dl = lower(d, supported_ops=supported, tolerance=1e4)
    except DisplayListError as err:  # only for geometry beyond float32 range
        message = str(err)
        assert "float32" in message
        return
    except FontError as err:  # text in a family nobody registered (e.g. "serif")
        message = str(err)
        assert "no font registered" in message
        return
    assert DisplayList.from_bytes(dl.to_bytes()) == dl
    names = {op.name for op in dl.decode()}
    assert names <= supported | {"LayerBegin", "LayerEnd"}
