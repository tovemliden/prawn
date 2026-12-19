"""Filled text through glyph masks (DESIGN.md 4.6, DISPLAYLIST.md 4 "Glyphs").

A filled label whose glyphs' ink boxes are apart becomes the glyphs of a
``Glyphs`` op: each glyph an outline of the op's table at a position snapped
to 1/16 px. A backend without the op gets the same glyphs as one
``FillPolygons`` item per label (DISPLAYLIST.md 4, the fallback). Everything
else (stroked text, overlapping glyphs, huge glyphs, labels near the float
range) takes the exact route, which ``test_text.py`` checks against
``Font.text_path``.
"""

import array
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.backends.reference import ReferenceBackend
from prawn.lower import ALL_OPS, lower
from prawn.lower.displaylist import FillPolygons, Glyphs

WITHOUT_GLYPHS = ALL_OPS - {"Glyphs"}


def doc(*children: pw.Node, w: int = 200, h: int = 100) -> pw.Document:
    return pw.Document(w, h, children=children)


def ops(d: pw.Document, **kw: object) -> list[object]:
    return list(lower(d, **kw).decode())  # ty: ignore[invalid-argument-type]


def glyph_op(d: pw.Document) -> Glyphs:
    (op,) = ops(d)
    assert isinstance(op, Glyphs)
    return op


def render(d: pw.Document, **kw: object) -> bytes:
    img = pw.Image(int(d.width), int(d.height))
    dl = lower(d, **kw)  # ty: ignore[invalid-argument-type]
    ReferenceBackend().render(dl, img)
    return bytes(img.data)


def inked(op: Glyphs) -> list[int]:
    """Indices of the glyphs whose outlines have contours."""
    return [g for g in range(len(op.outline)) if op.contours[op.outline[g]]]


def test_filled_text_is_one_glyphs_op() -> None:
    op = glyph_op(doc(pw.Text(10, 50, "Hello", size=20)))
    assert len(op) == 1
    assert list(op.label_glyphs) == [5]
    assert op.colors.color(0) == bytes((0, 0, 0, 255))
    assert op.rule == "nonzero"
    assert len(inked(op)) == 5
    # "l" twice: one outline
    assert op.outline[2] == op.outline[3]


def test_a_blank_glyph_is_an_empty_mask() -> None:
    op = glyph_op(doc(pw.Text(10, 50, "a b", size=20)))
    assert list(op.label_glyphs) == [3]
    k = op.outline[1]
    assert (op.widths[k], op.heights[k], op.contours[k]) == (1, 1, 0)


def test_blank_and_empty_text_draw_nothing() -> None:
    assert ops(doc(pw.Text(10, 50, "   ", size=20))) == []
    assert ops(doc(pw.TextBatch(x=[1, 2], y=[3, 4], texts=["", " "]))) == []


def corner(op: Glyphs, g: int) -> tuple[int, int]:
    return op.x16[g], op.y16[g]


@pytest.mark.parametrize("axis", [0, 1])
def test_positions_snap_to_sixteenths_of_a_pixel(axis: int) -> None:
    def at(d: float) -> Glyphs:
        x, y = (10 + d, 50.0) if axis == 0 else (10.0, 50 + d)
        return glyph_op(doc(pw.Text(x, y, "l", size=20)))

    base = at(0.0)
    k = base.outline[0]
    for d in (0.01, -0.01, 1 / 33):  # within the same 1/16 cell: the same position
        assert corner(at(d), 0) == corner(base, 0)
        assert at(d).outline[0] == k
    for steps in (1, 5, 16, 16 * 7 + 3, -40):
        op = at(steps / 16)
        moved = corner(op, 0)[axis] - corner(base, 0)[axis]
        assert moved == steps
        assert corner(op, 0)[1 - axis] == corner(base, 0)[1 - axis]
        assert op.outline[0] == k  # same mask outline wherever it is


@given(st.floats(-50, 250), st.floats(-50, 150))
@settings(max_examples=50, deadline=None)
def test_the_snapping_moves_a_glyph_by_at_most_a_32nd(x: float, y: float) -> None:
    # The mask corner in 1/16 px is floor(16 * (origin + xlo) + 0.5) for the
    # integer xlo of the outline frame: within 1/32 px of the exact corner.
    op = glyph_op(doc(pw.Text(x, y, "l", size=20)))
    ref = glyph_op(doc(pw.Text(0, 0, "l", size=20)))
    # at the origin, 16 * xlo is the corner itself
    assert abs(op.x16[0] / 16 - (x + ref.x16[0] / 16)) <= 1 / 32
    assert abs(op.y16[0] / 16 - (y + ref.y16[0] / 16)) <= 1 / 32


def test_the_fallback_is_the_glyphs_as_one_polygon_item_per_label() -> None:
    d = doc(
        pw.TextBatch(
            x=[10.3, 80.77], y=[30.1, 70.4], texts=["Hi", "ok."], size=[14, 23], fill_colors=None
        )
    )
    (op,) = ops(d)
    assert isinstance(op, Glyphs)
    (fb,) = ops(d, supported_ops=WITHOUT_GLYPHS)
    assert isinstance(fb, FillPolygons)
    starts = op.outline_starts()
    items = list(fb.items())
    assert len(items) == 2
    g = 0
    for i, (rgba, rule, contours) in enumerate(items):
        assert rgba == op.colors.color(i)
        assert rule == op.rule
        want: list[list[float]] = []
        for j in range(g, g + op.label_glyphs[i]):
            k = op.outline[j]
            fx, fy = (op.x16[j] & 15) / 16, (op.y16[j] & 15) / 16
            gx, gy = op.x16[j] >> 4, op.y16[j] >> 4
            c, v = starts[k]
            for n in op.contour_counts[c : c + op.contours[k]]:
                xy = op.xy[2 * v : 2 * (v + n)]
                f = array.array("f", [0.0])
                pts = []
                for t in range(n):
                    f[0] = gx + (xy[2 * t] + fx)
                    pts.append(f[0])
                    f[0] = gy + (xy[2 * t + 1] + fy)
                    pts.append(f[0])
                want.append(pts)
                v += n
        g += op.label_glyphs[i]
        assert [list(c) for c in contours] == want


def test_overlapping_glyphs_take_the_exact_route() -> None:
    # "AV" kerns its glyphs' ink boxes into each other: one paint needs the union
    (op,) = ops(doc(pw.Text(10, 50, "AV", size=30)))
    assert isinstance(op, FillPolygons)
    (exact,) = ops(doc(pw.Text(10, 50, "AV", size=30)), glyph_masks=False)
    assert op == exact


def test_a_batch_mixes_routes_in_order_with_one_outline_table() -> None:
    b = pw.TextBatch(x=[10, 10, 10], y=[20, 50, 80], texts=["ab", "AV", "cd"], size=16)
    a, mid, c = ops(doc(b))
    assert isinstance(a, Glyphs)
    assert isinstance(mid, FillPolygons)
    assert isinstance(c, Glyphs)
    assert a.table == c.table
    assert list(a.label_glyphs) == [2]
    assert list(c.label_glyphs) == [2]


def test_stroked_text_takes_the_exact_route() -> None:
    style = pw.Style(fill="red", stroke=pw.Stroke("blue", 1))
    t = pw.Text(10, 50, "ab", size=20, style=style)
    names = [op.name for op in lower(doc(t))]
    assert "Glyphs" not in names
    assert lower(doc(t)) == lower(doc(t), glyph_masks=False)
    b = pw.TextBatch(x=[10], y=[50], texts=["ab"], size=20, style=style)
    assert "Glyphs" not in [op.name for op in lower(doc(b))]


def test_per_label_colors() -> None:
    fills = bytes((255, 0, 0, 255, 0, 0, 255, 200, 0, 0, 0, 0, 0, 128, 0, 255))
    b = pw.TextBatch(
        x=[10, 60, 110, 160], y=[50] * 4, texts=["ab", "cd", "ef", "gh"], fill_colors=fills
    )
    op = glyph_op(doc(b))
    # the transparent label is dropped
    assert list(op.label_glyphs) == [2, 2, 2]
    assert [op.colors.color(i) for i in range(3)] == [
        fills[0:4],
        fills[4:8],
        fills[12:16],
    ]


def test_a_shared_color_is_shared() -> None:
    b = pw.TextBatch(x=[10, 60], y=[50, 50], texts=["ab", "cd"], style=pw.Style(fill="green"))
    op = glyph_op(doc(b))
    assert op.colors.mode == 1
    assert op.colors.color(1) == bytes((0, 128, 0, 255))


def test_opacity_folds_into_one_label_and_layers_several() -> None:
    one = pw.Text(10, 50, "ab", style=pw.Style(fill="red", opacity=0.5))
    assert glyph_op(doc(one)).colors.color(0) == bytes((255, 0, 0, 128))
    two = pw.TextBatch(
        x=[10, 60], y=[50, 50], texts=["ab", "cd"], style=pw.Style(fill="red", opacity=0.5)
    )
    assert [op.name for op in lower(doc(two))] == ["LayerBegin", "Glyphs", "LayerEnd"]


def test_evenodd_is_the_ops_rule() -> None:
    t = pw.Text(10, 50, "o", size=20, style=pw.Style(fill="red", fill_rule="evenodd"))
    assert glyph_op(doc(t)).rule == "evenodd"


@pytest.mark.parametrize(
    "transform",
    [
        pw.Affine.rotate(30),
        pw.Affine.scale(2.5, 0.75),
        pw.Affine.translate(20, -10) @ pw.Affine.rotate(-75) @ pw.Affine.scale(1, 1.6),
        pw.Affine(1, 0.3, -0.4, 1, 5, 5),
    ],
)
def test_transformed_text_renders_close_to_the_exact_route(transform: pw.Affine) -> None:
    g = pw.Group(
        [pw.TextBatch(x=[20, 90], y=[40, 70], texts=["Rotate me", "y=1.5"], size=15)],
        transform=transform,
    )
    d = doc(g, w=240, h=160)
    assert any(isinstance(op, Glyphs) for op in ops(d))
    a, b = render(d), render(d, glyph_masks=False)
    diffs = [abs(p - q) for p, q in zip(a, b, strict=True)]
    # snapping moves glyphs by <= 1/32 px: per-pixel coverage moves by about that much
    assert max(diffs) <= 24
    # on average, well under one level per channel of an inked pixel
    assert sum(diffs) / (4 * max(1, sum(1 for p in b[3::4] if p))) < 1.5


def test_masks_are_reused_across_labels_and_sizes_get_their_own() -> None:
    b = pw.TextBatch(x=[10, 70, 130], y=[50] * 3, texts=["aa", "aa", "aa"], size=[12, 12, 13])
    op = glyph_op(doc(b))
    assert op.outline[0] == op.outline[1] == op.outline[2] == op.outline[3]
    assert op.outline[4] != op.outline[0]


def test_glyphs_over_the_mask_size_cap_take_the_exact_route() -> None:
    t = pw.Text(10, 300, "H", size=400)
    (op,) = ops(doc(t, w=400, h=400))
    assert isinstance(op, FillPolygons)
    assert lower(doc(t, w=400, h=400)) == lower(doc(t, w=400, h=400), glyph_masks=False)


def test_text_near_the_float_range_takes_the_exact_route() -> None:
    t = pw.Text(1e9, 50, "ab", size=12)
    d = doc(t)
    assert lower(d) == lower(d, glyph_masks=False)


def test_a_singular_transform_draws_like_the_exact_route() -> None:
    g = pw.Group([pw.Text(10, 50, "ab", size=12)], transform=pw.Affine.scale(0, 1))
    assert render(doc(g)) == render(doc(g), glyph_masks=False)


def test_the_text_budget_still_applies() -> None:
    big = pw.TextBatch(x=[0] * 20, y=[0] * 20, texts=["x" * 2000] * 20, size=1)
    with pw.Limits(max_path_segments=1000).use(), pytest.raises(pw.ValidationError):
        lower(doc(big))


def test_glyph_masks_must_be_a_bool() -> None:
    with pytest.raises(pw.ValidationError):
        lower(doc(), glyph_masks=1)  # ty: ignore[invalid-argument-type]


def test_lowering_is_deterministic() -> None:
    b = pw.TextBatch(
        x=[float(i) * 7.3 for i in range(40)],
        y=[float(i) * 2.1 for i in range(40)],
        texts=[f"v{i}" for i in range(40)],
    )
    assert lower(doc(b)).to_bytes() == lower(doc(b)).to_bytes()


@given(
    st.lists(st.text("abcdefgxyz AVTo.,0123", min_size=1, max_size=6), min_size=1, max_size=5),
    st.floats(4, 40),
    st.sampled_from(["start", "middle", "end"]),
)
@settings(max_examples=30, deadline=None)
def test_any_labels_render_close_to_the_exact_route(
    texts: list[str], size: float, anchor: str
) -> None:
    n = len(texts)
    b = pw.TextBatch(
        x=[20.0 + 37.3 * i for i in range(n)],
        y=[30.0 + 13.1 * i for i in range(n)],
        texts=texts,
        size=size,
        anchor=anchor,
    )
    d = doc(b, w=240, h=120)
    a, e = render(d), render(d, glyph_masks=False)
    f = render(d, supported_ops=WITHOUT_GLYPHS)
    assert max(abs(p - q) for p, q in zip(a, e, strict=True)) <= 32
    # the fallback differs from the op only by float32 rounding and union-vs-sum
    # (and the sum equals the union: masks of one label never overlap)
    assert max(abs(p - q) for p, q in zip(a, f, strict=True)) <= 1
    assert math.isfinite(size)
