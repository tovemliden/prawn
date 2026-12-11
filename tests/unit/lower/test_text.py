"""Lowering of Text and TextBatch through prawn.font (DESIGN.md 4.6, pipeline step 3).

The oracle: a text node lowers exactly like a ``PathShape`` holding
``Font.text_path`` of the same string with the same placement and style,
and a ``TextBatch`` like a ``Group`` of such shapes.
"""

from typing import Any

import pytest
from lowerchecks import filled_area

import prawn as pw
from prawn import font as pwfont
from prawn.lower import lower
from prawn.lower.displaylist import FillPolygons

FONT = pwfont.Font.default()


def doc(*children: pw.Node) -> pw.Document:
    return pw.Document(200, 100, children=children)


def outline(content: str, size: float, x: float, y: float, **kw: Any) -> pw.Path:
    return FONT.text_path(content, size, x, y, **kw)


def test_text_lowers_like_its_outline_path() -> None:
    text = pw.Text(10, 50, "Hello, wörld", size=20)
    expected = pw.PathShape(outline("Hello, wörld", 20, 10, 50))
    assert lower(doc(text)) == lower(doc(expected))
    (op,) = lower(doc(text)).decode()
    assert isinstance(op, FillPolygons)
    ((color, rule, contours),) = list(op.items())
    assert color == bytes((0, 0, 0, 255))
    assert rule == "nonzero"
    assert filled_area([list(c) for c in contours]) > 50


@pytest.mark.parametrize("anchor", list(pw.TextAnchor))
@pytest.mark.parametrize("baseline", list(pw.TextBaseline))
def test_text_anchor_and_baseline(anchor: pw.TextAnchor, baseline: pw.TextBaseline) -> None:
    text = pw.Text(100, 50, "Ag", size=30, anchor=anchor, baseline=baseline)
    expected = pw.PathShape(outline("Ag", 30, 100, 50, anchor=anchor, baseline=baseline))
    assert lower(doc(text)) == lower(doc(expected))


def test_text_style_transform_and_opacity() -> None:
    style = pw.Style(fill="red", stroke=pw.Stroke("blue", 0.5), opacity=0.5)
    t = pw.Affine.translate(5, 5) @ pw.Affine.rotate(10)
    text = pw.Group([pw.Text(10, 50, "fi", size=25, style=style)], transform=t)
    expected = pw.Group([pw.PathShape(outline("fi", 25, 10, 50), style=style)], transform=t)
    result = lower(doc(text))
    assert result == lower(doc(expected))
    assert [op.name for op in result] == ["LayerBegin", "FillPolygons", "LayerEnd"]


def test_text_inherits_fill_from_its_group() -> None:
    g = pw.Group([pw.Text(0, 20, "x")], style=pw.Style(fill="green"))
    (op,) = lower(doc(g)).decode()
    assert isinstance(op, FillPolygons)
    ((color, _, _),) = list(op.items())
    assert color == bytes((0, 128, 0, 255))


@pytest.mark.parametrize(
    "text", [pw.Text(1, 2, ""), pw.Text(1, 2, "abc", size=0), pw.Text(1, 2, "   ")]
)
def test_text_that_draws_nothing(text: pw.Text) -> None:
    assert lower(doc(text)).n_ops == 0


def test_unknown_font_family_raises_font_error() -> None:
    with pytest.raises(pwfont.FontError, match="no font registered"):
        lower(doc(pw.Text(1, 2, "a", font_family="No Such Font 1234")))


def test_registered_font_and_css_family_list() -> None:
    pwfont.register(FONT, "Lowering Test Font")
    a = lower(doc(pw.Text(1, 20, "a", font_family="'Lowering Test Font', serif")))
    b = lower(doc(pw.Text(1, 20, "a")))
    assert a == b


def test_missing_glyph_warns() -> None:
    with pytest.warns(pwfont.MissingGlyphWarning):
        lower(doc(pw.Text(1, 20, "a一")))


def test_text_outline_segment_limit_is_enforced() -> None:
    text = pw.Text(1, 20, "VVVV")
    with pw.Limits(max_path_segments=10).use(), pytest.raises(pw.ValidationError):
        lower(doc(text))


# --- TextBatch ---


def flat(d: pw.Document) -> list[object]:
    """Ops with FillPolygons items concatenated: a batch is one op, a group of shapes many."""
    out: list[object] = []
    for op in lower(d).decode():
        if isinstance(op, FillPolygons):
            out += [(c, r, [list(x) for x in cs]) for c, r, cs in op.items()]
        else:
            out.append(op.name)
    return out


def _as_group(batch: pw.TextBatch, labels: list[pw.Style]) -> pw.Group:
    x, y, size = batch.x.tolist(), batch.y.tolist(), batch.size.tolist()
    shapes = [
        pw.PathShape(
            outline(t, size[i], x[i], y[i], anchor=batch.anchor, baseline=batch.baseline),
            style=labels[i],
        )
        for i, t in enumerate(batch.texts)
    ]
    return pw.Group(shapes, style=pw.Style(opacity=batch.style.opacity))


def test_text_batch_shared_style() -> None:
    style = pw.Style(fill="red", opacity=0.5)
    b = pw.TextBatch(
        x=[10, 50], y=[20, 60], texts=["ab", "Ωx"], size=[12, 18], anchor="middle", style=style
    )
    label = pw.Style(fill="red")
    result = lower(doc(b))
    assert flat(doc(b)) == flat(doc(_as_group(b, [label, label])))
    assert [op.name for op in result] == ["LayerBegin", "FillPolygons", "LayerEnd"]


def test_text_batch_single_label_folds_opacity() -> None:
    b = pw.TextBatch(x=[10], y=[20], texts=["ab"], style=pw.Style(fill="red", opacity=0.5))
    (op,) = lower(doc(b)).decode()
    assert isinstance(op, FillPolygons)
    ((color, _, _),) = list(op.items())
    assert color == bytes((255, 0, 0, 128))


def test_text_batch_per_item_colors() -> None:
    fills = bytes((255, 0, 0, 255, 0, 0, 255, 200))
    strokes = bytes((0, 255, 0, 255, 0, 0, 0, 0))
    b = pw.TextBatch(
        x=[10, 50],
        y=[20, 60],
        texts=["ab", "cd"],
        baseline="central",
        style=pw.Style(stroke=pw.Stroke(pw.INHERIT, 2, join="round")),
        fill_colors=fills,
        stroke_colors=strokes,
    )
    labels = [
        pw.Style(fill=pw.Color(255, 0, 0), stroke=pw.Stroke(pw.Color(0, 255, 0), 2, join="round")),
        pw.Style(fill=pw.Color(0, 0, 255, 200), stroke=None),
    ]
    assert flat(doc(b)) == flat(doc(_as_group(b, labels)))
    assert lower(doc(b)).n_ops == 1


def test_text_batch_per_item_stroke_colors_inherit_geometry() -> None:
    strokes = bytes((0, 255, 0, 255))
    b = pw.TextBatch(x=[10], y=[20], texts=["ab"], stroke_colors=strokes, style=pw.Style(fill=None))
    parent = pw.Style(stroke=pw.Stroke("black", 3, cap="round"))
    label = pw.Style(fill=None, stroke=pw.Stroke(pw.Color(0, 255, 0), 3, cap="round"))
    got = lower(doc(pw.Group([b], style=parent)))
    assert got == lower(doc(pw.Group([_as_group(b, [label])], style=parent)))
    assert got.n_ops == 1


def test_text_batch_empty_and_blank_labels() -> None:
    b = pw.TextBatch(x=[1, 2, 3], y=0, texts=["", "  ", "a"], size=[10, 10, 0])
    assert lower(doc(b)).n_ops == 0
    assert lower(doc(pw.TextBatch(x=[], y=[], texts=[]))).n_ops == 0


def test_text_batch_unknown_family() -> None:
    b = pw.TextBatch(x=[1], y=[1], texts=["a"], font_family="nope-nope")
    with pytest.raises(pwfont.FontError):
        lower(doc(b))


def test_invisible_text_does_not_resolve_its_font() -> None:
    hidden = [
        pw.Text(1, 2, "a", font_family="nope-nope", style=pw.Style(fill=None)),
        pw.Text(1, 2, "a", font_family="nope-nope", style=pw.Style(fill_opacity=0)),
        pw.Text(1, 2, "a", font_family="nope-nope", style=pw.Style(fill="#ff000000")),
        pw.TextBatch(x=[1], y=[1], texts=["a"], font_family="nope-nope", style=pw.Style(fill=None)),
    ]
    assert lower(doc(*hidden)).n_ops == 0
    shown = pw.TextBatch(x=[1], y=[1], texts=["a"], font_family="nope-nope", fill_colors=bytes(4))
    with pytest.raises(pwfont.FontError):
        lower(doc(shown))
