"""Lowering of Text and TextBatch through prawn.font (DESIGN.md 4.6, pipeline step 3).

The oracle: a text node lowers exactly like a ``PathShape`` holding
``Font.text_path`` of the same string with the same placement and style,
and a ``TextBatch`` like a ``Group`` of such shapes. That holds for the exact
route (``glyph_masks=False``), which these tests use; the glyph-mask route
(``Glyphs`` ops, DISPLAYLIST.md 4) is tested in ``test_glyph_masks.py``.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from lowerchecks import filled_area

import prawn as pw
from prawn import font as pwfont
from prawn import lower as _lowering
from prawn.lower.displaylist import DisplayListError, FillPolygons

FONT = pwfont.Font.default()


def lower(d: pw.Document) -> _lowering.DisplayList:
    return _lowering.lower(d, glyph_masks=False)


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


# --- the cached glyph path (DESIGN.md 4.6, "Lowering text") ---
#
# Filled text is lowered from per-glyph plans (flattening decided once per
# glyph and size) instead of through ``text_path`` and ``flatten_path``. It
# must produce exactly the same display list: the oracle is still the
# ``text_path`` outline painted as a ``<path>``.

OTF_FONT = pwfont.Font.load(Path(__file__).parents[1] / "font" / "data" / "NotoSans-Regular.otf")
pwfont.register(OTF_FONT, "Lowering Test OTF")
FAMILIES = {"sans-serif": FONT, "Lowering Test OTF": OTF_FONT}

_CHARS = "0123456789.,-+ %$()abcdefgijkoqrsxyzAGHMOQRSVWZéüΔΩπжЖfifl一"
labels_st = st.text(alphabet=_CHARS, max_size=10)
# Round sizes put some curves exactly on a flattening boundary (the segment
# count then depends on rounding at each position); large coordinates make
# the plans' error bounds fail, so both fallbacks are exercised.
sizes_st = st.one_of(
    st.sampled_from([0.0, 0.25, 1, 5, 9, 10, 12, 16, 20, 40, 100, 400, 2500]),
    st.floats(0.01, 300),
)
positions_st = st.one_of(
    st.floats(-2000, 2000),
    st.sampled_from([0.0, -0.0, 5e-324, -5e-324, 1e9, -3e12, 2.0**52, 1e15]),
)
transforms_st = st.sampled_from(
    [
        None,
        pw.Affine.translate(0.5, -3),
        pw.Affine.translate(-0.0, -0.0),
        pw.Affine.rotate(17),
        pw.Affine.scale(1.7, 0.6),
        pw.Affine(0.3, 0.2, -0.1, 0.9, 7, 11),
        pw.Affine.scale(1e-9),
    ]
)


def _with(transform: pw.Affine | None, node: pw.Node) -> pw.Node:
    return node if transform is None else pw.Group([node], transform=transform)


def _visible_outlines(
    family: str, texts: list[str], sizes: list[float], xs: list[float], ys: list[float], **kw: Any
) -> list[tuple[int, pw.Path]]:
    font = FAMILIES[family]
    out = []
    for i, t in enumerate(texts):
        if t and sizes[i] != 0.0:
            p = font.text_path(t, sizes[i], xs[i], ys[i], **kw)
            if len(p):
                out.append((i, p))
    return out


@pytest.mark.filterwarnings("ignore::prawn.font.MissingGlyphWarning")
@settings(max_examples=150, deadline=None)
@given(
    family=st.sampled_from(sorted(FAMILIES)),
    content=labels_st,
    size=sizes_st,
    x=positions_st,
    y=positions_st,
    anchor=st.sampled_from(list(pw.TextAnchor)),
    baseline=st.sampled_from(list(pw.TextBaseline)),
    transform=transforms_st,
    opacity=st.sampled_from([1.0, 0.5, 0.001]),
    rule=st.sampled_from(["nonzero", "evenodd"]),
)
def test_text_is_byte_identical_to_its_outline_path(
    family: str,
    content: str,
    size: float,
    x: float,
    y: float,
    anchor: pw.TextAnchor,
    baseline: pw.TextBaseline,
    transform: pw.Affine | None,
    opacity: float,
    rule: str,
) -> None:
    style = pw.Style(fill="teal", fill_rule=rule, opacity=opacity)
    text = pw.Text(
        x, y, content, size=size, anchor=anchor, baseline=baseline, font_family=family, style=style
    )
    try:
        path = FAMILIES[family].text_path(content, size, x, y, anchor=anchor, baseline=baseline)
    except pw.ValidationError:  # outlines leave the finite range: lowering must fail alike
        with pytest.raises(pw.ValidationError):
            lower(doc(_with(transform, text)))
        return
    shape = pw.PathShape(path, style=style)
    try:
        expected = lower(doc(_with(transform, shape)))
    except DisplayListError:
        with pytest.raises(DisplayListError):
            lower(doc(_with(transform, text)))
        return
    if not content or size == 0.0:
        expected = lower(doc())
    assert lower(doc(_with(transform, text))).to_bytes() == expected.to_bytes()


@pytest.mark.filterwarnings("ignore::prawn.font.MissingGlyphWarning")
@settings(max_examples=100, deadline=None)
@given(
    family=st.sampled_from(sorted(FAMILIES)),
    data=st.lists(st.tuples(labels_st, sizes_st, positions_st, positions_st), max_size=8),
    anchor=st.sampled_from(list(pw.TextAnchor)),
    baseline=st.sampled_from(list(pw.TextBaseline)),
    transform=transforms_st,
    opacity=st.sampled_from([1.0, 0.5]),
    per_item=st.booleans(),
    rng=st.randoms(use_true_random=False),
)
def test_text_batch_is_identical_to_a_group_of_outline_paths(
    family: str,
    data: list[tuple[str, float, float, float]],
    anchor: pw.TextAnchor,
    baseline: pw.TextBaseline,
    transform: pw.Affine | None,
    opacity: float,
    per_item: bool,
    rng: Any,
) -> None:
    texts = [d[0] for d in data]
    sizes = [d[1] for d in data]
    xs = [d[2] for d in data]
    ys = [d[3] for d in data]
    fills = bytes(rng.choice([0, 128, 255]) for _ in range(4 * len(data))) if per_item else None
    style = pw.Style(fill=pw.INHERIT if per_item else "purple", opacity=opacity)
    b = pw.TextBatch(
        x=xs,
        y=ys,
        texts=texts,
        size=sizes,
        anchor=anchor,
        baseline=baseline,
        font_family=family,
        style=style,
        fill_colors=fills,
    )
    try:
        drawn = _visible_outlines(family, texts, sizes, xs, ys, anchor=anchor, baseline=baseline)
    except pw.ValidationError:
        with pytest.raises(pw.ValidationError):
            lower(doc(_with(transform, b)))
        return
    shapes = [
        pw.PathShape(
            path,
            style=pw.Style(fill=pw.Color(*fills[4 * i : 4 * i + 4]) if fills else "purple"),
        )
        for i, path in drawn
    ]
    group = pw.Group(shapes, style=pw.Style(opacity=opacity))
    try:
        expected = flat(doc(_with(transform, group)))
    except DisplayListError:
        with pytest.raises(DisplayListError):
            lower(doc(_with(transform, b)))
        return
    assert flat(doc(_with(transform, b))) == expected


def test_filled_labels_do_not_build_outline_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = [f"{v:.1f}" for v in range(300)]
    b = pw.TextBatch(x=list(range(300)), y=50, texts=labels, size=9)
    expected = lower(doc(b))

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("filled text must not go through text_path")

    monkeypatch.setattr(pwfont.Font, "text_path", fail)
    assert lower(doc(b)) == expected
    assert lower(doc(pw.Text(3, 40, "12.5", size=9))).n_ops == 1


def test_missing_glyph_warns_for_every_label_and_call() -> None:
    b = pw.TextBatch(x=[1, 2], y=[20, 30], texts=["a一", "b一"])
    for _ in range(2):
        with pytest.warns(pwfont.MissingGlyphWarning) as rec:
            lower(doc(b))
        assert len(rec) == 2


def test_text_batch_segment_limit_and_budget_are_enforced() -> None:
    b = pw.TextBatch(x=[1, 2], y=[20, 30], texts=["ab", "VVVV"])
    with pw.Limits(max_path_segments=10).use(), pytest.raises(pw.ValidationError, match="text"):
        lower(doc(b))
    big = pw.TextBatch(x=[1, 2], y=[20, 30], texts=["Sos", "Sos"], size=1e6)
    with pw.Limits(max_lowered_vertices=10_000).use(), pytest.raises(DisplayListError):
        lower(doc(big))


def test_concurrent_lowering_of_text_is_deterministic() -> None:
    labels = [f"{(37 * v) % 1000 / 10:.1f}" for v in range(400)]
    b = pw.TextBatch(
        x=[v * 2.5 for v in range(400)], y=60, texts=labels, size=[9, 10, 12, 20] * 100
    )
    d = doc(b)
    fresh = pwfont.Font.load(Path(__file__).parents[1] / "font" / "data" / "NotoSans-Regular.otf")
    pwfont.register(fresh, "Lowering Test Fresh OTF")
    d2 = doc(dataclass_replace_family(b, "Lowering Test Fresh OTF"))
    barrier = threading.Barrier(8)

    def job(k: int) -> bytes:
        barrier.wait()
        return lower(d if k % 2 else d2).to_bytes()

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(job, range(8)))
    assert len({r for k, r in enumerate(results) if k % 2}) == 1
    assert len({r for k, r in enumerate(results) if not k % 2}) == 1


def dataclass_replace_family(b: pw.TextBatch, family: str) -> pw.TextBatch:
    return pw.TextBatch(x=b.x, y=b.y, texts=b.texts, size=b.size, font_family=family, style=b.style)
