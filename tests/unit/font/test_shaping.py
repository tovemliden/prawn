"""Shaping: cmap, kerning (GPOS / kern) and standard ligatures (GSUB)."""

import math
import warnings

import pytest
from fontbuild import (
    BUNDLED,
    FFI_LIGATURE,
    FI_LIGATURE,
    GID,
    classdef_array,
    classdef_ranges,
    extension,
    kern_table,
    layout_table,
    ligature_subst,
    pair_pos_1,
    pair_pos_2,
    replace_tables,
)
from hypothesis import given
from hypothesis import strategies as st

import prawn as pw
from prawn.font import Font, MissingGlyphWarning, ShapedGlyph, TextMetrics

A, V, T, LOWER_O = GID["A"], GID["V"], GID["T"], GID["o"]


@pytest.fixture(scope="module")
def font() -> Font:
    return Font.default()


def ids(glyphs: tuple[ShapedGlyph, ...]) -> list[int]:
    return [g.glyph_id for g in glyphs]


def total(glyphs: tuple[ShapedGlyph, ...]) -> float:
    return sum(g.x_advance for g in glyphs)


# --- basic mapping -------------------------------------------------------------


def test_shape_maps_characters(font: Font) -> None:
    out = font.shape("Aж Ω")
    assert ids(out) == [A, GID["ж"], GID[" "], GID["Ω"]]
    assert [g.cluster for g in out] == [0, 1, 2, 3]
    assert [g.x_advance for g in out] == [639, 759, 260, 717]
    assert all(g.x_offset == 0 and g.y_offset == 0 for g in out)


def test_shape_empty(font: Font) -> None:
    assert font.shape("") == ()


def test_shape_size_scales(font: Font) -> None:
    out = font.shape("A", size=10)
    assert out[0].x_advance == pytest.approx(6.39)


def test_shape_rejects_bad_input(font: Font) -> None:
    with pytest.raises(pw.ValidationError):
        font.shape(b"A")  # type: ignore
    with pytest.raises(pw.ValidationError):
        font.shape("A", size=-1)
    with pytest.raises(pw.ValidationError):
        font.shape("A", size=math.nan)


def test_shape_respects_text_length_limit(font: Font) -> None:
    with pw.Limits(max_text_length=3).use(), pytest.raises(pw.ValidationError):
        font.shape("ABCD")


# --- missing glyphs ------------------------------------------------------------


def test_missing_glyph_is_notdef_and_warns(font: Font) -> None:
    with pytest.warns(MissingGlyphWarning, match=r"U\+4E2D") as rec:
        out = font.shape("A中V")
    assert ids(out)[1] == 0
    assert out[1].x_advance == font.advance(0)
    assert len(rec) == 1
    assert issubclass(MissingGlyphWarning, UserWarning)


def test_missing_glyph_warning_lists_each_char_once(font: Font) -> None:
    with pytest.warns(MissingGlyphWarning) as rec:
        font.measure("中中文", 12)
    assert len(rec) == 1
    msg = str(rec[0].message)
    assert msg.count("U+4E2D") == 1
    assert "U+6587" in msg


def test_no_warning_when_all_glyphs_present(font: Font) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        font.shape("Hello, Wörld! Δt = 3.2 ms; Привет")


# --- kerning -------------------------------------------------------------------


def test_av_is_kerned(font: Font) -> None:
    kerned = font.shape("AV")
    plain = font.shape("AV", kerning=False)
    assert total(kerned) < total(plain)
    assert total(plain) - total(kerned) == pytest.approx(40)
    assert kerned[0].x_advance == 639 - 40


GREEK_ALPHA_UPSILON = "\u0391\u03a5"


@pytest.mark.parametrize(
    ("pair", "value"), [("To", -70), ("ГА", -70), (GREEK_ALPHA_UPSILON, -60), ("LT", -20)]
)
def test_known_kerning_pairs(font: Font, pair: str, value: int) -> None:
    kerned = font.shape(pair)
    plain = font.shape(pair, kerning=False)
    assert total(kerned) - total(plain) == pytest.approx(value)


def test_measure_reflects_kerning(font: Font) -> None:
    assert font.measure("AV", 1000).width == pytest.approx(639 + 600 - 40)


# --- ligatures -----------------------------------------------------------------


def test_fi_ligature(font: Font) -> None:
    out = font.shape("fi")
    assert ids(out) == [FI_LIGATURE]
    assert out[0].cluster == 0
    assert out[0].x_advance == font.advance(FI_LIGATURE)


def test_ffi_ligature_preferred(font: Font) -> None:
    out = font.shape("office")
    assert ids(out) == [LOWER_O, FFI_LIGATURE, font.glyph_id("c"), font.glyph_id("e")]
    assert [g.cluster for g in out] == [0, 1, 4, 5]


def test_ligatures_can_be_disabled(font: Font) -> None:
    assert ids(font.shape("fi", ligatures=False)) == [GID["f"], GID["i"]]


# --- measure -------------------------------------------------------------------


def test_measure_is_sum_of_advances(font: Font) -> None:
    text = "Δt = 3.2 ms, Wörld, Привет"
    m = font.measure(text, 14)
    assert isinstance(m, TextMetrics)
    assert m.width == pytest.approx(total(font.shape(text, size=14)))
    assert m.ascent == pytest.approx(1069 * 14 / 1000)
    assert m.descent == pytest.approx(293 * 14 / 1000)


@given(st.text(alphabet="AVTaofilΔΩжЯé .,-0123456789", max_size=30), st.floats(0.5, 200))
def test_measure_consistent_with_shape(text: str, size: float) -> None:
    font = Font.default()
    m = font.measure(text, size)
    assert m.width == pytest.approx(total(font.shape(text, size=size)), abs=1e-9)
    assert m.width == pytest.approx(total(font.shape(text)) * size / 1000, rel=1e-12, abs=1e-9)


def test_measure_bbox(font: Font) -> None:
    m = font.measure("A", 1000)
    # y-down user space, baseline at y = 0: A spans 0..717 above the baseline.
    assert m.bbox == pw.BBox(0, -717, 638, 0)
    assert font.measure(" ", 10).bbox is None
    assert font.measure("", 10) == TextMetrics(0.0, m.ascent / 100, m.descent / 100, None)


def test_measure_bbox_includes_kerning_and_descenders(font: Font) -> None:
    m = font.measure("Ap", 1000)
    p = font.glyph_bbox(font.glyph_id("p"))
    assert p is not None
    assert m.bbox is not None
    assert m.bbox.y1 == pytest.approx(-p.y0)
    assert m.bbox.x1 == pytest.approx(639 + p.x1)


# --- synthetic layout tables ------------------------------------------------------


def _font(**tables: bytes | None) -> Font:
    return Font.load(replace_tables(BUNDLED, **tables))


def test_gpos_pair_format1_both_values() -> None:
    sub = pair_pos_1({A: [(V, {"x_adv": -100}, {"x_place": 7, "y_place": 3, "x_adv": 11})]}, 4, 7)
    f = _font(GPOS=layout_table("kern", [(2, 0, [sub])]))
    a, v = f.shape("AV")
    assert a.x_advance == 639 - 100
    assert (v.x_offset, v.y_offset, v.x_advance) == (7, 3, 600 + 11)


def test_gpos_pair_format1_second_glyph_not_matched() -> None:
    sub = pair_pos_1({A: [(V, {"x_adv": -100}, {})]}, 4, 0)
    f = _font(GPOS=layout_table("kern", [(2, 0, [sub])]))
    assert total(f.shape("AT")) == 639 + font_advance(T)


def font_advance(gid: int) -> int:
    return Font.default().advance(gid)


def test_gpos_pair_format2_classes() -> None:
    class1 = classdef_array(A, [1])  # A is class 1; other covered glyphs class 0
    class2 = classdef_ranges([(V, V, 1), (T, T, 2)])
    matrix = [
        [({}, {}), ({}, {}), ({}, {})],
        [({}, {}), ({"x_adv": -50}, {}), ({"x_adv": -30}, {})],
    ]
    sub = pair_pos_2([A, V], class1, class2, matrix, 4, 0)
    f = _font(GPOS=layout_table("kern", [(2, 0, [sub])]))
    assert f.shape("AV")[0].x_advance == 639 - 50
    assert f.shape("AT")[0].x_advance == 639 - 30
    assert f.shape("VA")[0].x_advance == 600  # V is class 0 in class1: zero row


def test_gpos_extension_lookup() -> None:
    sub = pair_pos_1({A: [(V, {"x_adv": -123}, {})]}, 4, 0)
    f = _font(GPOS=layout_table("kern", [(9, 0, [extension(2, sub)])]))
    assert f.shape("AV")[0].x_advance == 639 - 123


def test_gpos_only_kern_feature_applies() -> None:
    sub = pair_pos_1({A: [(V, {"x_adv": -123}, {})]}, 4, 0)
    f = _font(GPOS=layout_table("mark", [(2, 0, [sub])]))
    assert f.shape("AV")[0].x_advance == 639


def test_gpos_script_selection() -> None:
    sub = pair_pos_1({A: [(V, {"x_adv": -5}, {})]}, 4, 0)
    f = _font(GPOS=layout_table("kern", [(2, 0, [sub])], scripts=("arab",)))
    assert f.shape("AV")[0].x_advance == 639  # no DFLT/latn: nothing applies


def test_kern_table_used_without_gpos() -> None:
    f = _font(GPOS=None, kern=kern_table({(A, V): -77, (T, LOWER_O): -12}))
    assert f.shape("AV")[0].x_advance == 639 - 77
    assert f.shape("To")[0].x_advance == font_advance(T) - 12
    assert f.shape("VA")[0].x_advance == 600


def test_kern_table_cross_stream_ignored() -> None:
    f = _font(GPOS=None, kern=kern_table({(A, V): -77}, coverage_word=0x0005))
    assert f.shape("AV")[0].x_advance == 639


def test_no_kerning_tables() -> None:
    f = _font(GPOS=None)
    assert total(f.shape("AV")) == 639 + 600


def test_gsub_ligature_extension() -> None:
    sub = ligature_subst({A: [(T, [V, V]), (LOWER_O, [V])]})
    f = _font(GSUB=layout_table("liga", [(7, 0, [extension(4, sub)])]), GPOS=None)
    assert ids(f.shape("AVV")) == [T]
    assert ids(f.shape("AVA")) == [LOWER_O, A]
    assert ids(f.shape("AA")) == [A, A]


def test_gsub_only_liga_feature() -> None:
    sub = ligature_subst({A: [(LOWER_O, [V])]})
    f = _font(GSUB=layout_table("dlig", [(4, 0, [sub])]), GPOS=None)
    assert ids(f.shape("AV")) == [A, V]
