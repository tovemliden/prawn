"""Second-pass hardening: resource bounds, quadratic paths and untested branches.

Each test here failed (or hung) before the fix it guards. Time bounds are
generous; the point is that the work is bounded and linear, not fast.
"""

import struct
import time
import warnings
from collections.abc import Callable

import pytest
from fontbuild import (
    BUNDLED,
    FI_LIGATURE,
    GID,
    NUM_GLYPHS,
    as_otf,
    build_cid_cff,
    classdef_array,
    composite_glyph,
    cs,
    layout_table,
    ligature_subst,
    otf_with_cff,
    pair_pos_1,
    replace_tables,
    with_glyphs,
)

import prawn.font._font as font_module
from prawn.errors import ValidationError
from prawn.font import Font, FontError
from prawn.limits import Limits

A, V, F, LOWER_I = GID["A"], GID["V"], GID["f"], GID["i"]
MARK = 3  # GDEF glyph class of mark glyphs
ACUTE_COMB = 0x0301


def _elapsed(fn: Callable[[], object]) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def _gdef(classes: dict[int, int]) -> bytes:
    """A GDEF 1.0 table with only a glyph class definition."""
    lo, hi = min(classes), max(classes)
    cd = classdef_array(lo, [classes.get(g, 0) for g in range(lo, hi + 1)])
    return struct.pack(">IHHHH", 0x00010000, 12, 0, 0, 0) + cd


# --- CFF ---------------------------------------------------------------------


def _square(subr_bias_index: int | None = None) -> bytes:
    body = cs(10, 20, "rmoveto", 100, 0, "rlineto", 0, 100, "rlineto")
    if subr_bias_index is None:
        return body + cs("endchar")
    return body + cs(subr_bias_index, "callsubr", "endchar")


def test_cid_keyed_font_with_local_subrs() -> None:
    css = [cs("endchar")] * NUM_GLYPHS
    css[A] = _square(-107)
    cff = build_cid_cff(css, num_fds=1, lsubrs=[cs(-100, 0, "rlineto", "return")])
    font = Font.load(otf_with_cff(cff))
    assert font.outline_format == "cff"
    segs = font.glyph_outline(A).segments
    assert [s[0] for s in segs] == ["M", "L", "L", "L", "Z"]
    bb = font.glyph_bbox(A)
    assert bb is not None
    assert (bb.x0, bb.y0, bb.x1, bb.y1) == (10, 20, 110, 120)


def test_cid_keyed_many_font_dicts_sharing_huge_subrs_load_fast() -> None:
    # 3000 Font DICTs all point at one Private DICT whose Subrs INDEX has
    # 20000 entries: parsing every FD's Subrs eagerly is 6e7 offsets.
    css = [cs("endchar")] * NUM_GLYPHS
    css[A] = _square(-107)
    cff = build_cid_cff(css, num_fds=3000, lsubrs=[cs("return")] * 20000)
    data = otf_with_cff(cff)
    assert _elapsed(lambda: Font.load(data).glyph_outline(A)) < 3.0


def test_cff_private_dict_infinite_real_operand() -> None:
    # Subrs operand is the real number 1E999 (infinity): FontError, not OverflowError.
    css = [cs("endchar")] * NUM_GLYPHS
    css[A] = _square(-107)
    private = b"\x1e\x1b\x99\x9f" + bytes([19])
    cff = build_cid_cff(css, num_fds=1, lsubrs=[cs("return")], private=private)
    with pytest.raises(FontError, match="CFF"):
        Font.load(otf_with_cff(cff)).glyph_outline(A)


def test_cff_repeated_calls_to_a_large_subroutine_are_cheap() -> None:
    # Each call must not copy the 2 MB subroutine: 60000 calls would copy 120 GB.
    big = cs("return") + b"\x8b" * 2_000_000
    glyph = cs(0, 0, "rmoveto") + cs(-107, "callsubr") * 60_000 + cs(10, 10, "rlineto", "endchar")
    data = as_otf({A: glyph}, [], [big])
    font = Font.load(data)
    assert _elapsed(lambda: font.glyph_outline(A)) < 3.0
    assert font.glyph_bbox(A) is not None


def test_cff_index_offsets_are_checked_lazily() -> None:
    # A decreasing offset inside the local Subrs INDEX is caught when used.
    lsubrs = [cs("return"), cs("return")]
    data = bytearray(as_otf({A: _square(-107)}, [], lsubrs))
    # The Subrs INDEX is the last thing in the CFF table: count, offSize 4, 3 offsets.
    tail = cs("return") * 2
    pos = bytes(data).rindex(struct.pack(">HB", 2, 4) + struct.pack(">III", 1, 2, 3) + tail)
    data[pos + 3 : pos + 7] = struct.pack(">I", 3)  # first offset must be 1
    with pytest.raises(FontError, match="CFF"):
        Font.load(bytes(data)).glyph_outline(A)
    data[pos + 3 : pos + 7] = struct.pack(">I", 1)
    data[pos + 7 : pos + 11] = struct.pack(">I", 9)  # past the last offset
    with pytest.raises(FontError, match="CFF"):
        Font.load(bytes(data)).glyph_outline(A)


# --- GSUB / GPOS -----------------------------------------------------------------


def test_ligatures_are_linear_in_text_length() -> None:
    font = Font.default()
    small = _elapsed(lambda: font.measure("office fi " * 4000, 12))
    big = _elapsed(lambda: font.measure("office fi " * 32000, 12))
    # Linear is 8x; the old list deletion made it ~60x.
    assert big < 20 * max(small, 0.01)


def test_many_ligatures_shape_correctly() -> None:
    font = Font.default()
    glyphs = font.shape("fi" * 5000)
    assert [g.glyph_id for g in glyphs] == [FI_LIGATURE] * 5000
    assert [g.cluster for g in glyphs] == list(range(0, 10000, 2))


def _lookup_list_bomb(lookup_type: int, subtable: bytes, n_lookups: int, n_subtables: int) -> bytes:
    """A GSUB/GPOS whose feature lists ``n_lookups`` lookups that all share one
    lookup record, which lists the same subtable ``n_subtables`` times."""
    script_list = struct.pack(">H4sH", 1, b"DFLT", 8) + struct.pack(">HH", 4, 0)
    script_list += struct.pack(">HHHH", 0, 0xFFFF, 1, 0)
    tag = b"liga" if lookup_type == 4 else b"kern"
    feature_list = struct.pack(">H4sH", 1, tag, 8)
    feature_list += struct.pack(f">HH{n_lookups}H", 0, n_lookups, *range(n_lookups))
    lookup = struct.pack(">HHH", lookup_type, 0, n_subtables)
    lookup += struct.pack(f">{n_subtables}H", *([6 + 2 * n_subtables] * n_subtables))
    lookup += subtable
    lookup_list = struct.pack(f">H{n_lookups}H", n_lookups, *([2 + 2 * n_lookups] * n_lookups))
    lookup_list += lookup
    sl = 10
    fl = sl + len(script_list)
    ll = fl + len(feature_list)
    assert ll < 0x10000
    return struct.pack(">IHHH", 0x00010000, sl, fl, ll) + script_list + feature_list + lookup_list


def test_gpos_shared_lookups_and_subtables_are_bounded() -> None:
    sub = pair_pos_1({g: [(V, {"x_adv": -1}, {})] for g in range(1, 2000)}, 4, 0)
    gpos = _lookup_list_bomb(2, sub, 15000, 1000)
    font = Font.load(replace_tables(BUNDLED, GPOS=gpos))
    start = time.perf_counter()
    with pytest.raises(FontError, match="GPOS"):
        font.measure("AVAV", 12)
    assert time.perf_counter() - start < 3.0


def test_gsub_shared_lookups_and_subtables_are_bounded() -> None:
    sub = ligature_subst({F: [(FI_LIGATURE, [LOWER_I])]})
    gsub = _lookup_list_bomb(4, sub, 15000, 1000)
    font = Font.load(replace_tables(BUNDLED, GSUB=gsub))
    start = time.perf_counter()
    with pytest.raises(FontError, match="GSUB"):
        font.measure("fi", 12)
    assert time.perf_counter() - start < 3.0


def test_gsub_overlapping_ligatures_are_bounded() -> None:
    # One LigatureSet lists 10000 ligatures that all share one record with
    # 20000 components; expanding them all would be 2e8 glyph ids.
    n_ligs, n_comps = 10000, 20000
    set_head = 2 + 2 * n_ligs
    lig_set = struct.pack(f">H{n_ligs}H", n_ligs, *([set_head] * n_ligs))
    lig_set += struct.pack(f">HH{n_comps - 1}H", FI_LIGATURE, n_comps, *([LOWER_I] * (n_comps - 1)))
    cov_off = 8 + len(lig_set)
    sub = struct.pack(">HHHH", 1, cov_off, 1, 8) + lig_set + struct.pack(">HHH", 1, 1, F)
    gsub = layout_table("liga", [(4, 0, [sub])])
    font = Font.load(replace_tables(BUNDLED, GSUB=gsub))
    start = time.perf_counter()
    with pytest.raises(FontError, match="GSUB"):
        font.measure("fi" * 100, 12)
    assert time.perf_counter() - start < 3.0


def test_ligature_skips_marks_with_ignore_marks_flag() -> None:
    mark = Font.default().glyph_id(chr(ACUTE_COMB))
    gsub = layout_table("liga", [(4, 0x0008, [ligature_subst({F: [(FI_LIGATURE, [LOWER_I])]})])])
    font = Font.load(replace_tables(BUNDLED, GSUB=gsub, GDEF=_gdef({mark: MARK}), GPOS=None))
    text = "f" + chr(ACUTE_COMB) + "i"
    glyphs = font.shape(text)
    assert [g.glyph_id for g in glyphs] == [FI_LIGATURE, mark]
    assert [g.cluster for g in glyphs] == [0, 1]
    # Without the flag the mark blocks the ligature.
    gsub0 = layout_table("liga", [(4, 0, [ligature_subst({F: [(FI_LIGATURE, [LOWER_I])]})])])
    font0 = Font.load(replace_tables(BUNDLED, GSUB=gsub0, GDEF=_gdef({mark: MARK}), GPOS=None))
    assert [g.glyph_id for g in font0.shape(text)] == [F, mark, LOWER_I]


def test_kerning_skips_marks_with_ignore_marks_flag() -> None:
    mark = Font.default().glyph_id(chr(ACUTE_COMB))
    sub = pair_pos_1({A: [(V, {"x_adv": -100}, {})]}, 4, 0)
    gpos = layout_table("kern", [(2, 0x0008, [sub])])
    font = Font.load(replace_tables(BUNDLED, GPOS=gpos, GDEF=_gdef({mark: MARK}), GSUB=None))
    glyphs = font.shape("A" + chr(ACUTE_COMB) + "V")
    assert glyphs[0].x_advance == font.advance(A) - 100
    assert glyphs[1].x_advance == font.advance(mark)
    plain = font.shape("AV")
    assert plain[0].x_advance == font.advance(A) - 100


def test_long_run_of_skipped_marks_is_linear() -> None:
    mark = Font.default().glyph_id(chr(ACUTE_COMB))
    ligs = {F: [(FI_LIGATURE + k, [LOWER_I] * (k + 1)) for k in range(40)]}
    gsub = layout_table("liga", [(4, 0x0008, [ligature_subst(ligs)])])
    font = Font.load(replace_tables(BUNDLED, GSUB=gsub, GDEF=_gdef({mark: MARK}), GPOS=None))
    text = ("f" + chr(ACUTE_COMB) * 2000) * 50
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            elapsed = _elapsed(lambda: font.measure(text, 12))
        except FontError:
            elapsed = 0.0
    assert elapsed < 3.0


# --- Font.load arguments --------------------------------------------------------------


def test_load_rejects_non_limits() -> None:
    with pytest.raises(ValidationError, match="limits"):
        Font.load(BUNDLED, limits=5)  # ty: ignore[invalid-argument-type]


# --- outline sizes ----------------------------------------------------------------------

X1, X2 = 1000, 1001  # spare glyph ids turned into composites


def _heavy_font() -> Font:
    """V is 8 x X1, X1 is 8 x X2, X2 is 8 x A: 512 copies of A."""

    def eight(gid: int) -> bytes:
        return composite_glyph([(gid, 10 * k, 0, b"") for k in range(8)])

    return Font.load(with_glyphs(BUNDLED, {V: eight(X1), X1: eight(X2), X2: eight(A)}))


def test_text_path_checks_the_segment_limit_before_building() -> None:
    font = _heavy_font()
    per_glyph = len(font.glyph_outline(V).segments)
    assert per_glyph > 4_000
    # 20000 V's would be ~1e8 segments; the limit must stop it up front.
    with Limits(max_path_segments=100_000).use():
        start = time.perf_counter()
        with pytest.raises(ValidationError, match="max_path_segments"):
            font.text_path("V" * 20_000, 12)
        assert time.perf_counter() - start < 2.0
        assert len(font.text_path("V", 12).segments) == per_glyph


def test_outline_cache_is_bounded_by_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(font_module, "_CACHE_SEGMENTS", 1_000)
    font = _heavy_font()
    for gid in (A, X2, X1, V, A, GID["B"], GID["o"]):
        font.glyph_outline(gid)
        font.glyph_bbox(gid)
    cached = sum(len(o) for o in font._outline_cache.values())
    cached += sum(len(p) for p in font._path_cache.values())
    assert cached <= 1_000
    assert X1 not in font._outline_cache
    assert A in font._outline_cache
    # Uncached glyphs still work and give the same result.
    assert font.glyph_outline(X1) == font.glyph_outline(X1)
