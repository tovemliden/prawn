"""Hostile fonts: malformed input raises FontError, never anything else.

Every case is built by mutating the bundled font (or the bundled font
turned into a CFF font). Fonts are untrusted input (DESIGN.md 4.6, 10): no
IndexError, struct.error, RecursionError, MemoryError or hang may escape.
"""

import contextlib
import struct
import warnings

import pytest
from fontbuild import (
    AACUTE,
    BUNDLED,
    GID,
    OTF,
    as_otf,
    composite_glyph,
    cs,
    directory_entry,
    extension,
    glyphs_of,
    kern_table,
    layout_table,
    ligature_subst,
    pair_pos_1,
    patch,
    patch_table,
    read_tables,
    replace_tables,
    simple_glyph,
    table_range,
    with_glyphs,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.font import Font, FontError

SAMPLE = "AVfi office Áé Δt Ωж Я 0.5 ffl"
SAMPLE_GLYPHS = (0, GID["A"], GID["V"], GID["o"], AACUTE, GID["Δ"], GID["ж"])


def exercise(data: bytes) -> None:
    """Load ``data`` and use every code path that reads font data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        font = Font.load(data)
        font.measure(SAMPLE, 12)
        font.text_path(SAMPLE, 12)
        for gid in SAMPLE_GLYPHS:
            if gid < font.num_glyphs:
                font.glyph_outline(gid)
                font.glyph_bbox(gid)


def rejected(data: bytes, match: str | None = None) -> None:
    with pytest.raises(FontError, match=match):
        exercise(data)


def only_prawn_errors(data: bytes) -> None:
    with contextlib.suppress(pw.PrawnError):
        exercise(data)


def test_bundled_fonts_pass_exercise() -> None:
    exercise(BUNDLED)
    exercise(OTF)


# --- container ------------------------------------------------------------------


@pytest.mark.parametrize("length", [0, 1, 4, 11, 12, 20, 100, 300, 1000, 50_000, len(BUNDLED) - 1])
def test_truncated_file(length: int) -> None:
    only_prawn_errors(BUNDLED[:length])
    if length < 50_000:
        rejected(BUNDLED[:length])


def test_table_offset_out_of_range() -> None:
    entry = directory_entry(BUNDLED, "hmtx")
    rejected(patch(BUNDLED, entry + 8, struct.pack(">I", len(BUNDLED) + 10)), "hmtx")


def test_table_length_out_of_range() -> None:
    entry = directory_entry(BUNDLED, "glyf")
    rejected(patch(BUNDLED, entry + 12, struct.pack(">I", 0xFFFFFFF0)), "glyf")


def test_huge_table_count() -> None:
    rejected(patch(BUNDLED, 4, struct.pack(">H", 0xFFFF)))


@pytest.mark.parametrize("tag", ["head", "hhea", "maxp", "hmtx", "cmap", "loca", "glyf"])
def test_missing_required_table(tag: str) -> None:
    rejected(replace_tables(BUNDLED, **{tag: None}), tag)


@pytest.mark.parametrize("tag", sorted(read_tables(BUNDLED)[1]))
@pytest.mark.parametrize("keep", [0, 1, 7, 33, 0.5])
def test_truncated_table(tag: str, keep: float) -> None:
    _v, tables = read_tables(BUNDLED)
    blob = tables[tag]
    n = int(len(blob) * keep) if isinstance(keep, float) else min(keep, len(blob) - 1)
    key = {"OS/2": "OS_2"}.get(tag, tag)
    only_prawn_errors(replace_tables(BUNDLED, **{key: blob[:n]}))


@pytest.mark.parametrize("tag", sorted(read_tables(OTF)[1]))
def test_truncated_table_otf(tag: str) -> None:
    _v, tables = read_tables(OTF)
    key = {"OS/2": "OS_2", "CFF ": "CFF_"}.get(tag, tag)
    for keep in (0, 9, len(tables[tag]) // 2):
        only_prawn_errors(replace_tables(OTF, **{key: tables[tag][:keep]}))


# --- head / maxp / hhea / hmtx ---------------------------------------------------------


def test_bad_head_magic() -> None:
    rejected(patch_table(BUNDLED, "head", 12, b"\0\0\0\0"), "head")


@pytest.mark.parametrize("upem", [0, 1, 0x8000])
def test_bad_units_per_em(upem: int) -> None:
    rejected(patch_table(BUNDLED, "head", 18, struct.pack(">H", upem)), "unitsPerEm")


def test_bad_loca_format() -> None:
    rejected(patch_table(BUNDLED, "head", 50, struct.pack(">h", 5)), "indexToLocFormat")


def test_zero_glyphs() -> None:
    rejected(patch_table(BUNDLED, "maxp", 4, struct.pack(">H", 0)), "numGlyphs")


def test_huge_glyph_count() -> None:
    rejected(patch_table(BUNDLED, "maxp", 4, struct.pack(">H", 0xFFFF)))


def test_huge_hmetrics_count() -> None:
    rejected(patch_table(BUNDLED, "hhea", 34, struct.pack(">H", 0xFFFF)), "numberOfHMetrics")


def test_zero_hmetrics_count() -> None:
    rejected(patch_table(BUNDLED, "hhea", 34, struct.pack(">H", 0)), "numberOfHMetrics")


# --- cmap -------------------------------------------------------------------------


def _cmap_subtable_offsets() -> list[tuple[int, int, int]]:
    _v, t = read_tables(BUNDLED)
    cmap = t["cmap"]
    n = struct.unpack_from(">H", cmap, 2)[0]
    return [struct.unpack_from(">HHI", cmap, 4 + 8 * i) for i in range(n)]


def test_cmap_huge_group_count() -> None:
    bad = BUNDLED
    for pid, eid, off in _cmap_subtable_offsets():
        if (pid, eid) in ((3, 10), (0, 4)):
            bad = patch_table(bad, "cmap", off + 12, struct.pack(">I", 0x7FFFFFFF))
    rejected(bad, "cmap")


def test_cmap_subtable_offset_out_of_range() -> None:
    bad = BUNDLED
    _v, t = read_tables(BUNDLED)
    for i in range(len(_cmap_subtable_offsets())):
        bad = patch_table(bad, "cmap", 4 + 8 * i + 4, struct.pack(">I", len(t["cmap"]) + 100))
    rejected(bad, "cmap")


def test_cmap_format4_huge_segcount() -> None:
    bad = replace_tables(BUNDLED, cmap=_format4_cmap(seg_count_x2=0xFFFE))
    rejected(bad, "cmap")


def test_cmap_format4_range_offset_out_of_range() -> None:
    bad = replace_tables(BUNDLED, cmap=_format4_cmap(id_range_offset=0x7000))
    rejected(bad, "cmap")


def test_cmap_format4_valid_synthetic() -> None:
    f = Font.load(replace_tables(BUNDLED, cmap=_format4_cmap()))
    assert f.glyph_id("A") == 1
    assert f.glyph_id("B") == 2
    assert f.glyph_id("C") == 0


def _format4_cmap(*, seg_count_x2: int = 4, id_range_offset: int = 0) -> bytes:
    # Segment 0: 'A'..'B' -> 1..2 (idDelta), segment 1: the 0xFFFF terminator.
    sub = struct.pack(">HHHHHHH", 4, 0, 0, seg_count_x2, 0, 0, 0)
    sub += struct.pack(">HH", ord("B"), 0xFFFF) + b"\0\0"
    sub += struct.pack(">HH", ord("A"), 0xFFFF)
    sub += struct.pack(">hh", 1 - ord("A"), 1)
    sub += struct.pack(">HH", id_range_offset, 0)
    sub = patch(sub, 2, struct.pack(">H", len(sub)))
    return struct.pack(">HHHHI", 0, 1, 3, 1, 12) + sub


def test_no_usable_cmap() -> None:
    sub = struct.pack(">HHH", 6, 10, 0) + struct.pack(">HH", 0, 0)
    rejected(replace_tables(BUNDLED, cmap=struct.pack(">HHHHI", 0, 1, 3, 1, 12) + sub), "cmap")


# --- glyf ---------------------------------------------------------------------------


def test_composite_self_reference() -> None:
    bad = with_glyphs(BUNDLED, {AACUTE: composite_glyph([(AACUTE, 0, 0, b"")])})
    rejected(bad, "composite")


def test_composite_cycle() -> None:
    a, v = GID["A"], GID["V"]
    bad = with_glyphs(
        BUNDLED,
        {a: composite_glyph([(v, 0, 0, b"")]), v: composite_glyph([(a, 0, 0, b"")])},
    )
    rejected(bad, "composite")


def test_composite_too_deep() -> None:
    chain = {i: composite_glyph([(i + 1, 1, 0, b"")]) for i in range(1000, 1040)}
    chain[1040] = simple_glyph([[(0, 0, True), (1, 0, True), (0, 1, True)]])
    chain[GID["A"]] = composite_glyph([(1000, 0, 0, b"")])
    rejected(with_glyphs(BUNDLED, chain), "depth")


def test_composite_exponential_blowup() -> None:
    # Each level references the next level 8 times: 8**6 leaf copies.
    glyphs = {
        1000 + i: composite_glyph([(1001 + i, j, 0, b"") for j in range(8)]) for i in range(6)
    }
    glyphs[1006] = simple_glyph([[(0, 0, True), (10, 0, True), (0, 10, True)] * 20])
    glyphs[GID["A"]] = composite_glyph([(1000, 0, 0, b"")])
    rejected(with_glyphs(BUNDLED, glyphs), "points")


def test_composite_component_out_of_range() -> None:
    rejected(with_glyphs(BUNDLED, {GID["A"]: composite_glyph([(60000, 0, 0, b"")])}), "glyph")


def test_composite_point_match_out_of_range() -> None:
    comp = composite_glyph([(GID["V"], 0, 0, b""), (GID["V"], 500, 0, b"")], xy=[True, False])
    rejected(with_glyphs(BUNDLED, {GID["A"]: comp}), "point")


def test_simple_glyph_huge_point_count() -> None:
    # endPtsOfContours says 65535 points, but the record is tiny.
    rec = struct.pack(">hhhhhHH", 1, 0, 0, 10, 10, 0xFFFE, 0) + b"\x01" * 4
    rejected(with_glyphs(BUNDLED, {GID["A"]: rec}), "glyph")


def test_simple_glyph_decreasing_end_points() -> None:
    rec = struct.pack(">hhhhhHHH", 2, 0, 0, 10, 10, 5, 3, 0) + b"\x37" * 6
    rejected(with_glyphs(BUNDLED, {GID["A"]: rec}), "glyph")


def test_simple_glyph_flag_repeat_overflow() -> None:
    rec = struct.pack(">hhhhhHH", 1, 0, 0, 10, 10, 2, 0) + bytes([0x08 | 0x37, 200])
    rejected(with_glyphs(BUNDLED, {GID["A"]: rec}), "glyph")


def test_simple_glyph_huge_instruction_length() -> None:
    rec = struct.pack(">hhhhhHH", 1, 0, 0, 10, 10, 2, 0xFFFF) + b"\x37" * 3
    rejected(with_glyphs(BUNDLED, {GID["A"]: rec}), "glyph")


def test_glyph_record_too_short() -> None:
    rejected(with_glyphs(BUNDLED, {GID["A"]: b"\0\1\0"}), "glyph")


def test_loca_decreasing_offsets() -> None:
    _v, t = read_tables(BUNDLED)
    assert struct.unpack_from(">h", t["head"], 50)[0] == 1  # long offsets
    bad = patch_table(BUNDLED, "loca", 4 * (GID["A"] + 1), struct.pack(">I", 0))
    rejected(bad, "loca")


def test_loca_short_format() -> None:
    _v, t = read_tables(BUNDLED)
    n = len(glyphs_of(BUNDLED)) + 1
    offs = struct.unpack_from(f">{n}I", t["loca"], 0)
    if all(o % 2 == 0 for o in offs) and offs[-1] < 0x20000:
        short = struct.pack(f">{n}H", *(o // 2 for o in offs))
        head = patch(t["head"], 50, struct.pack(">h", 0))
        exercise(replace_tables(BUNDLED, loca=short, head=head))
    rejected(replace_tables(BUNDLED, head=patch(t["head"], 50, struct.pack(">h", 0))), "loca")


def test_loca_past_glyf() -> None:
    data = with_glyphs(BUNDLED, {})  # long loca
    a = GID["A"]
    rejected(patch_table(data, "loca", 4 * (a + 1), struct.pack(">I", 0x7FFFFFF0)), "loca")


def test_glyphs_helper_roundtrip() -> None:
    assert len(glyphs_of(BUNDLED)) == 3884
    exercise(with_glyphs(BUNDLED, {}))


# --- layout tables ------------------------------------------------------------------


def test_gpos_huge_lookup_count() -> None:
    gpos = layout_table(
        "kern", [(2, 0, [pair_pos_1({GID["A"]: [(GID["V"], {"x_adv": -1}, {})]}, 4, 0)])]
    )
    ll = struct.unpack_from(">H", gpos, 8)[0]
    rejected(replace_tables(BUNDLED, GPOS=patch(gpos, ll, struct.pack(">H", 0xFFFF))), "GPOS")


def test_gpos_feature_lookup_index_out_of_range() -> None:
    sub = pair_pos_1({GID["A"]: [(GID["V"], {"x_adv": -1}, {})]}, 4, 0)
    gpos = layout_table("kern", [(2, 0, [sub])], feature_lookups=[7])
    rejected(replace_tables(BUNDLED, GPOS=gpos), "GPOS")


def test_gpos_extension_to_extension() -> None:
    sub = pair_pos_1({GID["A"]: [(GID["V"], {"x_adv": -1}, {})]}, 4, 0)
    gpos = layout_table("kern", [(9, 0, [extension(9, extension(2, sub))])])
    rejected(replace_tables(BUNDLED, GPOS=gpos), "GPOS")


def test_gpos_extension_offset_out_of_range() -> None:
    ext = struct.pack(">HHI", 1, 2, 0x7FFFFFFF)
    rejected(replace_tables(BUNDLED, GPOS=layout_table("kern", [(9, 0, [ext])])), "GPOS")


def test_gpos_pair_set_offset_out_of_range() -> None:
    sub = bytearray(pair_pos_1({GID["A"]: [(GID["V"], {"x_adv": -1}, {})]}, 4, 0))
    sub[10:12] = struct.pack(">H", 0xFFF0)
    rejected(replace_tables(BUNDLED, GPOS=layout_table("kern", [(2, 0, [bytes(sub)])])), "GPOS")


def test_gpos_class_count_huge() -> None:
    sub = pair_pos_1({GID["A"]: [(GID["V"], {"x_adv": -1}, {})]}, 4, 0)
    # Rewrite as format 2 header with huge class counts and nothing behind it.
    f2 = struct.pack(">HHHHHHHH", 2, 16, 4, 0, 0, 0, 0xFFFF, 0xFFFF) + sub[-6:]
    rejected(replace_tables(BUNDLED, GPOS=layout_table("kern", [(2, 0, [f2])])), "GPOS")


def test_gsub_ligature_component_count_huge() -> None:
    sub = bytearray(ligature_subst({GID["A"]: [(GID["V"], [GID["V"]])]}))
    # LigatureSet at offset 8: count, offset; Ligature: glyph, compCount.
    lig_set = struct.unpack_from(">H", sub, 6)[0]
    lig = lig_set + struct.unpack_from(">H", sub, lig_set + 2)[0]
    sub[lig + 2 : lig + 4] = struct.pack(">H", 0xFFFF)
    rejected(replace_tables(BUNDLED, GSUB=layout_table("liga", [(4, 0, [bytes(sub)])])), "GSUB")


def test_kern_table_huge_pair_count() -> None:
    kern = bytearray(kern_table({(GID["A"], GID["V"]): -5}))
    kern[10:12] = struct.pack(">H", 0xFFFF)
    rejected(replace_tables(BUNDLED, GPOS=None, kern=bytes(kern)), "kern")


# --- CFF ------------------------------------------------------------------------------


def test_cff_subroutine_self_recursion() -> None:
    lsub = cs(0 - 107, "callsubr", "return")
    rejected(
        as_otf({GID["A"]: cs(0, 0, "rmoveto", -107, "callsubr", "endchar")}, [], [lsub]), "subr"
    )


def test_cff_mutual_recursion() -> None:
    lsub = cs(-107, "callgsubr", "return")
    gsub = cs(-107, "callsubr", "return")
    glyph = cs(0, 0, "rmoveto", -107, "callsubr", "endchar")
    rejected(as_otf({GID["A"]: glyph}, [gsub], [lsub]), "subr")


def test_cff_subroutine_fanout_budget() -> None:
    # Eight levels that each call the next level 20 times: 20**8 calls.
    subrs = [cs(*([i + 1 - 107, "callsubr"] * 20), "return") for i in range(8)]
    subrs.append(cs(1, 1, "rlineto", "return"))
    glyph = cs(0, 0, "rmoveto", -107, "callsubr", "endchar")
    rejected(as_otf({GID["A"]: glyph}, [], subrs), "charstring")


def test_cff_subroutine_index_out_of_range() -> None:
    glyph = cs(0, 0, "rmoveto", 50, "callsubr", "endchar")
    rejected(as_otf({GID["A"]: glyph}, [], [cs("return")]), "subr")


def test_cff_no_subrs() -> None:
    rejected(as_otf({GID["A"]: cs(0, 0, "rmoveto", 0, "callsubr", "endchar")}), "subr")


def test_cff_stack_overflow() -> None:
    rejected(as_otf({GID["A"]: cs(*([1] * 60), "rlineto", "endchar")}), "stack")


def test_cff_stack_underflow() -> None:
    rejected(as_otf({GID["A"]: cs(0, 0, "rmoveto", "rrcurveto", "endchar")}), "charstring")
    rejected(as_otf({GID["A"]: cs("callsubr", "endchar")}, [], [cs("return")]), "charstring")


def test_cff_missing_endchar() -> None:
    rejected(as_otf({GID["A"]: cs(0, 0, "rmoveto", 10, 10, "rlineto")}), "charstring")


def test_cff_truncated_number() -> None:
    rejected(as_otf({GID["A"]: b"\x1c\x01"}), "charstring")
    rejected(as_otf({GID["A"]: b"\xff\x00"}), "charstring")


def test_cff_hintmask_past_end() -> None:
    glyph = cs(0, 10, 20, 10, 30, 10, 40, 10, 50, 10, 60, 10, 70, 10, 80, 10, 90, 10, "hstemhm")
    rejected(as_otf({GID["A"]: glyph + cs("hintmask")}), "charstring")


def test_cff_unsupported_operator() -> None:
    rejected(as_otf({GID["A"]: cs(1, 2) + bytes([12, 10]) + cs("endchar")}), "operator")


def test_cff_seac_unsupported() -> None:
    rejected(as_otf({GID["A"]: cs(0, 0, 0, 65, 66, "endchar")}), "seac")


def test_cff_charstring_count_mismatch() -> None:
    from fontbuild import NUM_GLYPHS, build_cff

    cff = build_cff([cs("endchar")] * (NUM_GLYPHS - 1))
    rejected(replace_tables(as_otf({}), CFF_=cff), "CFF")


def test_cff_index_huge_count() -> None:
    otf = as_otf({})
    # Name INDEX right after the 4-byte header.
    bad = patch_table(otf, "CFF ", 4, struct.pack(">H", 0xFFFF))
    rejected(bad, "CFF")


def test_cff_index_bad_offsize() -> None:
    otf = as_otf({})
    rejected(patch_table(otf, "CFF ", 6, b"\x09"), "CFF")


def test_cff_cff2_unsupported() -> None:
    _v, t = read_tables(OTF)
    bad = replace_tables(OTF, CFF_=None, CFF2=t["CFF "])
    rejected(bad)


# --- fuzzing ---------------------------------------------------------------------------

_TABLES = read_tables(BUNDLED)[1]
_FUZZ_TAGS = sorted(t for t in _TABLES if t != "glyf") + ["glyf"] * 3
_GLYPH_RANGES: list[tuple[int, int]] = []


def _glyph_ranges() -> list[tuple[int, int]]:
    if not _GLYPH_RANGES:
        start, _ = table_range(BUNDLED, "glyf")
        glyphs = glyphs_of(BUNDLED)
        offs = [0]
        for g in glyphs:
            offs.append(offs[-1] + len(g))
        _GLYPH_RANGES.extend(
            (start + offs[gid], len(glyphs[gid])) for gid in SAMPLE_GLYPHS if len(glyphs[gid])
        )
    return _GLYPH_RANGES


@st.composite
def mutations(draw: st.DrawFn, base: bytes, tags: list[str]) -> bytes:
    data = bytearray(base)
    for _ in range(draw(st.integers(1, 4))):
        tag = draw(st.sampled_from(tags))
        if tag == "glyf" and base is BUNDLED:
            start, length = draw(st.sampled_from(_glyph_ranges()))
        else:
            start, length = table_range(base, tag)
        if length == 0:
            continue
        # Headers are where counts and offsets live: favour the first bytes.
        limit = draw(st.sampled_from([min(length, 64), min(length, 1024), length]))
        pos = start + draw(st.integers(0, limit - 1))
        new = draw(st.binary(min_size=1, max_size=4))
        data[pos : pos + len(new)] = new
    return bytes(data)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(mutations(BUNDLED, _FUZZ_TAGS))
def test_fuzz_ttf_mutations(data: bytes) -> None:
    only_prawn_errors(data)


_OTF_TAGS = sorted(read_tables(OTF)[1]) + ["CFF "] * 4


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(mutations(OTF, _OTF_TAGS))
def test_fuzz_otf_mutations(data: bytes) -> None:
    only_prawn_errors(data)


@settings(max_examples=100, deadline=None)
@given(st.binary(max_size=400))
def test_fuzz_charstrings(charstring: bytes) -> None:
    lsubrs = [cs(10, 10, "rlineto", "return"), cs(-107, "callsubr", "return")]
    only_prawn_errors(
        as_otf({GID["A"]: charstring, GID["V"]: cs(0, 0, "rmoveto") + charstring}, [], lsubrs)
    )


@settings(max_examples=100, deadline=None)
@given(st.binary(min_size=0, max_size=300))
def test_fuzz_glyph_records(record: bytes) -> None:
    only_prawn_errors(with_glyphs(BUNDLED, {GID["A"]: record}))


@settings(max_examples=60, deadline=None)
@given(st.binary(max_size=600), st.sampled_from(["GPOS", "GSUB", "kern", "cmap", "name", "OS_2"]))
def test_fuzz_whole_tables(blob: bytes, tag: str) -> None:
    only_prawn_errors(replace_tables(BUNDLED, **{tag: blob}))


def test_gsub_ligature_glyph_out_of_range() -> None:
    sub = ligature_subst({GID["A"]: [(60000, [GID["V"]])]})
    rejected(replace_tables(BUNDLED, GSUB=layout_table("liga", [(4, 0, [sub])])), "GSUB")
