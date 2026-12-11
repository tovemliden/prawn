"""Branches the first test pass did not reach: flex variants, fixed-point
charstring numbers, curve-extrema bounding boxes, cmap format 4 glyph index
arrays, FDSelect format 0, scaled component offsets and Mac name records.

Expected values are worked out by hand from the OpenType / Type 2 specs.
"""

import struct

import pytest
from fontbuild import (
    BUNDLED,
    GID,
    NUM_GLYPHS,
    as_otf,
    build_cid_cff,
    composite_glyph,
    cs,
    kern_table,
    otf_with_cff,
    replace_tables,
    simple_glyph,
    two_by_two,
    with_glyphs,
)

from prawn.font import Font, FontError

A, V = GID["A"], GID["V"]


def _pts(font: Font, gid: int) -> list[tuple[str, tuple[float, ...]]]:
    return [(s.command, s.args) for s in font.glyph_outline(gid).segments]


def _otf(charstring: bytes) -> Font:
    return Font.load(as_otf({1: charstring}))


# --- Type 2 charstrings ------------------------------------------------------------


def test_cff_hflex() -> None:
    # dx1 dx2 dy2 dx3 dx4 dx5 dx6: the second curve undoes dy2.
    f = _otf(cs(0, 0, "rmoveto", 10, 20, 30, 40, 50, 60, 70, "hflex", "endchar"))
    assert _pts(f, 1) == [
        ("M", (0.0, 0.0)),
        ("C", (10.0, 0.0, 30.0, 30.0, 70.0, 30.0)),
        ("C", (120.0, 30.0, 180.0, 0.0, 250.0, 0.0)),
        ("Z", ()),
    ]


def test_cff_hflex1() -> None:
    # dx1 dy1 dx2 dy2 dx3 dx4 dx5 dy5 dx6: ends back on the starting y.
    f = _otf(cs(0, 0, "rmoveto", 10, 1, 20, 2, 30, 40, 50, 5, 60, "hflex1", "endchar"))
    assert _pts(f, 1) == [
        ("M", (0.0, 0.0)),
        ("C", (10.0, 1.0, 30.0, 3.0, 60.0, 3.0)),
        ("C", (100.0, 3.0, 150.0, 8.0, 210.0, 0.0)),
        ("Z", ()),
    ]


def test_cff_flex1_horizontal() -> None:
    # |sum dx| > |sum dy|: d6 is dx6 and the curve returns to the starting y.
    args = (10, 1, 10, 1, 10, 1, 10, -1, 10, -1, 10)
    f = _otf(cs(0, 0, "rmoveto", *args, "flex1", "endchar"))
    assert _pts(f, 1)[1:3] == [
        ("C", (10.0, 1.0, 20.0, 2.0, 30.0, 3.0)),
        ("C", (40.0, 2.0, 50.0, 1.0, 60.0, 0.0)),
    ]


def test_cff_flex1_vertical() -> None:
    # |sum dx| <= |sum dy|: d6 is dy6 and the curve returns to the starting x.
    args = (1, 10, 1, 10, 1, 10, -1, 10, -1, 10, 10)
    f = _otf(cs(0, 0, "rmoveto", *args, "flex1", "endchar"))
    assert _pts(f, 1)[1:3] == [
        ("C", (1.0, 10.0, 2.0, 20.0, 3.0, 30.0)),
        ("C", (2.0, 40.0, 1.0, 50.0, 0.0, 60.0)),
    ]


def test_cff_flex_wrong_argument_count() -> None:
    with pytest.raises(FontError, match="hflex"):
        _otf(cs(0, 0, "rmoveto", 1, 2, 3, "hflex", "endchar")).glyph_outline(1)


def test_cff_fixed_point_operand() -> None:
    # 255 introduces a 16.16 fixed-point number: 0x00018000 is 1.5.
    code = cs(0, 0, "rmoveto") + b"\xff\x00\x01\x80\x00" + cs(0, "rlineto", "endchar")
    assert _pts(_otf(code), 1)[1] == ("L", (1.5, 0.0))


def test_cff_return_outside_subroutine() -> None:
    with pytest.raises(FontError, match="return"):
        _otf(cs(0, 0, "rmoveto", "return")).glyph_outline(1)


def test_cff_truncated_escape() -> None:
    with pytest.raises(FontError, match="escape"):
        _otf(cs(0, 0, "rmoveto") + b"\x0c").glyph_outline(1)


def test_cff_fdselect_format0() -> None:
    css = [cs("endchar")] * NUM_GLYPHS
    css[A] = cs(0, 0, "rmoveto", 5, 5, "rlineto", "endchar")
    cff = bytearray(build_cid_cff(css, num_fds=1))
    # Replace the format 3 FDSelect (BHHBH = 8 bytes) by a format 0 one that
    # does not fit: build_cid_cff puts FDSelect right before the FDArray.
    sel = bytes(cff).index(struct.pack(">BHHBH", 3, 1, 0, 0, NUM_GLYPHS))
    cff[sel] = 0  # format 0 needs one byte per glyph: far more than is there
    with pytest.raises(FontError, match="CFF"):
        Font.load(otf_with_cff(bytes(cff)))


def test_cff_fdselect_refers_to_missing_font_dict() -> None:
    css = [cs("endchar")] * NUM_GLYPHS
    cff = bytearray(build_cid_cff(css, num_fds=1))
    sel = bytes(cff).index(struct.pack(">BHHBH", 3, 1, 0, 0, NUM_GLYPHS))
    cff[sel + 5] = 3  # range 0 uses Font DICT 3
    with pytest.raises(FontError, match="Font DICT"):
        Font.load(otf_with_cff(bytes(cff)))


# --- exact bounding boxes --------------------------------------------------------------


def test_quadratic_extremum_bbox() -> None:
    # On-curve (0,0) and (100,0) with off-curve (50,100): the top is at y=50.
    glyph = simple_glyph([[(0, 0, True), (50, 100, False), (100, 0, True)]])
    f = Font.load(with_glyphs(BUNDLED, {A: glyph}))
    bb = f.glyph_bbox(A)
    assert bb is not None
    assert (bb.x0, bb.y0, bb.x1, bb.y1) == (0.0, 0.0, 100.0, 50.0)


def test_cubic_extremum_bbox() -> None:
    # (0,0) (0,100) (100,100) (100,0): the top is at y=75.
    f = _otf(cs(0, 0, "rmoveto", 0, 100, 100, 0, 0, -100, "rrcurveto", "endchar"))
    bb = f.glyph_bbox(1)
    assert bb is not None
    assert (bb.x0, bb.y0, bb.x1, bb.y1) == (0.0, 0.0, 100.0, 75.0)


def test_lone_point_contour_draws_nothing() -> None:
    glyph = simple_glyph([[(5, 5, True)], [(0, 0, True), (10, 0, True), (10, 10, True)]])
    f = Font.load(with_glyphs(BUNDLED, {A: glyph}))
    assert f.glyph_outline(A).commands == "MLLZ"


# --- composites ----------------------------------------------------------------------


def test_scaled_component_offset() -> None:
    # SCALED_COMPONENT_OFFSET (0x0800): the offset (10, 0) goes through the
    # 2x2 transform (a rotation by 90 degrees) and becomes (0, 10).
    square = simple_glyph([[(0, 0, True), (10, 0, True), (10, 10, True)]])
    rot = two_by_two(0, 1, -1, 0)
    rot = struct.pack(">H", struct.unpack_from(">H", rot)[0] | 0x0800) + rot[2:]
    comp = composite_glyph([(V, 10, 0, rot)])
    f = Font.load(with_glyphs(BUNDLED, {V: square, A: comp}))
    pts = _pts(f, A)
    assert pts[0] == ("M", (0.0, 10.0))
    assert pts[1] == ("L", (0.0, 20.0))


# --- cmap format 4 ---------------------------------------------------------------------


def _format4_with_array() -> bytes:
    # Segment 0: 'a'..'c' through the glyph index array [5, 0, 7] with
    # idDelta 2 (so 7, .notdef, 9); segment 1: the 0xFFFF terminator, whose
    # idRangeOffset points past the table (a common font bug, tolerated).
    segs = 2
    sub = struct.pack(">HHHHHHH", 4, 0, 0, 2 * segs, 0, 0, 0)
    sub += struct.pack(">HH", ord("c"), 0xFFFF) + b"\0\0"
    sub += struct.pack(">HH", ord("a"), 0xFFFF)
    sub += struct.pack(">hh", 2, 1)
    sub += struct.pack(">HH", 4, 0x7000)  # segment 0's array starts 4 bytes on
    sub += struct.pack(">HHH", 5, 0, 7)
    sub = sub[:2] + struct.pack(">H", len(sub)) + sub[4:]
    return struct.pack(">HHHHI", 0, 1, 3, 1, 12) + sub


def test_cmap_format4_glyph_index_array() -> None:
    f = Font.load(replace_tables(BUNDLED, cmap=_format4_with_array()))
    assert f.glyph_id("a") == 7
    assert f.glyph_id("b") == 0
    assert f.glyph_id("c") == 9
    assert f.glyph_id("d") == 0


# --- name and kern tables ------------------------------------------------------------------


def _name_table(records: list[tuple[int, int, int, int, bytes]]) -> bytes:
    """(platform, encoding, language, name_id, raw) records."""
    head = struct.pack(">HHH", 0, len(records), 6 + 12 * len(records))
    body = b""
    for platform, encoding, language, name_id, raw in records:
        head += struct.pack(">HHHHHH", platform, encoding, language, name_id, len(raw), len(body))
        body += raw
    return head + body


def test_family_from_mac_roman_record() -> None:
    name = _name_table([(1, 0, 0, 1, "Café Sans".encode("mac_roman"))])
    assert Font.load(replace_tables(BUNDLED, name=name)).family == "Café Sans"


def test_family_prefers_windows_english_and_typographic() -> None:
    name = _name_table(
        [
            (1, 0, 0, 1, b"Mac Family"),
            (3, 1, 0x409, 1, "Win Family".encode("utf-16-be")),
            (3, 1, 0x407, 16, "Typo DE".encode("utf-16-be")),
            (3, 1, 0x409, 16, "Typo EN".encode("utf-16-be")),
        ]
    )
    assert Font.load(replace_tables(BUNDLED, name=name)).family == "Typo EN"


def test_family_without_name_table() -> None:
    assert Font.load(replace_tables(BUNDLED, name=None)).family == "Untitled"


def test_kern_table_skips_other_formats() -> None:
    # A format 2 subtable (skipped by its length) before the format 0 one.
    other = struct.pack(">HHH", 0, 10, 0x0201) + b"\0\0\0\0"
    kern = kern_table({(A, V): -77})
    kern = struct.pack(">HH", 0, 2) + other + kern[4:]
    f = Font.load(replace_tables(BUNDLED, kern=kern, GPOS=None))
    glyphs = f.shape("AV")
    assert glyphs[0].x_advance == f.advance(A) - 77


def test_kern_table_apple_version_is_ignored() -> None:
    kern = struct.pack(">IHH", 0x00010000, 0, 0)
    f = Font.load(replace_tables(BUNDLED, kern=kern, GPOS=None))
    assert f.shape("AV")[0].x_advance == f.advance(A)
