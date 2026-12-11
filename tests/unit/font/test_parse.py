"""Parsing the bundled font: tables, metrics, cmap (DESIGN.md 4.6)."""

import io
import os
from pathlib import Path

import pytest
from fontbuild import BUNDLED, GID, NUM_GLYPHS, OTF

import prawn as pw
from prawn.font import Font, FontError


@pytest.fixture(scope="module")
def font() -> Font:
    return Font.default()


def test_default_is_cached(font: Font) -> None:
    assert Font.default() is font


def test_family_and_units(font: Font) -> None:
    assert font.family == "Noto Sans"
    assert font.units_per_em == 1000
    assert font.num_glyphs == NUM_GLYPHS
    assert font.outline_format == "truetype"


def test_vertical_metrics(font: Font) -> None:
    assert font.ascender == 1069
    assert font.descender == -293
    assert font.line_gap == 0
    assert font.x_height == 536
    assert font.cap_height == 714


@pytest.mark.parametrize(("char", "gid"), sorted(GID.items()))
def test_cmap_lookups(font: Font, char: str, gid: int) -> None:
    assert font.glyph_id(char) == gid


def test_cmap_missing_is_notdef(font: Font) -> None:
    assert font.glyph_id("\U0001f600") == 0  # emoji: not in Noto Sans
    assert font.glyph_id("中") == 0  # CJK


def test_cmap_rejects_non_char(font: Font) -> None:
    with pytest.raises(pw.ValidationError):
        font.glyph_id("ab")


@pytest.mark.parametrize(
    ("char", "advance"),
    [
        *[("A", 639), ("V", 600), ("a", 561), ("f", 344), ("i", 258), ("Δ", 639), ("Ω", 717)],
        *[("ж", 759), ("Я", 638), ("é", 564), (" ", 260)],
    ],
)
def test_known_advance_widths(font: Font, char: str, advance: int) -> None:
    assert font.advance(font.glyph_id(char)) == advance


def test_advance_out_of_range(font: Font) -> None:
    with pytest.raises(pw.ValidationError):
        font.advance(NUM_GLYPHS)
    with pytest.raises(pw.ValidationError):
        font.advance(-1)


def test_load_bytes_path_and_pathlike(tmp_path: Path) -> None:
    p = tmp_path / "f.ttf"
    p.write_bytes(BUNDLED)
    for source in (BUNDLED, bytearray(BUNDLED), memoryview(BUNDLED), p, str(p)):
        f = Font.load(source)
        assert f.family == "Noto Sans"
        assert f.num_glyphs == NUM_GLYPHS


def test_load_rejects_other_types() -> None:
    with pytest.raises(pw.ValidationError):
        Font.load(io.BytesIO(BUNDLED))  # type: ignore
    with pytest.raises(pw.ValidationError):
        Font.load(12)  # type: ignore


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Font.load(tmp_path / "nope.ttf")


def test_load_otf() -> None:
    f = Font.load(OTF)
    assert f.outline_format == "cff"
    assert f.family == "Noto Sans"
    assert f.num_glyphs == NUM_GLYPHS
    assert f.glyph_id("A") == GID["A"]
    assert f.advance(GID["A"]) == 639


def test_font_bytes_limit(tmp_path: Path) -> None:
    with pw.Limits(max_font_bytes=1000).use(), pytest.raises(FontError, match="max_font_bytes"):
        Font.load(BUNDLED)
    p = tmp_path / "f.ttf"
    p.write_bytes(BUNDLED)
    with pytest.raises(FontError, match="max_font_bytes"):
        Font.load(p, limits=pw.Limits(max_font_bytes=1000))
    assert os.path.getsize(p) == len(BUNDLED)


def test_font_error_is_prawn_error() -> None:
    assert issubclass(FontError, pw.PrawnError)
    assert issubclass(FontError, ValueError)


@pytest.mark.parametrize("magic", [b"ttcf", b"wOFF", b"wOF2", b"\0\0\0\0", b"true"])
def test_rejects_unsupported_containers(magic: bytes) -> None:
    data = magic + BUNDLED[4:]
    if magic == b"true":  # Apple's TrueType tag is accepted
        assert Font.load(data).family == "Noto Sans"
        return
    with pytest.raises(FontError):
        Font.load(data)


def test_repr(font: Font) -> None:
    assert "Noto Sans" in repr(font)
