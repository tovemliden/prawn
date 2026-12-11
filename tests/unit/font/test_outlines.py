"""Glyph outlines (glyf and CFF) as prawn.Path, and text_path()."""

from collections.abc import Callable

import pytest
from fontbuild import (
    AACUTE,
    BUNDLED,
    FI_LIGATURE,
    GID,
    OTF,
    as_otf,
    composite_glyph,
    cs,
    scale,
    simple_glyph,
    two_by_two,
    with_glyphs,
    xy_scale,
)

import prawn as pw
from prawn.font import Font, TextMetrics

# glyph id, contours, tight bbox (cross-checked with fontTools' BoundsPen)
KNOWN = [
    (GID["A"], 2, (0, 0, 638, 717)),
    (GID["o"], 2, (55, -10, 551, 546)),
    (GID["B"], 3, (97, 0, 596, 714)),
    (AACUTE, 3, (0, 0, 638, 944)),  # composite in the TTF
    (FI_LIGATURE, 3, (15, 0, 525, 765)),
    (GID["Δ"], 2, (10, 0, 628, 717)),
    (GID["ж"], 1, (8, 0, 751, 536)),
    (0, 2, (94, 0, 505, 714)),  # .notdef
]


def contours(path: pw.Path) -> int:
    return path.commands.count("M")


@pytest.fixture(scope="module", params=["ttf", "otf"])
def font(request: pytest.FixtureRequest) -> Font:
    return Font.default() if request.param == "ttf" else Font.load(OTF)


@pytest.mark.parametrize(("gid", "n", "bbox"), KNOWN)
def test_known_glyphs(font: Font, gid: int, n: int, bbox: tuple[int, ...]) -> None:
    path = font.glyph_outline(gid)
    assert isinstance(path, pw.Path)
    assert contours(path) == n
    assert path.commands.count("Z") == n
    got = font.glyph_bbox(gid)
    assert got is not None
    assert (got.x0, got.y0, got.x1, got.y1) == pytest.approx(bbox, abs=0.5)


def test_outline_commands(font: Font) -> None:
    allowed = set("MLQZ") if font.outline_format == "truetype" else set("MLCZ")
    assert set(font.glyph_outline(GID["o"]).commands) <= allowed


def test_space_is_empty(font: Font) -> None:
    assert len(font.glyph_outline(GID[" "])) == 0
    assert font.glyph_bbox(GID[" "]) is None


def test_outline_cached(font: Font) -> None:
    assert font.glyph_outline(GID["A"]) is font.glyph_outline(GID["A"])


def test_outline_bad_gid(font: Font) -> None:
    with pytest.raises(pw.ValidationError):
        font.glyph_outline(font.num_glyphs)


def test_text_path_places_glyphs(font: Font) -> None:
    path = font.text_path("AV", 100, x=10, y=50)
    assert contours(path) == 2 + 1  # A has 2 contours, V has 1
    # y-down: the apex of A at 717 font units is 71.7 above the baseline.
    assert path.segments[0].command == "M"
    ys = [s.args[-1] for s in path.segments if s.args]
    assert min(ys) == pytest.approx(50 - 71.7)
    assert max(ys) == pytest.approx(50)


def test_text_path_matches_measure_bbox(font: Font) -> None:
    m = font.measure("Hello", 20)
    p = font.text_path("Hello", 20)
    assert m.bbox is not None
    xs = [s.args[-2] for s in p.segments if s.args]  # on-curve end points
    assert min(xs) >= m.bbox.x0 - 1e-9
    assert max(xs) <= m.bbox.x1 + 1e-9


# --- synthetic TrueType glyphs ------------------------------------------------------

SQUARE = [[(0, 0, True), (100, 0, True), (100, 100, True), (0, 100, True)]]


def _ttf(overrides: dict[int, bytes]) -> Font:
    return Font.load(with_glyphs(BUNDLED, overrides))


def test_simple_glyph_lines() -> None:
    f = _ttf({GID["A"]: simple_glyph(SQUARE)})
    p = f.glyph_outline(GID["A"])
    assert [(s.command, s.args) for s in p.segments] == [
        ("M", (0.0, 0.0)),
        ("L", (100.0, 0.0)),
        ("L", (100.0, 100.0)),
        ("L", (0.0, 100.0)),
        ("Z", ()),
    ]


def test_implied_on_curve_points() -> None:
    # Starts off-curve, two consecutive off-curve points imply a midpoint.
    contour = [(0, 0, False), (100, 0, True), (100, 100, False), (0, 100, False)]
    f = _ttf({GID["A"]: simple_glyph([contour])})
    p = f.glyph_outline(GID["A"])
    assert p.segments[0] == pw.Segment("M", (100.0, 0.0))
    assert [s.command for s in p.segments] == ["M", "Q", "Q", "Q", "Z"]
    assert p.segments[1].args == (100.0, 100.0, 50.0, 100.0)
    assert p.segments[-2].args == (0.0, 0.0, 100.0, 0.0)


def test_all_off_curve_contour() -> None:
    contour = [(0, 0, False), (100, 0, False), (100, 100, False), (0, 100, False)]
    f = _ttf({GID["A"]: simple_glyph([contour])})
    p = f.glyph_outline(GID["A"])
    assert p.segments[0] == pw.Segment("M", (0.0, 50.0))  # midpoint of last and first
    assert p.commands == "MQQQQZ"
    bbox = f.glyph_bbox(GID["A"])
    assert bbox is not None
    assert (bbox.x0, bbox.y0, bbox.x1, bbox.y1) == pytest.approx((0, 0, 100, 100))


def test_composite_translate_and_scale() -> None:
    sq = GID["V"]
    comp = composite_glyph([(sq, 10, 20, b""), (sq, 200, 0, scale(0.5))])
    f = _ttf({sq: simple_glyph(SQUARE), GID["A"]: comp})
    bbox = f.glyph_bbox(GID["A"])
    assert bbox is not None
    assert (bbox.x0, bbox.y0, bbox.x1, bbox.y1) == pytest.approx((10, 0, 250, 120))
    assert contours(f.glyph_outline(GID["A"])) == 2


def test_composite_xy_scale_and_2x2() -> None:
    sq = GID["V"]
    comp = composite_glyph([(sq, 0, 0, xy_scale(1.5, 0.5)), (sq, 0, 0, two_by_two(0, 1, -1, 0))])
    f = _ttf({sq: simple_glyph(SQUARE), GID["A"]: comp})
    p = f.glyph_outline(GID["A"])
    pts = [(s.args[0], s.args[1]) for s in p.segments if s.command in "ML"]
    assert pts[:4] == [(0, 0), (150, 0), (150, 50), (0, 50)]
    # 2x2 (a=0, b=1, c=-1, d=0): x' = a*x + c*y, y' = b*x + d*y
    assert pts[4:] == [(0, 0), (0, 100), (-100, 100), (-100, 0)]


def test_composite_point_matching() -> None:
    sq = GID["V"]
    # Child point 0 (0, 0) is moved onto parent point 2 (100, 100).
    comp = composite_glyph([(sq, 0, 0, b""), (sq, 2, 0, b"")], xy=[True, False])
    f = _ttf({sq: simple_glyph(SQUARE), GID["A"]: comp})
    bbox = f.glyph_bbox(GID["A"])
    assert bbox is not None
    assert (bbox.x0, bbox.y0, bbox.x1, bbox.y1) == (0, 0, 200, 200)


def test_nested_composite() -> None:
    sq = GID["V"]
    inner = composite_glyph([(sq, 5, 0, b"")])
    outer = composite_glyph([(GID["T"], 0, 7, b"")])
    f = _ttf({sq: simple_glyph(SQUARE), GID["T"]: inner, GID["A"]: outer})
    bbox = f.glyph_bbox(GID["A"])
    assert bbox is not None
    assert (bbox.x0, bbox.y0, bbox.x1, bbox.y1) == (5, 7, 105, 107)


# --- synthetic CFF charstrings ------------------------------------------------------


def _otf(
    charstrings: dict[int, bytes],
    gsubrs: list[bytes] | None = None,
    lsubrs: list[bytes] | None = None,
) -> Font:
    return Font.load(as_otf(charstrings, gsubrs or [], lsubrs or []))


def _pts(p: pw.Path) -> list[tuple[str, tuple[float, ...]]]:
    return [(s.command, s.args) for s in p.segments]


def test_cff_lines_and_width() -> None:
    # A leading width operand before the first moveto is ignored.
    c = cs(500, 10, 20, "rmoveto", 100, "hlineto", 50, "vlineto", -100, 0, "rlineto", "endchar")
    f = _otf({1: c})
    assert f.outline_format == "cff"
    assert _pts(f.glyph_outline(1)) == [
        ("M", (10.0, 20.0)),
        ("L", (110.0, 20.0)),
        ("L", (110.0, 70.0)),
        ("L", (10.0, 70.0)),
        ("Z", ()),
    ]


def test_cff_curves() -> None:
    c = cs(0, 0, "rmoveto", 10, 0, 20, 10, 0, 20, "rrcurveto", 5, 5, 0, 5, "hhcurveto", "endchar")
    p = _otf({1: c}).glyph_outline(1)
    assert _pts(p)[1] == ("C", (10.0, 0.0, 30.0, 10.0, 30.0, 30.0))
    assert p.commands == "MCCZ"


def test_cff_hv_vh_curves() -> None:
    c = cs(0, 0, "rmoveto", 10, 10, 10, 10, "hvcurveto", 10, 10, 10, 10, "vhcurveto", "endchar")
    p = _otf({1: c}).glyph_outline(1)
    assert _pts(p)[1] == ("C", (10.0, 0.0, 20.0, 10.0, 20.0, 20.0))
    assert _pts(p)[2] == ("C", (20.0, 30.0, 30.0, 40.0, 40.0, 40.0))


def test_cff_subroutines() -> None:
    bias = 107
    lsub = cs(100, 0, "rlineto", "return")
    gsub = cs(0, 100, "rlineto", "return")
    c = cs(0, 0, "rmoveto", 0 - bias, "callsubr", 0 - bias, "callgsubr", "endchar")
    p = _otf({1: c}, gsubrs=[gsub], lsubrs=[lsub]).glyph_outline(1)
    assert _pts(p) == [("M", (0.0, 0.0)), ("L", (100.0, 0.0)), ("L", (100.0, 100.0)), ("Z", ())]


def test_cff_hintmask_skips_mask_bytes() -> None:
    c = cs(0, 10, 20, 10, "hstemhm", 0, 10, "hintmask", b"\xff", 0, 0, "rmoveto")
    c += cs(10, 0, "rlineto", "endchar")
    p = _otf({1: c}).glyph_outline(1)
    assert _pts(p)[0] == ("M", (0.0, 0.0))
    assert p.commands == "MLZ"


def test_cff_flex() -> None:
    c = cs(0, 0, "rmoveto", 10, 0, 10, 0, 10, 0, 10, 0, 10, 0, 10, 0, 50, "flex", "endchar")
    p = _otf({1: c}).glyph_outline(1)
    assert p.commands == "MCCZ"
    assert p.segments[2].args[-2:] == (60.0, 0.0)


def test_cff_two_contours() -> None:
    c = cs(0, 0, "rmoveto", 10, 0, "rlineto", 0, 50, "rmoveto", 10, 0, "rlineto", "endchar")
    p = _otf({1: c}).glyph_outline(1)
    assert p.commands == "MLZMLZ"


# --- text_path anchor and baseline (SVG text-anchor / dominant-baseline) ----------


def _xs_ys(path: pw.Path) -> tuple[list[float], list[float]]:
    pts = [s.args for s in path.segments if s.args]
    return [a[-2] for a in pts], [a[-1] for a in pts]


@pytest.mark.parametrize(("anchor", "shift"), [("start", 0.0), ("middle", -0.5), ("end", -1.0)])
def test_text_path_anchor_shifts_by_the_advance_width(
    font: Font, anchor: str, shift: float
) -> None:
    width = font.measure("AVA", 20).width
    base = font.text_path("AVA", 20, x=5, y=7)
    moved = font.text_path("AVA", 20, x=5, y=7, anchor=anchor)
    (bx, by), (mx, my) = _xs_ys(base), _xs_ys(moved)
    assert mx == pytest.approx([x + shift * width for x in bx])
    assert my == by


def test_text_path_anchor_accepts_the_enum(font: Font) -> None:
    assert font.text_path("A", 10, anchor=pw.TextAnchor.END) == font.text_path(
        "A", 10, anchor="end"
    )


@pytest.mark.parametrize(
    ("baseline", "shift"),
    [
        ("alphabetic", lambda f, m: 0.0),
        ("text-top", lambda f, m: m.ascent),
        ("text-bottom", lambda f, m: -m.descent),
        ("central", lambda f, m: (m.ascent - m.descent) / 2),
        ("middle", lambda f, m: f.x_height * 20 / f.units_per_em / 2),
        ("hanging", lambda f, m: 0.8 * m.ascent),
    ],
)
def test_text_path_baseline_moves_the_text_down(
    font: Font, baseline: str, shift: Callable[[Font, TextMetrics], float]
) -> None:
    m = font.measure("Hx", 20)
    expected = shift(font, m)
    base = font.text_path("Hx", 20, x=1, y=50)
    moved = font.text_path("Hx", 20, x=1, y=50, baseline=baseline)
    (bx, by), (mx, my) = _xs_ys(base), _xs_ys(moved)
    assert mx == bx
    assert my == pytest.approx([y + expected for y in by])


def test_text_path_central_centers_the_em_box(font: Font) -> None:
    m = font.measure("H", 30)
    p = font.text_path("H", 30, y=100, baseline="central")
    _, ys = _xs_ys(p)
    baseline_y = max(ys)  # "H" sits on the baseline
    top, bottom = baseline_y - m.ascent, baseline_y + m.descent
    assert (top + bottom) / 2 == pytest.approx(100)


def test_text_path_bad_anchor_or_baseline(font: Font) -> None:
    with pytest.raises(pw.ValidationError, match="anchor"):
        font.text_path("A", 10, anchor="left")  # type: ignore[arg-type]
    with pytest.raises(pw.ValidationError, match="baseline"):
        font.text_path("A", 10, baseline="top")  # type: ignore[arg-type]
