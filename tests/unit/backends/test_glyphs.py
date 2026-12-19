"""The reference backend's ``Glyphs`` op (DISPLAYLIST.md 4, "Glyphs").

The oracle here shares no code with the reference: every glyph mask is the
exact area (``oracle.polygon_coverage``) or center sample of its outline
placed at its subpixel offset in the mask's own frame, masks are summed per
label in glyph order, clamped to 1 and blended once with the rounding rule
of DESIGN.md 6, written out again below.
"""

import array
import math

import pytest
from hypothesis import HealthCheck, given, settings
from oracle import polygon_coverage, polygon_sampled

import prawn as pw
from prawn.backends.reference import ReferenceBackend
from prawn.lower.displaylist import Builder, DisplayList, Glyphs, PaintColumn
from strategies import glyph_display_lists

EPS = 1e-9
SQUARE = [0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0]


def blend(px: bytearray, o: int, rgba: bytes, cov: float) -> None:
    if cov <= EPS or rgba[3] == 0:
        return
    if cov >= 1.0 - EPS:
        cov = 1.0
    a = rgba[3] / 255 * cov
    for c, s in enumerate((rgba[0], rgba[1], rgba[2], 255)):
        px[o + c] = math.floor(s * a + px[o + c] * (1.0 - a) + 0.5)


def mask(op: Glyphs, k: int, sub: int, aa: bool) -> list[float]:
    """The mask of outline k at subpixel offset ``sub`` (0..255), by the oracle."""
    c0, v0 = op.outline_starts()[k]
    w, h = op.widths[k], op.heights[k]
    fx, fy = (sub & 15) / 16, (sub >> 4) / 16
    contours = []
    v = v0
    for c in range(c0, c0 + op.contours[k]):
        n = op.contour_counts[c]
        xy = op.xy[2 * v : 2 * (v + n)]
        contours.append([xy[i] + (fx if i % 2 == 0 else fy) for i in range(2 * n)])
        v += n
    cover = polygon_coverage if aa else polygon_sampled
    cov = cover(contours, op.rule == "evenodd", w, h)
    return [0.0 if c <= EPS else (1.0 if c >= 1.0 - EPS else c) for c in cov]


def oracle(dl: DisplayList, width: int, height: int, aa: bool) -> bytes:
    """Render a list of Glyphs ops (no background, no other ops) the specified way."""
    px = bytearray(4 * width * height)
    for op in dl.decode():
        assert isinstance(op, Glyphs)
        g = 0
        for i, n in enumerate(op.label_glyphs):
            acc: dict[tuple[int, int], float] = {}
            for j in range(g, g + n):
                k, x16, y16 = op.outline[j], op.x16[j], op.y16[j]
                m = mask(op, k, (x16 & 15) | (y16 & 15) << 4, aa)
                w = op.widths[k]
                for idx, c in enumerate(m):
                    x, y = (x16 >> 4) + idx % w, (y16 >> 4) + idx // w
                    if 0 <= x < width and 0 <= y < height:
                        acc[(x, y)] = acc.get((x, y), 0.0) + c
            g += n
            rgba = op.colors.color(i)
            assert rgba is not None
            for (x, y), c in acc.items():
                blend(px, 4 * (y * width + x), rgba, min(c, 1.0))
    return bytes(px)


def one_op(
    outlines: list[tuple[int, int, list[list[float]]]],
    labels: list[list[tuple[int, int, int]]],
    rgba: bytes = bytes((20, 40, 200, 255)),
    rule: int = 0,
    size: tuple[int, int] = (24, 16),
) -> DisplayList:
    b = Builder(float(size[0]), float(size[1]), None)
    table = b.glyph_table(
        array.array("I", [o[0] for o in outlines]),
        array.array("I", [o[1] for o in outlines]),
        array.array("I", [len(o[2]) for o in outlines]),
        array.array("I", [len(c) // 2 for o in outlines for c in o[2]]),
        array.array("f", [v for o in outlines for c in o[2] for v in c]),
    )
    flat = [g for label in labels for g in label]
    b.glyphs(
        table,
        PaintColumn.shared(rgba),
        rule,
        array.array("I", [len(label) for label in labels]),
        array.array("I", [g[0] for g in flat]),
        array.array("i", [g[1] for g in flat]),
        array.array("i", [g[2] for g in flat]),
    )
    return b.finish()


def render(dl: DisplayList, size: tuple[int, int], aa: bool = True, threads: int = 1) -> bytes:
    img = pw.Image(*size)
    ReferenceBackend(threads=threads).render(dl, img, antialias=aa)
    return bytes(img.data)


def close(a: bytes, b: bytes) -> bool:
    """Within one level: the oracle's exact areas round differently at ties."""
    return max(abs(p - q) for p, q in zip(a, b, strict=True)) <= 1


def alpha(img: bytes, width: int, x: int, y: int) -> int:
    return img[4 * (y * width + x) + 3]


def test_the_reference_declares_glyphs() -> None:
    assert "Glyphs" in ReferenceBackend().supported_ops
    assert "Glyphs" not in ReferenceBackend(native_ops=False).supported_ops


def test_a_subpixel_offset_moves_the_square() -> None:
    dl = one_op([(3, 3, [SQUARE])], [[(0, 16 * 4 + 8, 16 * 2)]])
    img = render(dl, (24, 16))
    # x in [4.5, 6.5]: columns 4 and 6 half covered, 5 fully; rows 2 and 3 fully
    assert [alpha(img, 24, x, 2) for x in range(3, 8)] == [0, 128, 255, 128, 0]
    assert [alpha(img, 24, 5, y) for y in range(1, 5)] == [0, 255, 255, 0]


def test_masks_do_not_depend_on_the_integer_position() -> None:
    tri = [0.25, 0.0, 3.0, 1.5, 0.7, 2.9]
    for sub in (0, 5, 15):
        a = render(one_op([(4, 4, [tri])], [[(0, 16 * 1 + sub, 16 * 2 + sub)]]), (24, 16))
        b = render(one_op([(4, 4, [tri])], [[(0, 16 * 13 + sub, 16 * 9 + sub)]]), (24, 16))
        for y in range(2, 6):
            for x in range(1, 5):
                o, p = 4 * (y * 24 + x), 4 * ((y + 7) * 24 + x + 12)
                assert a[o : o + 4] == b[p : p + 4]
        assert sum(a) == sum(b)


def test_overlapping_glyphs_of_a_label_are_one_paint() -> None:
    half = bytes((0, 0, 0, 128))
    one_label = one_op([(3, 3, [SQUARE])], [[(0, 32, 32), (0, 32, 32)]], half)
    two_labels = one_op([(3, 3, [SQUARE])], [[(0, 32, 32)], [(0, 32, 32)]], half)
    assert alpha(render(one_label, (24, 16)), 24, 2, 2) == 128  # clamped sum, blended once
    assert alpha(render(two_labels, (24, 16)), 24, 2, 2) == 192  # two paints


def test_neighbouring_glyphs_add_up_in_a_shared_pixel() -> None:
    # Two unit squares at x = 2.25 and x = 3.25: pixel 3 is 0.75 + 0.25 = 1.
    unit = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    dl = one_op([(2, 2, [unit])], [[(0, 16 * 2 + 4, 16), (0, 16 * 3 + 4, 16)]])
    img = render(dl, (24, 16))
    assert [alpha(img, 24, x, 1) for x in range(1, 6)] == [0, 191, 255, 64, 0]


def test_glyphs_off_the_canvas_are_clipped() -> None:
    tri = [0.0, 0.0, 6.0, 0.5, 2.0, 5.0]
    for x16, y16 in ((-40, 3), (16 * 21 + 3, -50), (-16 * 7, 0), (16 * 30, 16 * 3)):
        dl = one_op([(7, 6, [tri])], [[(0, x16, y16)]])
        assert close(render(dl, (24, 16)), oracle(dl, 24, 16, True))


@pytest.mark.parametrize("antialias", [True, False])
def test_evenodd_glyphs(antialias: bool) -> None:
    ring = [[0.0, 0.0, 5.0, 0.0, 5.0, 5.0, 0.0, 5.0], [1.0, 1.0, 4.0, 1.0, 4.0, 4.0, 1.0, 4.0]]
    flat = one_op([(6, 6, ring)], [[(0, 37, 21)]], rule=1)
    ops = flat.decode()
    assert [type(op) for op in ops] == [Glyphs]
    plain = render(flat, (24, 16), antialias)
    assert close(plain, oracle(flat, 24, 16, antialias))
    assert alpha(plain, 24, 4, 3) == 0  # the hole


@pytest.mark.filterwarnings("ignore::hypothesis.errors.NonInteractiveExampleWarning")
@settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])
@given(glyph_display_lists())
def test_random_glyph_lists_match_the_oracle_and_are_band_invariant(
    case: tuple[DisplayList, int, int],
) -> None:
    dl, width, height = case
    for aa in (True, False):
        one = render(dl, (width, height), aa)
        assert render(dl, (width, height), aa, threads=3) == one
        if all(isinstance(op, Glyphs) for op in dl.decode()) and dl.background is None:
            expected = oracle(dl, width, height, aa)
            assert close(one, expected)
