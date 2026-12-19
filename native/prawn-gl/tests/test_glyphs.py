"""The ``gl`` backend's native ``Glyphs`` op (DISPLAYLIST.md 4, "Glyphs").

Masks are computed by the polygon compute passes on per-mask canvases,
summed per label in glyph order on the GPU and blended once, so the bytes
must equal the reference's: on random Glyphs lists, on text documents, and
with the mask, accumulator, tile and buffer budgets forced small (mask
cache eviction, labels split into glyph segments and row bands, polygon
chunks split).

Run: ``uv run pytest native/prawn-gl/tests`` (after installing prawn-gl).
"""

import array
import os
import random
from collections.abc import Generator
from contextlib import contextmanager

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.backends.reference import ReferenceBackend
from prawn.geometry import Affine
from prawn.lower import DisplayList, lower
from prawn.lower.displaylist import Builder, Glyphs, PaintColumn

prawn_gl = pytest.importorskip("prawn_gl")
from prawn_gl import GLBackend, _renderer  # noqa: E402

if not GLBackend().available():
    pytest.skip(f"the gl backend is not available ({prawn_gl.probe()})", allow_module_level=True)

import strategies  # noqa: E402  # ty: ignore[import-not-found]  (tests/ is on the pytest path)

EXAMPLES = int(os.environ.get("PRAWN_GL_DIFF_EXAMPLES", "300"))
NATIVE = frozenset({"FillPolygons", "Circles", "Rects", "Glyphs"})


def reference(dl: DisplayList, w: int, h: int, *, antialias: bool = True) -> pw.Image:
    img = pw.Image(w, h)
    ReferenceBackend().render(dl, img, antialias=antialias)
    return img


def gl_render(dl: DisplayList, w: int, h: int, *, antialias: bool = True) -> pw.Image:
    img = pw.Image(w, h)
    GLBackend().render(dl, img, antialias=antialias)
    return img


@contextmanager
def shrunk(
    *,
    mask_bytes: int | None = None,
    acc_bytes: int | None = None,
    max_size: int | None = None,
    tile_pixels: int | None = None,
    max_buffer: int | None = None,
    chunk_vertices: int | None = None,
) -> Generator[None]:
    """Force small glyph budgets, tiles or buffers on the process's renderer."""
    with prawn_gl._lock:
        found = prawn_gl._ensure()
    assert not isinstance(found, str)
    r = found.renderer
    saved = (
        _renderer.GLYPH_MASK_BYTES,
        _renderer.GLYPH_ACC_BYTES,
        r.max_size,
        _renderer.TILE_PIXELS,
        r.max_buffer,
        _renderer.MAX_CHUNK_VERTICES,
    )
    try:
        if chunk_vertices is not None:
            _renderer.MAX_CHUNK_VERTICES = chunk_vertices
        if mask_bytes is not None:
            _renderer.GLYPH_MASK_BYTES = mask_bytes
        if acc_bytes is not None:
            _renderer.GLYPH_ACC_BYTES = acc_bytes
        if max_size is not None:
            r.max_size = max_size
        if tile_pixels is not None:
            _renderer.TILE_PIXELS = tile_pixels
        if max_buffer is not None:
            r.max_buffer = max_buffer
        yield
    finally:
        (
            _renderer.GLYPH_MASK_BYTES,
            _renderer.GLYPH_ACC_BYTES,
            r.max_size,
            _renderer.TILE_PIXELS,
            r.max_buffer,
            _renderer.MAX_CHUNK_VERTICES,
        ) = saved


def has_glyphs(dl: DisplayList) -> bool:
    return any(isinstance(op, Glyphs) for op in dl.decode())


def test_glyphs_is_a_native_op() -> None:
    assert "Glyphs" in GLBackend().supported_ops
    assert "Glyphs" not in GLBackend(native_ops=False).supported_ops


@settings(deadline=None, max_examples=EXAMPLES, suppress_health_check=[HealthCheck.too_slow])
@given(strategies.glyph_display_lists(), st.booleans())
def test_random_glyph_lists_render_byte_identically(
    case: tuple[DisplayList, int, int], antialias: bool
) -> None:
    dl, w, h = case
    assert gl_render(dl, w, h, antialias=antialias) == reference(dl, w, h, antialias=antialias)


@settings(deadline=None, max_examples=EXAMPLES // 3, suppress_health_check=[HealthCheck.too_slow])
@given(strategies.glyph_display_lists(), st.booleans(), st.sampled_from(["masks", "acc", "tiles"]))
def test_small_budgets_change_nothing(
    case: tuple[DisplayList, int, int], antialias: bool, budget: str
) -> None:
    """One mask per batch (cache eviction, glyph segments), one row per band, tiny tiles."""
    dl, w, h = case
    expected = reference(dl, w, h, antialias=antialias)
    small = {
        "masks": {"mask_bytes": 1},
        "acc": {"acc_bytes": 1},
        "tiles": {"max_size": 7, "tile_pixels": 7 * 3, "max_buffer": 4096},
    }[budget]
    with shrunk(**small):
        assert gl_render(dl, w, h, antialias=antialias) == expected


def labels(n: int, size: int, seed: int) -> pw.Document:
    """Short labels, some rotated, scaled or translucent, some overlapping."""
    rng = random.Random(seed)  # noqa: S311 - test data
    c = pw.Canvas(size, size, background="white")
    words = ["prawn", "Glyph", "masks", "AVWT", "fi", "0123", "Ïñö", "WWW"]
    for i in range(n):
        x, y = rng.uniform(-10, size), rng.uniform(0, size + 10)
        fill = pw.Color(
            rng.randrange(256), rng.randrange(256), rng.randrange(256), 255 - 40 * (i % 3)
        )
        text = rng.choice(words)
        if i % 5 == 0:
            with c.group(Affine.translate(x, y) @ Affine.rotate(rng.uniform(-90, 90))):
                c.text(0, 0, text, size=rng.uniform(6, 30), fill=fill)
        elif i % 7 == 0:
            with c.group(Affine.translate(x, y) @ Affine.scale(1.7, 0.6)):
                c.text(0, 0, text, size=14, fill=fill)
        else:
            c.text(x, y, text, size=rng.uniform(6, 40), fill=fill)
    return c.document


@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_text_documents_render_byte_identically(seed: int, antialias: bool) -> None:
    dl = lower(labels(60, 160, seed), supported_ops=NATIVE)
    assert has_glyphs(dl)
    assert gl_render(dl, 160, 160, antialias=antialias) == reference(
        dl, 160, 160, antialias=antialias
    )


def test_text_with_small_budgets_and_tiles() -> None:
    dl = lower(labels(80, 200, 9), supported_ops=NATIVE)
    expected = reference(dl, 200, 200)
    with shrunk(mask_bytes=1, acc_bytes=1, max_size=64, tile_pixels=64 * 50, max_buffer=1 << 16):
        assert gl_render(dl, 200, 200) == expected
    # masks rasterized in groups of a few vertices, in polygon chunks split again
    with shrunk(chunk_vertices=20, max_buffer=1 << 14):
        assert gl_render(dl, 200, 200) == expected


def wide_label(n: int, width: int) -> DisplayList:
    """One label of n glyphs spread over a wide canvas, each at a new subpixel offset."""
    b = Builder(float(width), 40.0, pw.Color(255, 255, 255))
    table = b.glyph_table(
        array.array("I", [40, 7]),
        array.array("I", [33, 9]),
        array.array("I", [2, 1]),
        array.array("I", [4, 3, 3]),
        array.array(
            "f",
            [0, 0, 39, 1, 30, 32, 2, 30, 5, 5, 20, 6, 10, 25, 0, 0, 6, 8, 1, 8],
        ),
    )
    step = max(1, 16 * (width - 40) // n)
    b.glyphs(
        table,
        PaintColumn.shared(bytes([20, 30, 160, 200])),
        0,
        array.array("I", [n]),
        array.array("I", [i % 2 for i in range(n)]),
        array.array("i", [i * step + i % 16 for i in range(n)]),
        array.array("i", [(i * 7) % 64 + 16 * (i % 3) for i in range(n)]),
    )
    return b.finish()


def test_a_wide_label_in_segments_and_bands() -> None:
    dl = wide_label(600, 3000)
    expected = reference(dl, 3000, 40)
    assert gl_render(dl, 3000, 40) == expected
    with shrunk(mask_bytes=1 << 16, acc_bytes=1 << 15):
        assert gl_render(dl, 3000, 40) == expected
    with shrunk(max_size=700, tile_pixels=700 * 9):
        assert gl_render(dl, 3000, 40) == expected


def test_repeated_renders_are_identical() -> None:
    """Masks are cached per render: a second render starts from nothing and agrees."""
    dl = lower(labels(40, 120, 4), supported_ops=NATIVE)
    first = gl_render(dl, 120, 120)
    assert gl_render(dl, 120, 120) == first == reference(dl, 120, 120)
