"""Fonts are shared between threads (free-threaded Python): caches must be safe."""

import threading
from concurrent.futures import ThreadPoolExecutor

from fontbuild import BUNDLED, OTF

from prawn.font import Font

TEXT = "Hello, Wörld! office AV To Δt = 3.2 ms Привет"


def _work(font: Font) -> tuple[object, ...]:
    out = []
    for _ in range(5):
        out.append(font.shape(TEXT))
        out.append(font.measure(TEXT, 12))
        out.append(font.text_path(TEXT, 12))
        out.extend(font.glyph_outline(g) for g in range(0, 200, 7))
    return tuple(out)


def test_concurrent_use_of_fresh_fonts() -> None:
    for data in (BUNDLED, OTF):
        font = Font.load(data)  # cold caches: threads race to fill them
        barrier = threading.Barrier(8)

        def job(
            _: int, font: Font = font, barrier: threading.Barrier = barrier
        ) -> tuple[object, ...]:
            barrier.wait()
            return _work(font)

        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(job, range(8)))
        assert all(r == results[0] for r in results)


def test_concurrent_default_font() -> None:
    with ThreadPoolExecutor(8) as ex:
        fonts = list(ex.map(lambda _: Font.default(), range(32)))
    assert all(f is fonts[0] for f in fonts)
