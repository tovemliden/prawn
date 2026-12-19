"""The glyph mask cache of prawn-rs, which keeps masks across renders.

Masks are keyed by their outline's content (hash, then a full comparison
of the contours, size, subpixel offset, rule and antialiasing), so renders
are identical with a cold and a warm cache, equal outlines from different
display lists hit, the cap holds for any list, and concurrent renders (on
the free-threaded build too) agree with sequential ones.

Run: ``uv run pytest native/prawn-rs/tests`` (after installing prawn-rs).
"""

import array
import random
import threading

import pytest

import prawn as pw
from prawn.backends.reference import ReferenceBackend
from prawn.lower import DisplayList, lower
from prawn.lower.displaylist import Builder, Glyphs, PaintColumn

prawn_rs = pytest.importorskip("prawn_rs")
from prawn_rs import RustBackend, _native  # noqa: E402

DEFAULT_CAP = 64 << 20


@pytest.fixture(autouse=True)
def fresh_cache() -> object:
    _native.mask_cache_clear()
    old = _native.set_mask_cache_budget(DEFAULT_CAP)
    yield
    _native.set_mask_cache_budget(old)
    _native.mask_cache_clear()


def labels(n: int, size: int, seed: int, dx: float = 0.0, prefix: str = "") -> pw.Document:
    rng = random.Random(seed)  # noqa: S311 - test data
    c = pw.Canvas(size, size, background="white")
    if prefix:
        c.text(3, 20, prefix, size=13, fill="black")
    words = ["prawn", "masks", "cache", "0123456789", "Hamburgefonstiv"]
    for i in range(n):
        fill = pw.Color(
            rng.randrange(200), rng.randrange(200), rng.randrange(200), 255 - 50 * (i % 2)
        )
        c.text(rng.uniform(0, size - 40) + dx, rng.uniform(10, size), rng.choice(words),
               size=rng.uniform(7, 30), fill=fill)  # fmt: skip
    return c.document


def lowered(doc: pw.Document) -> DisplayList:
    dl = lower(doc, supported_ops=RustBackend().supported_ops)
    assert any(isinstance(op, Glyphs) for op in dl.decode())
    return dl


def draw(dl: DisplayList, size: int, threads: int = 1) -> pw.Image:
    img = pw.Image(size, size)
    RustBackend(threads=threads).render(dl, img)
    return img


def reference(dl: DisplayList, size: int) -> pw.Image:
    img = pw.Image(size, size)
    ReferenceBackend().render(dl, img)
    return img


def test_cold_and_warm_renders_are_identical() -> None:
    dl = lowered(labels(40, 160, 1))
    expected = reference(dl, 160)
    assert _native.mask_cache_info()[0] == 0
    assert draw(dl, 160) == expected  # cold
    entries, nbytes, cap = _native.mask_cache_info()
    assert entries > 0
    assert 0 < nbytes <= cap == DEFAULT_CAP
    for threads in (1, 4):
        assert draw(dl, 160, threads) == expected  # warm
    assert _native.mask_cache_info()[:2] == (entries, nbytes)


def test_equal_outlines_from_another_list_hit() -> None:
    # The same labels moved by whole pixels, after other text that changes
    # the outline table's order: every mask of the second list is cached.
    a = lowered(labels(20, 200, 2))
    b = lowered(labels(20, 200, 2, dx=7.0, prefix="Zyx wvu"))
    draw(a, 200)
    entries = _native.mask_cache_info()[0]
    only_b_new = draw(b, 200)
    grown = _native.mask_cache_info()[0] - entries
    _native.mask_cache_clear()
    draw(b, 200)
    b_alone = _native.mask_cache_info()[0]
    assert 0 < grown < b_alone  # the shared labels' masks were hits
    assert only_b_new == reference(b, 200)


def test_a_small_cap_evicts_and_changes_nothing() -> None:
    dls = [lowered(labels(30, 180, seed)) for seed in range(4)]
    expected = [reference(dl, 180) for dl in dls]
    _native.set_mask_cache_budget(30_000)
    for _ in range(2):
        for dl, exp in zip(dls, expected, strict=True):
            assert draw(dl, 180, threads=2) == exp
            _, nbytes, cap = _native.mask_cache_info()
            assert cap == 30_000
            assert nbytes <= cap
    _native.set_mask_cache_budget(0)
    assert _native.mask_cache_info()[:2] == (0, 0)
    assert draw(dls[0], 180) == expected[0]
    assert _native.mask_cache_info()[:2] == (0, 0)


def test_a_hostile_list_stays_within_the_cap() -> None:
    b = Builder(1024.0, 1024.0, None)
    sides = (254.0, 200.0, 150.0, 99.5)
    xy = [v for s in sides for v in (0.0, 0.0, s, s / 3, s / 2, s)]
    table = b.glyph_table(
        array.array("I", [255] * 4),
        array.array("I", [255] * 4),
        array.array("I", [1] * 4),
        array.array("I", [3] * 4),
        array.array("f", xy),
    )
    n = 1024  # 1024 distinct 255 x 255 masks: 530 MB of values
    b.glyphs(
        table,
        PaintColumn.shared(bytes([0, 0, 0, 255])),
        0,
        array.array("I", [n // 2, n // 2]),
        array.array("I", [i % 4 for i in range(n)]),
        array.array("i", [16 * ((i * 97) % 700) + (i // 4) % 16 for i in range(n)]),
        array.array("i", [16 * ((i * 61) % 700) + (i // 64) % 16 for i in range(n)]),
    )
    dl = b.finish()
    _native.set_mask_cache_budget(16 << 20)
    for threads in (1, 4):
        img = pw.Image(1024, 1024)
        RustBackend(threads=threads).render(dl, img)
        assert _native.mask_cache_info()[1] <= 16 << 20


def test_concurrent_renders_of_different_text() -> None:
    dls = [lowered(labels(25, 150, seed)) for seed in range(8)]
    expected = [reference(dl, 150) for dl in dls]
    _native.set_mask_cache_budget(200_000)  # small: evictions race with lookups too
    errors: list[str] = []
    start = threading.Barrier(8)

    def work(i: int) -> None:
        start.wait()
        bad = [
            f"thread {i}, round {r}"
            for r in range(4)
            if draw(dls[(i + r) % 8], 150, threads=1 + (i + r) % 3) != expected[(i + r) % 8]
        ]
        errors.extend(bad)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert _native.mask_cache_info()[1] <= 200_000
