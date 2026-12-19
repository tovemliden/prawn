"""Text lowering caches kept across ``lower()`` calls (``prawn.lower.memo``).

Mask glyphs (flattened, framed glyph outlines), mask layouts and the
segment counts of shaped strings are kept process-wide, so repeated
lowering of the same or similar text skips that work. A call still
numbers its outline table by first use, so the display list of a call must
not depend on what earlier calls left in the cache: lowering with a cold
and a warm cache gives the same bytes. The cache is bounded (least
recently used entries go first) and safe to share between threads.
"""

import random
import threading
from collections.abc import Generator

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.geometry import Affine
from prawn.lower import ALL_OPS, glyphmasks, lower
from prawn.lower.memo import TEXT, Memo

WORDS = ["prawn", "label 12", "AVWT", "0.25", "Hamburgefonstiv", "fi fl", "Ïñö", "x", " "]


@pytest.fixture(autouse=True)
def cold() -> Generator[None]:
    TEXT.clear()
    old = TEXT.set_cap(TEXT.cap)
    yield
    TEXT.set_cap(old)
    TEXT.clear()


def document(seed: int, n: int = 30, size: int = 300) -> pw.Document:
    """Labels at random positions, sizes, colors and transforms."""
    rng = random.Random(seed)  # noqa: S311 - test data
    c = pw.Canvas(size, size, background="white")
    for i in range(n):
        x, y = rng.uniform(-20, size), rng.uniform(0, size + 20)
        text = rng.choice(WORDS)
        fill = pw.Color(rng.randrange(256), 0, 0, 255)
        kind = i % 6
        if kind == 0:
            with c.group(Affine.translate(x, y) @ Affine.rotate(rng.uniform(-180, 180))):
                c.text(0, 0, text, size=rng.uniform(5, 40), fill=fill)
        elif kind == 1:
            with c.group(Affine.translate(x, y) @ Affine.scale(rng.uniform(0.3, 3), 0.7)):
                c.text(0, 0, text, size=12, fill=fill)
        elif kind == 2:
            c.texts([x, x + 3.5], [y, y + 17.25], [text, text[::-1]], size=11, fill=fill)
        else:
            c.text(x, y, text, size=rng.choice([9, 11, 12.5, rng.uniform(6, 60)]), fill=fill)
    return c.document


def lowered(d: pw.Document, **kw: object) -> bytes:
    return lower(d, **kw).to_bytes()  # ty: ignore[invalid-argument-type]


def test_a_warm_cache_gives_the_same_display_list() -> None:
    d = document(1)
    cold = lowered(d)
    assert TEXT.info()[0] > 0
    assert lowered(d) == cold
    for seed in (2, 3):
        lowered(document(seed))
    assert lowered(d) == cold
    fallback = ALL_OPS - {"Glyphs"}
    warm = lowered(d, supported_ops=fallback)
    TEXT.clear()
    assert lowered(d, supported_ops=fallback) == warm


@settings(deadline=None, max_examples=40)
@given(st.lists(st.integers(0, 10_000), min_size=2, max_size=4))
def test_any_history_gives_the_cold_display_list(seeds: list[int]) -> None:
    """Whatever earlier calls cached (other strings, faces, glyph orders), a
    call numbers its outlines by its own first use."""
    docs = [document(s, n=12, size=200) for s in seeds]
    TEXT.clear()
    expected = [lowered(d) for d in docs]
    for i, d in enumerate(docs):
        TEXT.clear()
        assert lowered(d) == expected[i]
    TEXT.clear()
    for d, e in reversed(list(zip(docs, expected, strict=True))):
        assert lowered(d) == e


def test_a_warm_call_does_not_lay_out_or_flatten_again(monkeypatch: pytest.MonkeyPatch) -> None:
    d = document(4)
    cold = lowered(d)

    def fail(*args: object) -> None:
        raise AssertionError("not cached")

    monkeypatch.setattr(glyphmasks, "_layout", fail)
    monkeypatch.setattr(glyphmasks, "_mask_glyph", fail)
    assert lowered(d) == cold


def test_equal_strings_hit_across_documents() -> None:
    c = pw.Canvas(100, 50)
    c.text(5, 20, "prawn", size=12, fill="black")
    lowered(c.document)
    entries = TEXT.info()[0]
    c = pw.Canvas(400, 80)
    c.text(55.5, 70.25, "prawn", size=12, fill="navy")
    lowered(c.document)
    assert TEXT.info()[0] == entries


def test_the_cap_holds_and_changes_nothing() -> None:
    docs = [document(s) for s in range(5)]
    expected = [lowered(d) for d in docs]
    TEXT.clear()
    TEXT.set_cap(20_000)
    for _ in range(2):
        for d, e in zip(docs, expected, strict=True):
            assert lowered(d) == e
            assert TEXT.info()[1] <= 20_000
    TEXT.set_cap(0)
    assert TEXT.info()[:2] == (0, 0)
    assert lowered(docs[0]) == expected[0]
    assert TEXT.info()[:2] == (0, 0)


def test_many_distinct_strings_stay_within_the_cap() -> None:
    TEXT.set_cap(100_000)
    c = pw.Canvas(1000, 1000)
    c.texts(
        [float(i % 900) for i in range(3000)],
        [float(i // 3 % 990) for i in range(3000)],
        [f"label {i * 7919}" for i in range(3000)],
        size=9,
        fill="black",
    )
    lowered(c.document)
    entries, nbytes, cap = TEXT.info()
    assert cap == 100_000
    assert 0 < nbytes <= cap
    assert entries < 3000


def test_concurrent_lowering_agrees_with_sequential() -> None:
    docs = [document(s, n=15, size=200) for s in range(8)]
    expected = [lowered(d) for d in docs]
    TEXT.clear()
    TEXT.set_cap(30_000)  # small: evictions race with lookups too
    errors: list[str] = []
    start = threading.Barrier(8)

    def work(i: int) -> None:
        start.wait()
        bad = [
            f"thread {i}, round {r}"
            for r in range(5)
            if lowered(docs[(i + r) % 8]) != expected[(i + r) % 8]
        ]
        errors.extend(bad)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert TEXT.info()[1] <= 30_000


# --- the cache itself ---


def test_least_recently_used_entries_go_first() -> None:
    m = Memo(100)
    m.put("a", 1, 40)
    m.put("b", 2, 40)
    assert m.get("a") == 1  # b is now the oldest
    m.put("c", 3, 40)
    assert m.get("b") is None
    assert (m.get("a"), m.get("c")) == (1, 3)
    assert m.info() == (2, 80, 100)
    m.put("huge", 4, 101)  # larger than the cap: never kept
    assert m.get("huge") is None
    assert m.info() == (2, 80, 100)


def test_replacing_an_entry_recharges_it() -> None:
    m = Memo(100)
    m.put("a", 1, 30)
    m.put("a", 2, 50)
    assert m.get("a") == 2
    assert m.info() == (1, 50, 100)
    assert m.set_cap(40) == 100
    assert m.info() == (0, 0, 40)


@pytest.mark.parametrize("cap", [-1, 1.5, "1"])
def test_the_cap_is_a_non_negative_int(cap: object) -> None:
    with pytest.raises(ValueError, match="cap"):
        Memo(cap)  # ty: ignore[invalid-argument-type]
