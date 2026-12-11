"""Python-level tests of the ``rust`` backend (prawn-rs).

The conformance suite and the raster properties in the main test tree run
against every installed backend, this one included. These tests cover what
is specific to it: registration, agreement with the reference byte for
byte, rejection of malformed display lists (exactly the inputs
``DisplayList.validate`` rejects), thread count invariance, concurrent
renders on free-threaded Python, and the GIL being released while it renders.

Run: ``uv run pytest native/prawn-rs/tests`` (after installing prawn-rs, see
native/prawn-rs/README.md).
"""

import array
import random
import struct
import sys
import threading
import time

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
import strategies  # ty: ignore[import-not-found]  (tests/ is on the pytest path)
from prawn.backends.reference import ReferenceBackend
from prawn.font import FontError
from prawn.lower import ALL_OPS, DisplayList, DisplayListError, lower

prawn_rs = pytest.importorskip("prawn_rs")
from prawn_rs import RustBackend, _native  # noqa: E402


def scene(size: int = 96, n: int = 40, seed: int = 1) -> pw.Document:
    """Every op kind, layers, a background, translucent paint and crossings."""
    rng = random.Random(seed)  # noqa: S311 - test data
    c = pw.Canvas(size, size, background=pw.Color(250, 248, 240))
    xs = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    ys = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    rs = array.array("d", [rng.uniform(0.3, 9) for _ in range(n)])
    c.circles(cx=xs, cy=ys, r=rs, fill=pw.Color(30, 90, 200, 140), stroke="black", stroke_width=1)
    c.rects(x=ys, y=xs, w=rs, h=rs, fill=pw.Color(200, 60, 20, 170))
    c.lines(x1=xs, y1=ys, x2=ys, y2=xs, stroke=pw.Stroke(pw.Color(0, 120, 0, 200), width=1.5))
    with c.group(opacity=0.6):
        c.polygon(
            [(10, 10), (size - 10, 30), (20, size - 5), (size - 5, size - 20)],
            fill="purple",
            fill_rule="evenodd",
        )
        c.circle(size / 2, size / 2, size / 3, fill="orange")
    c.polylines(
        x=xs,
        y=ys,
        counts=[4] * (n // 4),
        stroke=pw.Stroke(pw.Color(0, 0, 0, 220), width=2.5, join="round", cap="round"),
    )
    return c.document


# --- registration ---


def test_the_backend_is_registered_and_available() -> None:
    assert "rust" in pw.backends.available()
    be = pw.backends.get("rust")
    assert isinstance(be, RustBackend)
    assert be.available()
    assert be.supported_ops == ALL_OPS
    assert RustBackend(native_ops=False).supported_ops == {"FillPolygons"}


def test_the_module_does_not_reenable_the_gil() -> None:
    # On free-threaded builds an extension that does not declare
    # Py_mod_gil = Py_MOD_GIL_NOT_USED turns the GIL back on at import.
    if hasattr(sys, "_is_gil_enabled") and sysconfig_free_threaded():
        assert not sys._is_gil_enabled()


def sysconfig_free_threaded() -> bool:
    import sysconfig

    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@pytest.mark.parametrize("threads", [0, -1, 1.5, True, "2"])
def test_bad_thread_counts_are_rejected(threads: object) -> None:
    with pytest.raises(ValueError, match="threads"):
        RustBackend(threads=threads)  # ty: ignore[invalid-argument-type]


# --- agreement with the reference ---


@pytest.mark.parametrize("antialias", [True, False])
def test_fallback_rendering_is_byte_identical_to_the_reference(antialias: bool) -> None:
    doc = scene()
    dl = lower(doc, supported_ops=frozenset({"FillPolygons"}))
    ref = pw.Image(96, 96)
    ReferenceBackend().render(dl, ref, antialias=antialias)
    out = pw.Image(96, 96)
    RustBackend().render(dl, out, antialias=antialias)
    assert out == ref


@pytest.mark.parametrize("antialias", [True, False])
def test_native_ops_match_the_reference(antialias: bool) -> None:
    doc = scene()
    ref = pw.render(doc, backend="reference", antialias=antialias)
    # Circles and Rects are exact ports: identical bytes without lines.
    no_lines = lower(doc, supported_ops=frozenset({"FillPolygons", "Circles", "Rects"}))
    out = pw.Image(96, 96)
    RustBackend().render(no_lines, out, antialias=antialias)
    assert out == ref
    # Native Lines and Polylines stroke in device space instead of user
    # space (float rounding apart, the same pieces): within one step.
    out = pw.render(doc, backend="rust", antialias=antialias)
    assert max(abs(a - b) for a, b in zip(out.data, ref.data, strict=True)) <= 1


def test_the_target_is_composited_over_not_replaced() -> None:
    doc = scene()
    dl = lower(doc, supported_ops=ALL_OPS)
    base = pw.Image(96, 96)
    base.fill(pw.Color(10, 200, 30, 128))
    a, b = base.copy(), base.copy()
    ReferenceBackend().render(lower(doc, supported_ops=ReferenceBackend().supported_ops), a)
    RustBackend().render(dl, b)
    assert max(abs(x - y) for x, y in zip(a.data, b.data, strict=True)) <= 1


@pytest.mark.filterwarnings("ignore::prawn.font.MissingGlyphWarning")
@settings(deadline=None, max_examples=80, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.builds(
        pw.Document,
        st.floats(0.5, 24.0),
        st.floats(0.5, 18.0),
        children=st.lists(strategies.nodes(max_leaves=6), max_size=3),
        background=st.one_of(st.none(), strategies.colors()),
        view_box=st.one_of(st.none(), strategies.bboxes(positive=True)),
    ),
    st.booleans(),
)
def test_random_documents_render_like_the_reference(doc: pw.Document, antialias: bool) -> None:
    fallback = frozenset({"FillPolygons"})
    with pw.Limits(max_lowered_vertices=20_000).use():
        try:
            dl = lower(doc, supported_ops=fallback)
            native = lower(doc, supported_ops=ALL_OPS)
        except DisplayListError, FontError:
            return  # over the vertex budget, or text in an unregistered font family
    w, h = -int(-doc.width // 1), -int(-doc.height // 1)
    ref, out = pw.Image(w, h), pw.Image(w, h)
    ReferenceBackend().render(dl, ref, antialias=antialias)
    RustBackend(threads=3).render(dl, out, antialias=antialias)
    assert out == ref
    out2 = pw.Image(w, h)
    RustBackend().render(native, out2, antialias=antialias)
    # (native lines and polylines may differ by float rounding; the
    # conformance suite holds them to the golden tolerance)
    assert max((abs(a - b) for a, b in zip(out2.data, ref.data, strict=True)), default=0) <= 8


@pytest.mark.parametrize("threads", [1, 2, 3, 7, None])
def test_output_does_not_depend_on_the_thread_count(threads: int | None) -> None:
    doc = scene(size=200, n=300, seed=3)
    one = pw.render(doc, backend=RustBackend(threads=1))
    assert pw.render(doc, backend=RustBackend(threads=threads)) == one


# --- malformed display lists ---


def valid_list() -> DisplayList:
    return lower(scene(size=32, n=8), supported_ops=ALL_OPS)


def rust_accepts(data: bytes) -> bool:
    try:
        _native.validate_bytes(data)
    except DisplayListError:
        return False
    return True


def python_accepts(data: bytes) -> bool:
    try:
        DisplayList.from_bytes(data)
    except DisplayListError:
        return False
    return True


def test_the_serialized_list_is_accepted() -> None:
    dl = valid_list()
    assert _native.validate_bytes(dl.to_bytes()) == len(dl.decode())


@settings(deadline=None, max_examples=400)
@given(st.data())
def test_mutated_lists_are_accepted_exactly_when_python_accepts_them(data: st.DataObject) -> None:
    raw = bytearray(valid_list().to_bytes())
    for _ in range(data.draw(st.integers(1, 3))):
        i = data.draw(st.integers(0, len(raw) - 1))
        if data.draw(st.booleans()):
            raw[i] = data.draw(st.integers(0, 255))
        else:
            word = data.draw(
                st.sampled_from([0, 1, 2, 3, 0xFFFFFFFF, 0x7F800000, 0x7FC00000, 0x3F800000])
            )
            j = min(i & ~3, len(raw) - 4)
            raw[j : j + 4] = struct.pack("<I", word)
    blob = bytes(raw)
    assert rust_accepts(blob) == python_accepts(blob)


def test_truncated_and_extended_lists_are_rejected() -> None:
    blob = valid_list().to_bytes()
    for cut in (0, 10, 63, 64, len(blob) - 1):
        assert not rust_accepts(blob[:cut])
    assert not rust_accepts(blob + b"\0")


def broken(**changes: object) -> DisplayList:
    dl = valid_list()
    for name, value in changes.items():
        setattr(dl, name, value)
    return dl


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"f32": array.array("d", [1.0])}, "f32 section has element format"),
        ({"ops": array.array("H", [1, 2])}, "ops section has element format"),
        ({"u8": "not a buffer"}, "u8 section is a str"),
        ({"u32": memoryview(bytes(8)).cast("I", (1, 2))}, "u32 section has element format"),
        ({"n_ops": 10**30}, "header says"),
        ({"n_ops": -1}, "header says"),
        ({"width": float("nan")}, "bad size"),
        ({"height": 0.0}, "bad size"),
        ({"ops": array.array("I", [3, 10, 0xFFFFFFFF, 0, 0, 0, 0, 0, 0, 0])}, "exceeds the pool"),
        ({"ops": array.array("I", [77, 2])}, "unknown opcode"),
        ({"ops": array.array("I", [2, 2])}, "LayerEnd without LayerBegin"),
        ({"f32": array.array("f", [float("inf")] * 4)}, "non-finite"),
    ],
)
def test_malformed_lists_raise_display_list_error(changes: dict[str, object], message: str) -> None:
    dl = broken(**changes)
    with pytest.raises(DisplayListError, match=message):
        RustBackend().render(dl, pw.Image(32, 32))
    with pytest.raises(DisplayListError):
        dl.validate()


def test_the_target_must_be_an_image() -> None:
    with pytest.raises(TypeError):
        RustBackend().render(valid_list(), bytearray(32 * 32 * 4))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="target"):
        _native.render("scalar", 4.0, 4.0, None, 0, *empty_sections(), bytes(64), 4, 4)
    with pytest.raises(ValueError, match="target"):
        _native.render("scalar", 4.0, 4.0, None, 0, *empty_sections(), bytearray(63), 4, 4)


def empty_sections() -> tuple[array.array[int], array.array[float], array.array[int], bytearray]:
    return array.array("I"), array.array("f"), array.array("I"), bytearray()


def test_an_unknown_kernel_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown kernel"):
        _native.render("mmx", 4.0, 4.0, None, 0, *empty_sections(), bytearray(64), 4, 4)
    assert "scalar" in _native.kernels()


# --- threads ---


def test_concurrent_renders_agree_with_sequential_ones() -> None:
    docs = [scene(size=120, n=120, seed=s) for s in range(8)]
    lists = [lower(d, supported_ops=ALL_OPS) for d in docs]
    expected = []
    for dl in lists:
        img = pw.Image(120, 120)
        RustBackend(threads=1).render(dl, img)
        expected.append(img)
    barrier = threading.Barrier(len(lists))
    results: list[pw.Image | None] = [None] * len(lists)

    def work(i: int) -> None:
        barrier.wait()
        for _ in range(5):
            img = pw.Image(120, 120)
            # the same list object is rendered from several threads at once
            RustBackend(threads=2).render(lists[i % 4 + (0 if i < 4 else 4)], img)
            results[i] = img

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(lists))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, img in enumerate(results):
        assert img == expected[i % 4 + (0 if i < 4 else 4)]


def test_mutating_the_sections_during_renders_never_crashes() -> None:
    # The backend copies the sections before validating them, so another
    # thread scribbling over them gives an error or an image, never UB.
    dl = lower(scene(size=64, n=64), supported_ops=ALL_OPS)
    stop = threading.Event()
    ops_len, u32_len, u8_len = len(dl.ops), len(dl.u32), len(dl.u8)

    def scribble() -> None:
        rng = random.Random(7)  # noqa: S311 - test data
        while not stop.is_set():
            dl.ops[rng.randrange(ops_len)] = rng.choice([0, 1, 7, 0xFFFFFFFF])
            if u32_len:
                dl.u32[rng.randrange(u32_len)] = rng.choice([0, 3, 0xFFFFFFFF])
            if u8_len:
                dl.u8[rng.randrange(u8_len)] = rng.randrange(256)

    writer = threading.Thread(target=scribble)
    writer.start()
    try:
        outcomes = set()
        for _ in range(200):
            try:
                RustBackend(threads=2).render(dl, pw.Image(64, 64))
                outcomes.add("ok")
            except DisplayListError:
                outcomes.add("error")
    finally:
        stop.set()
        writer.join()
    assert outcomes


def test_rendering_releases_the_gil() -> None:
    # A busy Python loop keeps running while another thread renders: with
    # the GIL held for the whole render it would stall for its duration.
    doc = scene(size=900, n=6000, seed=5)
    dl = lower(doc, supported_ops=ALL_OPS)
    be = RustBackend(threads=1)
    t0 = time.perf_counter()
    be.render(dl, pw.Image(900, 900))
    duration = time.perf_counter() - t0
    if duration < 0.05:
        pytest.skip(f"render too fast to observe ({duration * 1e3:.1f} ms)")
    done = threading.Event()

    def work() -> None:
        be.render(dl, pw.Image(900, 900))
        done.set()

    t = threading.Thread(target=work)
    t.start()
    ticks = 0
    longest = 0.0
    last = time.perf_counter()
    while not done.is_set():
        ticks += 1
        now = time.perf_counter()
        longest = max(longest, now - last)
        last = now
    t.join()
    assert ticks > 1000
    assert longest < duration / 2, (longest, duration)
