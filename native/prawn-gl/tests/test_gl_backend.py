"""Python-level tests of the ``gl`` backend (prawn-gl).

The conformance suite and the raster properties in the main test tree run
against every available backend, this one included. These tests cover what
is specific to it: registration, byte-for-byte agreement with the reference
(documents, fallback mode, aliased rendering, compositing onto a target),
tiling and buffer splitting (forced small), deep layers, rejection of
malformed display lists (exactly what ``DisplayList.validate`` rejects),
and concurrent renders. ``test_availability.py`` covers machines without
EGL/GL; ``test_differential.py`` hostile raw display lists.

Run: ``uv run pytest native/prawn-gl/tests`` (after installing prawn-gl,
see native/prawn-gl/README.md).
"""

import array
import random
import struct
import threading
from collections.abc import Generator
from contextlib import contextmanager

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.backends.reference import ReferenceBackend
from prawn.lower import ALL_OPS, DisplayList, DisplayListError, lower
from prawn.lower.displaylist import Builder, FillBatch, PaintColumn

prawn_gl = pytest.importorskip("prawn_gl")
from prawn_gl import GLBackend, _renderer  # noqa: E402

if not GLBackend().available():
    pytest.skip(f"the gl backend is not available ({prawn_gl.probe()})", allow_module_level=True)

NATIVE = frozenset({"FillPolygons", "Circles", "Rects", "Glyphs"})


def scene(size: int = 96, n: int = 40, seed: int = 1) -> pw.Document:
    """Every op kind, layers, a background, translucent paint and crossings."""
    rng = random.Random(seed)  # noqa: S311 - test data
    c = pw.Canvas(size, size, background=pw.Color(250, 248, 240))
    xs = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    ys = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    rs = array.array("d", [rng.uniform(0.3, 9) for _ in range(n)])
    c.circles(cx=xs, cy=ys, r=rs, fill=pw.Color(30, 90, 200, 140), stroke="black", stroke_width=1)
    c.rects(x=ys, y=xs, w=rs, h=rs, fill=pw.Color(200, 60, 20, 170), stroke="navy")
    c.lines(x1=xs, y1=ys, x2=ys, y2=xs, stroke=pw.Stroke(pw.Color(0, 120, 0, 200), width=1.5))
    with c.group(opacity=0.6):
        c.polygon(
            [(10, 10), (size - 10, 30), (20, size - 5), (size - 5, size - 20)],
            fill="purple",
            fill_rule="evenodd",
        )
        c.circle(size / 2, size / 2, size / 3, fill="orange")
        with c.group(opacity=0.5):
            c.rect(5, 5, size / 2, size / 3, fill="teal", stroke="red", stroke_width=3)
            c.text(4, size - 8, "Hello GL", size=14, fill="black")
    k = 4 * (n // 4)
    c.polylines(
        x=xs[:k],
        y=ys[:k],
        counts=[4] * (n // 4),
        stroke=pw.Stroke(pw.Color(0, 0, 0, 220), width=2.5, join="round", cap="round"),
    )
    return c.document


def reference(dl: DisplayList, w: int, h: int, *, antialias: bool = True) -> pw.Image:
    img = pw.Image(w, h)
    ReferenceBackend().render(dl, img, antialias=antialias)
    return img


def gl_render(dl: DisplayList, w: int, h: int, *, antialias: bool = True) -> pw.Image:
    img = pw.Image(w, h)
    GLBackend().render(dl, img, antialias=antialias)
    return img


# --- registration ---


def test_the_backend_is_registered_and_available() -> None:
    assert "gl" in pw.backends.available()
    be = pw.backends.get("gl")
    assert isinstance(be, GLBackend)
    assert be.name == "gl"
    assert be.supported_ops == NATIVE
    assert GLBackend(native_ops=False).supported_ops == {"FillPolygons"}
    assert repr(GLBackend(native_ops=False)) == "GLBackend(native_ops=False)"
    assert isinstance(be, pw.backends.Backend)


def test_gl_is_listed_first() -> None:
    assert pw.backends.available()[0] == "gl"


@pytest.mark.parametrize(
    ("renderer", "software"),
    [
        ("llvmpipe (LLVM 20.1.2, 256 bits)", True),
        ("softpipe", True),
        ("Software Rasterizer", True),
        ("swrast", True),
        ("zink Vulkan 1.3(llvmpipe (LLVM 15.0.7, 256 bits) (MESA_LLVMPIPE))", True),
        ("zink Vulkan 1.3(lavapipe)", True),
        ("D3D12 (Microsoft Basic Render Driver)", True),
        ("", True),  # unknown: assume the slow path
        ("AMD Radeon RX 7900 XTX (radeonsi, navi31, LLVM 19.1.1, DRM 3.59)", False),
        ("Mesa Intel(R) Graphics (RPL-S)", False),
        ("NVIDIA GeForce RTX 4090/PCIe/SSE2", False),
        ("zink Vulkan 1.3(NVIDIA GeForce RTX 3060 (NVIDIA_PROPRIETARY))", False),
    ],
)
def test_software_renderers_are_recognised(renderer: str, software: bool) -> None:
    assert _renderer.is_software_renderer(renderer) is software


def test_hardware_accelerated_follows_the_gl_renderer() -> None:
    name = prawn_gl.probe().split(" | ")[0]
    assert GLBackend().hardware_accelerated() is (not _renderer.is_software_renderer(name))


def test_auto_takes_gl_only_on_hardware() -> None:
    # DESIGN.md 7.1: software gl (llvmpipe) is 1.7-20x slower than rust, so
    # auto puts it after the CPU backends and just before reference.
    order = pw.backends.available()
    auto = pw.backends.get("auto").name
    if GLBackend().hardware_accelerated():
        assert auto == "gl"
    else:
        cpu = [n for n in ("rust-avx512", "rust") if n in order]
        assert auto == (cpu[0] if cpu else "gl")


def test_probe_describes_the_setup() -> None:
    text = prawn_gl.probe()
    assert "OpenGL" in text
    assert not text.startswith("unavailable")


@pytest.mark.parametrize("value", [1, None, "yes"])
def test_native_ops_must_be_a_bool(value: object) -> None:
    with pytest.raises(ValueError, match="native_ops"):
        GLBackend(native_ops=value)  # ty: ignore[invalid-argument-type]


# --- agreement with the reference ---


@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("ops", [NATIVE, frozenset({"FillPolygons"}), ALL_OPS - {"Lines"}])
def test_documents_render_byte_identically(antialias: bool, ops: frozenset[str]) -> None:
    doc = scene()
    dl = lower(doc, supported_ops=ops & NATIVE)
    assert gl_render(dl, 96, 96, antialias=antialias) == reference(dl, 96, 96, antialias=antialias)


def test_render_through_the_public_api() -> None:
    doc = scene(size=64, n=30, seed=3)
    assert pw.render(doc, backend="gl") == pw.render(doc, backend="reference")


def test_the_target_is_composited_over_not_replaced() -> None:
    dl = lower(scene(size=48, n=12), supported_ops=NATIVE)
    base = pw.Image(48, 48)
    base.fill(pw.Color(10, 200, 30, 90))
    a, b = base.copy(), base.copy()
    ReferenceBackend().render(dl, a)
    GLBackend().render(dl, b)
    assert a == b


def test_canvas_larger_than_the_display_list() -> None:
    dl = lower(scene(size=40, n=10), supported_ops=NATIVE)
    assert gl_render(dl, 57, 23) == reference(dl, 57, 23)


@settings(deadline=None, max_examples=25)
@given(st.integers(0, 10_000), st.booleans())
def test_random_scenes_render_byte_identically(seed: int, antialias: bool) -> None:
    dl = lower(scene(size=50, n=20, seed=seed), supported_ops=NATIVE)
    assert gl_render(dl, 50, 50, antialias=antialias) == reference(dl, 50, 50, antialias=antialias)


def test_near_horizontal_crossings_are_exact() -> None:
    # The wave-2 constraint: approximate crossings are off by up to 10/255 here.
    b = Builder(40, 12, None)
    batch = FillBatch()
    for k in range(6):
        y = 2.0 + k * 1.3
        batch.add(bytes([0, 0, 0, 255]), k % 2, [[1.0, y, 38.0, y + 0.05, 38.0, y, 1.0, y + 0.05]])
        batch.add(bytes([200, 0, 0, 160]), 0, [[3.0, y + 0.4, 37.0, y + 0.41, 36.5, y - 0.2]])
    b.fill_polygons(batch)
    dl = b.finish()
    assert gl_render(dl, 40, 12) == reference(dl, 40, 12)


# --- tiles, buffer splitting, layers ---


@contextmanager
def shrunk(
    *,
    max_size: int | None = None,
    tile_pixels: int | None = None,
    max_buffer: int | None = None,
    chunk_vertices: int | None = None,
    keep_bytes: int | None = None,
) -> Generator[None]:
    """Force small tiles, buffers or chunks on the process's renderer."""
    with prawn_gl._lock:
        found = prawn_gl._ensure()
    assert not isinstance(found, str)
    r = found.renderer
    saved = (r.max_size, _renderer.TILE_PIXELS, r.max_buffer, _renderer.MAX_CHUNK_VERTICES)
    saved_keep = _renderer.KEEP_BUFFER_BYTES
    try:
        if keep_bytes is not None:
            _renderer.KEEP_BUFFER_BYTES = keep_bytes
        if max_size is not None:
            r.max_size = max_size
        if tile_pixels is not None:
            _renderer.TILE_PIXELS = tile_pixels
        if max_buffer is not None:
            r.max_buffer = max_buffer
        if chunk_vertices is not None:
            _renderer.MAX_CHUNK_VERTICES = chunk_vertices
        yield
    finally:
        r.max_size, _renderer.TILE_PIXELS, r.max_buffer, _renderer.MAX_CHUNK_VERTICES = saved
        _renderer.KEEP_BUFFER_BYTES = saved_keep


@pytest.mark.parametrize(("max_size", "tile_pixels"), [(32, 32 * 32), (64, 64 * 7), (17, 17 * 5)])
def test_tiled_rendering_is_identical(max_size: int, tile_pixels: int) -> None:
    dl = lower(scene(size=96, n=40), supported_ops=NATIVE)
    expected = reference(dl, 96, 96)
    with shrunk(max_size=max_size, tile_pixels=tile_pixels):
        assert _renderer.tile_count(96, 96, max_size) > 4
        assert gl_render(dl, 96, 96) == expected


def test_a_canvas_wider_than_the_largest_texture() -> None:
    c = pw.Canvas(17000, 3, background="white")
    c.rect(16380.3, 0.2, 10.5, 2.1, fill=pw.Color(0, 0, 255, 128))
    c.polygon([(16000, 0), (16900, 3), (16000, 3)], fill="red")
    c.circle(16384, 1.5, 3.3, fill="green")
    dl = lower(c.document, supported_ops=NATIVE)
    assert gl_render(dl, 17000, 3) == reference(dl, 17000, 3)


@pytest.mark.parametrize("chunk", [1, 7, 50])
def test_polygon_chunks_and_splits_are_identical(chunk: int) -> None:
    dl = lower(scene(size=80, n=40), supported_ops=frozenset({"FillPolygons"}))
    expected = reference(dl, 80, 80)
    # tiny buffers: chunks are split by items, single items by rows
    with shrunk(chunk_vertices=chunk, max_buffer=16384):
        assert gl_render(dl, 80, 80) == expected


def test_deeply_nested_layers() -> None:
    b = Builder(8, 8, pw.Color(255, 255, 255))
    for _ in range(1024):
        b.layer_begin(0.99)
    b.rects(
        array.array("f", [1.0]),
        array.array("f", [1.5]),
        array.array("f", [5.25]),
        array.array("f", [4.0]),
        PaintColumn.shared(bytes([255, 0, 0, 255])),
        PaintColumn.none(),
        0.0,
        0.0,
    )
    for _ in range(1024):
        b.layer_end()
    dl = b.finish()
    assert gl_render(dl, 8, 8) == reference(dl, 8, 8)


def test_empty_layers_change_nothing() -> None:
    b = Builder(4, 4, pw.Color(1, 2, 3, 4))
    for _ in range(50):
        b.layer_begin(0.5)
    for _ in range(50):
        b.layer_end()
    dl = b.finish()
    assert gl_render(dl, 4, 4) == reference(dl, 4, 4)


def test_ops_the_backend_does_not_support_are_rejected() -> None:
    dl = lower(scene(size=32, n=8), supported_ops=ALL_OPS)
    with pytest.raises(DisplayListError, match="does not render Lines"):
        gl_render(dl, 32, 32)


# --- malformed display lists ---


def valid_list() -> DisplayList:
    return lower(scene(size=32, n=8), supported_ops=NATIVE)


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
        GLBackend().render(dl, pw.Image(32, 32))
    with pytest.raises(DisplayListError):
        dl.validate()


@settings(deadline=None, max_examples=150)
@given(st.data())
def test_mutated_lists_render_exactly_when_python_accepts_them(data: st.DataObject) -> None:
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
    good = valid_list()
    try:
        dl = DisplayList.from_bytes(bytes(raw))
    except DisplayListError:
        # The parsed sections may still be handed over directly: same verdict.
        return
    # Accepted by Python: the GL backend renders it like the reference.
    if any(type(op).__name__ not in NATIVE | {"LayerBegin", "LayerEnd"} for op in dl.decode()):
        return
    assert good.width > 0
    assert gl_render(dl, 32, 32) == reference(dl, 32, 32)


def test_the_target_must_be_an_image() -> None:
    with pytest.raises(TypeError):
        GLBackend().render(valid_list(), bytearray(32 * 32 * 4))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        GLBackend().render(b"not a list", pw.Image(4, 4))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        GLBackend().render(valid_list(), pw.Image(4, 4), antialias=1)  # ty: ignore[invalid-argument-type]


# --- threads ---


def test_concurrent_renders_agree_with_sequential_ones() -> None:
    lists = [lower(scene(size=64, n=40, seed=s), supported_ops=NATIVE) for s in range(4)]
    expected = [reference(dl, 64, 64) for dl in lists]
    barrier = threading.Barrier(8)
    results: list[list[pw.Image]] = [[] for _ in range(8)]

    def work(i: int) -> None:
        barrier.wait()
        for _ in range(3):
            # the same list object is rendered from several threads at once
            results[i].append(gl_render(lists[i % 4], 64, 64))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, imgs in enumerate(results):
        assert len(imgs) == 3
        assert all(img == expected[i % 4] for img in imgs)


def test_mutating_the_sections_during_renders_never_crashes() -> None:
    # The backend copies the sections before validating them, so another
    # thread scribbling over them gives an error or an image, never UB.
    dl = lower(scene(size=48, n=30), supported_ops=NATIVE)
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
        for _ in range(60):
            try:
                GLBackend().render(dl, pw.Image(48, 48))
                outcomes.add("ok")
            except DisplayListError:
                outcomes.add("error")
    finally:
        stop.set()
        writer.join()
    assert outcomes


def test_buffers_grown_to_any_size_still_clear() -> None:
    # Regression: buffers grow by 1.5x, which once left capacities that are
    # not a multiple of 4 bytes, and clearing such a buffer as R32UI raised
    # GL_INVALID_VALUE (seen only after a particular history of renders).
    with prawn_gl._lock:
        found = prawn_gl._ensure()
        assert not isinstance(found, str)
        assert found.context.make_current()
        try:
            r = found.renderer
            b = _renderer._Buffer(r.gl)
            try:
                for n in range(4, 1 << 20, 4):
                    if n > b.capacity:
                        b.reserve(n)
                        b.zero(n)
                        r._check(f"clearing {n} bytes of a {b.capacity}-byte buffer")
                        assert b.capacity % 256 == 0
                    elif n % 4093 == 0:
                        b.zero(n)
                r._check("clearing")
            finally:
                b.delete()
        finally:
            found.context.release()


def test_growing_polygon_renders_are_identical() -> None:
    # The same history-dependent path end to end: polygon scenes of growing
    # size, each compared with the reference, in one process.
    for n in (1, 3, 7, 15, 31, 63, 127, 255):
        doc = pw.Canvas(64, 64)
        rng = random.Random(n)  # noqa: S311 - test data
        for _ in range(n):
            pts = [(rng.uniform(-8, 72), rng.uniform(-8, 72)) for _ in range(5)]
            doc.polygon(pts, fill=pw.Color(20, 90, 160, 120), fill_rule="evenodd")
        dl = lower(doc.document, supported_ops=NATIVE)
        assert gl_render(dl, 64, 64).data == reference(dl, 64, 64).data, n


@pytest.mark.parametrize("alpha", [255, 254, 0])
@pytest.mark.parametrize("size", [(40.0, 30.0), (40.5, 29.75), (80.0, 70.0)])
@pytest.mark.parametrize("antialias", [True, False])
def test_backgrounds_over_an_existing_target(
    alpha: int, size: tuple[float, float], antialias: bool
) -> None:
    # An opaque background covering a tile is cleared, not blended (and the
    # target is not uploaded there); partial tiles, fractional sizes and
    # translucent backgrounds blend over the existing pixels.
    w, h = size
    c = pw.Canvas(w, h, background=pw.Color(10, 200, 90, alpha))
    c.circles(cx=[5.0, 30.0], cy=[7.0, 20.0], r=[4.5, 12.0], fill=pw.Color(200, 0, 0, 150))
    dl = lower(c.document, supported_ops=NATIVE)
    noise = bytes(random.Random(7).randrange(256) for _ in range(4 * 64 * 48))  # noqa: S311
    expected = pw.Image(64, 48)
    expected.data[:] = noise
    ReferenceBackend().render(dl, expected, antialias=antialias)
    for tiles in ({}, {"max_size": 16, "tile_pixels": 16 * 16}):
        out = pw.Image(64, 48)
        out.data[:] = noise
        with shrunk(**tiles):
            GLBackend().render(dl, out, antialias=antialias)
        assert out.data == expected.data, tiles


# --- hardening (adversarial review) ---


def test_aliased_circle_reaching_row_zero_from_far_above() -> None:
    # cy = -FLT_MAX, r = FLT_MAX: cy + r is 0, and the reference's sampled
    # rows go one past ceil(cy + r) (j + 0.5 - cy rounds to FLT_MAX), so the
    # circle's apex lands in row 0. The quad must include that row too.
    f32_max = 3.4028234663852886e38
    for hw in (0.0, 2.0):
        b = Builder(16, 16, None)
        b.circles(
            array.array("f", [5.5]),
            array.array("f", [-f32_max]),
            array.array("f", [f32_max]),
            PaintColumn.shared(bytes([200, 10, 10, 200])),
            PaintColumn.shared(bytes([10, 10, 200, 255])),
            hw,
        )
        dl = b.finish()
        expected = reference(dl, 16, 16, antialias=False)
        assert expected.pixel(5, 0) != (0, 0, 0, 0)
        assert gl_render(dl, 16, 16, antialias=False) == expected, hw


FORK_CHECK = """
import os, sys, threading, time
import prawn as pw
from prawn.lower import lower
from prawn_gl import GLBackend, probe

c = pw.Canvas(24, 24, background=pw.Color(255, 255, 255))
c.circle(12, 12, 8, fill=pw.Color(200, 0, 0, 128))
c.polygon([(1, 1), (22, 4), (4, 22)], fill="blue")
NATIVE = frozenset({"FillPolygons", "Circles", "Rects", "Glyphs"})
dl = lower(c.document, supported_ops=NATIVE)
expected = pw.render(c.document, backend="reference")
img = pw.Image(24, 24)
GLBackend().render(dl, img)
assert img == expected

busy = threading.Event()
stop = threading.Event()
def spin():
    # keeps the backend's lock busy in the parent while it forks
    while not stop.is_set():
        GLBackend().render(dl, pw.Image(24, 24))
        busy.set()
if MODE == "busy":
    t = threading.Thread(target=spin)
    t.start()
    busy.wait()

pid = os.fork()
if pid == 0:
    code = 0
    try:
        # The parent's GL context (and the driver's threads) did not survive
        # the fork: the backend must say so, not hang or crash.
        assert GLBackend().available() is False, probe()
        assert "fork" in probe(), probe()
        try:
            GLBackend().render(dl, pw.Image(24, 24))
        except pw.BackendUnavailableError:
            pass
        else:
            raise AssertionError("render after fork should raise")
        assert pw.backends.get("auto").name != "gl"
        assert pw.render(c.document) == expected
    except BaseException as e:
        print("CHILD FAILED", repr(e), flush=True)
        code = 3
    os._exit(code)
_, status = os.waitpid(pid, 0)
stop.set()
if MODE == "busy":
    t.join()
assert os.waitstatus_to_exitcode(status) == 0, status
img = pw.Image(24, 24)
GLBackend().render(dl, img)
assert img == expected  # the parent is unaffected
print("FORK-OK")
"""


@pytest.mark.parametrize("mode", ["idle", "busy"])
def test_a_forked_child_reports_unavailable_instead_of_hanging(mode: str) -> None:
    # Regression: the child re-created a context on the inherited display and
    # its first compute dispatch hung forever (llvmpipe's threads are gone).
    import os
    import subprocess
    import sys
    import warnings

    env = {k: v for k, v in os.environ.items() if k != "PRAWN_BACKEND"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proc = subprocess.run(  # noqa: S603 - our own interpreter and code
            [sys.executable, "-W", "ignore", "-c", f"MODE = {mode!r}\n" + FORK_CHECK],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "FORK-OK" in proc.stdout


def test_render_restores_the_callers_current_egl_context() -> None:
    # An application with its own EGL context current on the thread must
    # still have it current after a render (and the same bound API).
    import ctypes

    from prawn_gl import _gl

    with prawn_gl._lock:
        found = prawn_gl._ensure()
        assert not isinstance(found, str)
        own = found.context
    egl = own._egl
    egl.eglGetCurrentContext.restype = ctypes.c_void_p
    egl.eglGetCurrentContext.argtypes = []
    egl.eglQueryAPI.restype = ctypes.c_uint
    egl.eglQueryAPI.argtypes = []
    cattrs = (ctypes.c_int * 7)(
        _gl.EGL_CONTEXT_MAJOR_VERSION,
        3,
        _gl.EGL_CONTEXT_MINOR_VERSION,
        3,
        _gl.EGL_CONTEXT_OPENGL_PROFILE_MASK,
        _gl.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        _gl.EGL_NONE,
    )
    result: list[object] = []

    def app_thread() -> None:
        assert egl.eglBindAPI(_gl.EGL_OPENGL_API)
        mine = egl.eglCreateContext(own.display, None, None, cattrs)
        assert mine
        try:
            assert egl.eglMakeCurrent(own.display, None, None, mine)
            dl = lower(scene(size=32, n=8), supported_ops=NATIVE)
            img = gl_render(dl, 32, 32)
            result.append(img == reference(dl, 32, 32))
            result.append(egl.eglGetCurrentContext() == mine)
            result.append(egl.eglQueryAPI() == _gl.EGL_OPENGL_API)
        finally:
            egl.eglMakeCurrent(own.display, None, None, None)
            egl.eglDestroyContext(own.display, mine)

    t = threading.Thread(target=app_thread)
    t.start()
    t.join()
    assert result == [True, True, True]


def test_the_probe_leaves_the_bound_egl_api_alone() -> None:
    # eglBindAPI is per-thread state of the application: the probe (run on
    # whichever thread first asks) must not change it.
    import os
    import subprocess
    import sys

    code = """
import ctypes
egl = ctypes.CDLL("libEGL.so.1")
egl.eglQueryAPI.restype = ctypes.c_uint
before = egl.eglQueryAPI()
from prawn_gl import GLBackend
assert GLBackend().available()
after = egl.eglQueryAPI()
assert before == after, (hex(before), hex(after))
print("API-OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "PRAWN_BACKEND"}
    proc = subprocess.run(  # noqa: S603 - our own interpreter and code
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "API-OK" in proc.stdout


def test_deep_layers_and_big_buffers_are_released_after_the_render() -> None:
    # Regression: one 200-deep render on 1024x1024 kept 200 layer textures
    # (about 800 MiB) allocated for the life of the process.
    d = 40
    b = Builder(256, 256, None)
    for _ in range(d):
        b.layer_begin(0.9)
    b.rects(
        array.array("f", [1.0]),
        array.array("f", [1.0]),
        array.array("f", [5.0]),
        array.array("f", [5.0]),
        PaintColumn.shared(bytes([255, 0, 0, 255])),
        PaintColumn.none(),
        0.0,
        0.0,
    )
    for _ in range(d):
        b.layer_end()
    dl = b.finish()
    assert gl_render(dl, 256, 256) == reference(dl, 256, 256)
    # a big polygon list grows the scanline buffers past the kept size
    c = pw.Canvas(512, 512)
    rng = random.Random(5)  # noqa: S311 - test data
    for _ in range(400):
        pts = [(rng.uniform(0, 512), rng.uniform(0, 512)) for _ in range(40)]
        c.polygon(pts, fill=pw.Color(20, 90, 160, 120), fill_rule="evenodd")
    pdl = lower(c.document, supported_ops=NATIVE)
    with shrunk(keep_bytes=1 << 16):
        assert gl_render(pdl, 512, 512) == reference(pdl, 512, 512)
        with prawn_gl._lock:
            found = prawn_gl._ensure()
            assert not isinstance(found, str)
            r = found.renderer
            allocated = [s for s in r.surfaces if s.tex]
            assert len(allocated) <= _renderer.KEEP_LAYERS + 1
            assert all(buf.capacity <= 1 << 16 for buf in r.buffers.values())
