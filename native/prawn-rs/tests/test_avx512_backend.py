"""Python-level tests of the ``rust-avx512`` backend (prawn-rs, M7).

``rust-avx512`` runs the ``rust`` rasterizers with AVX-512 kernels and must
give the same bytes as ``rust`` (and so the reference's, where ``rust``
does). The conformance suite and the raster properties run against it
automatically when it is available (they parametrize over
``prawn.backends.available()``); these tests cover its registration, byte
identity with ``rust`` on random documents, and the forced-disabled path
(``PRAWN_RS_DISABLE=avx512``), which also stands in for a CPU without
AVX-512. The Rust tests (``cargo test``: ``tests/simd.rs``) compare every
kernel with its scalar version bit for bit.
"""

import array
import os
import random
import subprocess
import sys
import textwrap
import warnings

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
import strategies  # ty: ignore[import-not-found]  (tests/ is on the pytest path)
from prawn.font import FontError
from prawn.lower import ALL_OPS, DisplayListError, lower

prawn_rs = pytest.importorskip("prawn_rs")
from prawn_rs import RustAvx512Backend, RustBackend, _native  # noqa: E402


def scene(size: int, n: int, seed: int) -> pw.Document:
    """Every op kind, at sizes that fill vector lanes: large and small
    circles and rings, rects and frames, crossing polygons, layers."""
    rng = random.Random(seed)  # noqa: S311 - test data
    c = pw.Canvas(size, size, background=pw.Color(250, 248, 240))
    xs = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    ys = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    rs = array.array("d", [rng.uniform(0.3, size / 4) * rng.random() ** 2 for _ in range(n)])
    c.circles(cx=xs, cy=ys, r=rs, fill=pw.Color(30, 90, 200, 140), stroke="black", stroke_width=3)
    c.circles(cx=ys, cy=xs, r=rs, fill="teal")
    c.rects(x=ys, y=xs, w=rs, h=rs, fill=pw.Color(200, 60, 20, 170), stroke="navy", stroke_width=2)
    c.lines(x1=xs, y1=ys, x2=ys, y2=xs, stroke=pw.Stroke(pw.Color(0, 120, 0, 200), width=1.5))
    with c.group(opacity=0.6):
        c.polygon(
            [(10, 10), (size - 10, 30), (20, size - 5), (size - 5, size - 20)],
            fill="purple",
            fill_rule="evenodd",
        )
        c.circle(size / 2, size / 2, size / 3, fill=pw.Color(255, 160, 0, 200))
    c.polylines(
        x=xs,
        y=ys,
        counts=[4] * (n // 4),
        stroke=pw.Stroke(pw.Color(0, 0, 0, 220), width=2.5, join="round", cap="round"),
    )
    return c.document


HAS_AVX512 = "avx512" in _native.kernels()
needs_avx512 = pytest.mark.skipif(not HAS_AVX512, reason="CPU without AVX-512 F/BW/VL/DQ")


def test_the_backend_class() -> None:
    be = RustAvx512Backend(threads=2)
    assert be.name == "rust-avx512"
    assert be.supported_ops == ALL_OPS
    assert RustAvx512Backend(native_ops=False).supported_ops == {"FillPolygons"}
    assert repr(be) == "RustAvx512Backend(threads=2, native_ops=True)"
    assert be.available() == HAS_AVX512
    assert isinstance(be, RustBackend)


@needs_avx512
def test_it_is_registered_ahead_of_rust() -> None:
    names = pw.backends.available()
    assert "rust-avx512" in names
    assert names.index("rust-avx512") < names.index("rust")
    assert isinstance(pw.backends.get("rust-avx512"), RustAvx512Backend)
    assert _native.kernels()[:2] == ["avx512", "scalar"]


@needs_avx512
@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("native_ops", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_same_bytes_as_rust(antialias: bool, native_ops: bool, seed: int) -> None:
    doc = scene(size=150, n=80, seed=seed)
    ops = ALL_OPS if native_ops else frozenset({"FillPolygons"})
    dl = lower(doc, supported_ops=ops)
    a, b = pw.Image(150, 150), pw.Image(150, 150)
    RustBackend().render(dl, a, antialias=antialias)
    RustAvx512Backend().render(dl, b, antialias=antialias)
    assert a == b


@needs_avx512
@pytest.mark.parametrize("antialias", [True, False])
def test_the_fallback_is_byte_identical_to_the_reference(antialias: bool) -> None:
    dl = lower(scene(size=120, n=60, seed=7), supported_ops=frozenset({"FillPolygons"}))
    ref, got = pw.Image(120, 120), pw.Image(120, 120)
    pw.backends.get("reference").render(dl, ref, antialias=antialias)
    RustAvx512Backend().render(dl, got, antialias=antialias)
    assert got == ref


@needs_avx512
@settings(
    max_examples=int(os.environ.get("PRAWN_RS_AVX512_EXAMPLES", "80")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(
    st.builds(
        pw.Document,
        st.floats(0.5, 160.0),
        st.floats(0.5, 120.0),
        children=st.lists(strategies.nodes(max_leaves=6), max_size=4),
        background=st.one_of(st.none(), strategies.colors()),
        view_box=st.one_of(st.none(), strategies.bboxes(positive=True)),
    ),
    st.booleans(),
    st.booleans(),
)
def test_random_documents_give_the_same_bytes_as_rust(
    doc: pw.Document, antialias: bool, native_ops: bool
) -> None:
    ops = ALL_OPS if native_ops else frozenset({"FillPolygons"})
    with pw.Limits(max_lowered_vertices=20_000).use(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # missing glyphs: not what this test is about
        try:
            dl = lower(doc, supported_ops=ops)
        except DisplayListError, FontError:
            return  # over the vertex budget, or text in an unregistered font family
    w, h = -int(-doc.width // 1), -int(-doc.height // 1)
    a, b = pw.Image(w, h), pw.Image(w, h)
    RustBackend(threads=1).render(dl, a, antialias=antialias)
    RustAvx512Backend(threads=3).render(dl, b, antialias=antialias)
    assert a == b


_DISABLED = textwrap.dedent(
    """
    import prawn as pw
    from prawn.backends.reference import ReferenceBackend
    from prawn_rs import RustAvx512Backend, RustBackend, _native

    assert "avx512" not in _native.kernels(), _native.kernels()
    assert _native.kernels()[-1] == "scalar", _native.kernels()
    assert "rust-avx512" not in pw.backends.available()
    assert "rust" in pw.backends.available()
    assert not RustAvx512Backend().available()
    assert RustBackend().available()
    try:
        pw.render(pw.Canvas(4, 4).document, backend="rust-avx512")
    except pw.BackendUnavailableError:
        pass
    else:
        raise AssertionError("rendered with a disabled backend")
    # The extension refuses the kernel itself too.
    from prawn.lower import lower

    dl = lower(pw.Canvas(4, 4).document)
    try:
        RustAvx512Backend().render(dl, pw.Image(4, 4))
    except RuntimeError as e:
        assert "not supported" in str(e)
    else:
        raise AssertionError("the extension ran a disabled kernel")
    print("ok")
    """
)


def test_forced_disabled_path() -> None:
    """``PRAWN_RS_DISABLE=avx512``: as on a CPU without AVX-512."""
    env = {**os.environ, "PRAWN_RS_DISABLE": "avx512"}
    env.pop("PRAWN_BACKEND", None)
    out = subprocess.run(  # noqa: S603 - fixed command, no user input
        [sys.executable, "-c", _DISABLED], env=env, capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


def _corpus() -> list[pw.Document]:
    """The conformance scenes (tests/conformance/corpus), parsed."""
    from pathlib import Path

    import prawn.svg

    corpus = Path(__file__).resolve().parents[3] / "tests" / "conformance" / "corpus"
    return [prawn.svg.parse(p.read_text()) for p in sorted(corpus.glob("*.svg"))]


@needs_avx512
def test_every_conformance_scene_gives_the_same_bytes_as_rust() -> None:
    """Stronger than the conformance suite's tolerance: identical to ``rust``."""
    docs = _corpus()
    assert len(docs) >= 61
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the scenes' expected warnings
        for doc in docs:
            for ops in (ALL_OPS, frozenset({"FillPolygons"})):
                dl = lower(doc, supported_ops=ops)
                w, h = -int(-doc.width // 1), -int(-doc.height // 1)
                for antialias in (True, False):
                    a, b = pw.Image(w, h), pw.Image(w, h)
                    RustBackend().render(dl, a, antialias=antialias)
                    RustAvx512Backend().render(dl, b, antialias=antialias)
                    assert a == b


_LATE_DISABLE = textwrap.dedent(
    """
    import os
    import threading

    import prawn as pw
    from prawn.lower import lower
    from prawn_rs import RustAvx512Backend, _native

    before = _native.kernels()
    dl = lower(pw.Canvas(64, 64, background="white").document)
    # The environment is read once, at import: renders (which run with the
    # GIL released) never call getenv, so a thread writing os.environ
    # (setenv) cannot race them, and the registry's answer stays true.
    stop = threading.Event()

    def churn():
        i = 0
        while not stop.is_set():
            os.environ["PRAWN_RS_DISABLE"] = "avx512" if i % 2 else "x" * (i % 4096)
            os.environ[f"PRAWN_CHURN_{i % 512}"] = "y" * (i % 300)
            i += 1

    t = threading.Thread(target=churn)
    t.start()
    try:
        be = RustAvx512Backend(threads=2)
        for _ in range(300):
            be.render(dl, pw.Image(64, 64))
            assert _native.kernels() == before, (_native.kernels(), before)
            assert be.available()
    finally:
        stop.set()
        t.join()
    print("ok")
    """
)


@needs_avx512
def test_the_environment_is_read_once_at_import() -> None:
    """Setting ``PRAWN_RS_DISABLE`` after import changes nothing, and renders
    never read the environment (so they cannot race ``os.environ`` writes)."""
    env = {**os.environ}
    env.pop("PRAWN_RS_DISABLE", None)
    out = subprocess.run(  # noqa: S603 - fixed command, no user input
        [sys.executable, "-c", _LATE_DISABLE], env=env, capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "ok"
