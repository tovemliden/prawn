"""Python-level tests of the ``rust-neon`` backend (prawn-rs, aarch64).

``rust-neon`` runs the ``rust`` rasterizers with NEON kernels and must give
the same bytes as ``rust`` (and so the reference's, where ``rust`` does).
The conformance suite and the raster properties run against it
automatically where it is available (aarch64: they parametrize over
``prawn.backends.available()``), and ``test_differential.py`` compares it
with the reference on raw display lists; these tests cover its
registration, byte identity with ``rust`` on random documents and every
conformance scene, and the forced-disabled path (``PRAWN_RS_DISABLE=neon``).
The Rust tests (``cargo test``: ``tests/simd_neon.rs``) compare every kernel
with its scalar version bit for bit; on x86-64 they run under qemu (README).
"""

import array
import os
import platform
import random
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
import strategies  # ty: ignore[import-not-found]  (tests/ is on the pytest path)
from prawn.font import FontError
from prawn.lower import ALL_OPS, DisplayListError, lower

prawn_rs = pytest.importorskip("prawn_rs")
from prawn_rs import RustBackend, RustNeonBackend, _native  # noqa: E402

HAS_NEON = "neon" in _native.kernels()
needs_neon = pytest.mark.skipif(not HAS_NEON, reason="not an aarch64 CPU (NEON)")
ON_ARM = platform.machine().lower() in {"arm64", "aarch64"}


def scene(size: int, n: int, seed: int) -> pw.Document:
    """Every op kind, at sizes that fill vector lanes and leave tails."""
    rng = random.Random(seed)  # noqa: S311 - test data
    c = pw.Canvas(size, size, background=pw.Color(250, 248, 240))
    xs = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    ys = array.array("d", [rng.uniform(-5, size + 5) for _ in range(n)])
    rs = array.array("d", [rng.uniform(0.3, size / 4) * rng.random() ** 2 for _ in range(n)])
    c.circles(cx=xs, cy=ys, r=rs, fill=pw.Color(30, 90, 200, 140), stroke="black", stroke_width=3)
    c.rects(x=ys, y=xs, w=rs, h=rs, fill=pw.Color(200, 60, 20, 170), stroke="navy", stroke_width=2)
    c.lines(x1=xs, y1=ys, x2=ys, y2=xs, stroke=pw.Stroke(pw.Color(0, 120, 0, 200), width=1.5))
    with c.group(opacity=0.6):
        c.polygon(
            [(10, 10), (size - 10, 30), (20, size - 5), (size - 5, size - 20)],
            fill="purple",
            fill_rule="evenodd",
        )
        c.circle(size / 2, size / 2, size / 3, fill=pw.Color(255, 160, 0, 200))
    return c.document


def test_the_backend_class() -> None:
    be = RustNeonBackend(threads=2)
    assert be.name == "rust-neon"
    assert be.supported_ops == ALL_OPS
    assert RustNeonBackend(native_ops=False).supported_ops == {"FillPolygons"}
    assert repr(be) == "RustNeonBackend(threads=2, native_ops=True)"
    assert isinstance(be, RustBackend)
    assert be.available() == HAS_NEON
    assert (be.unavailable_reason() is None) == HAS_NEON
    disabled = "neon" in os.environ.get("PRAWN_RS_DISABLE", "").replace(" ", "").split(",")
    assert HAS_NEON is (ON_ARM and not disabled)


@needs_neon
def test_it_is_registered_ahead_of_rust() -> None:
    names = pw.backends.available()
    assert "rust-neon" in names
    assert names.index("rust-neon") < names.index("rust")
    assert "rust-avx512" not in names
    assert isinstance(pw.backends.get("rust-neon"), RustNeonBackend)
    assert _native.kernels()[:2] == ["neon", "scalar"]


@needs_neon
@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("native_ops", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_same_bytes_as_rust(antialias: bool, native_ops: bool, seed: int) -> None:
    doc = scene(size=150, n=80, seed=seed)
    dl = lower(doc, supported_ops=ALL_OPS if native_ops else frozenset({"FillPolygons"}))
    a, b = pw.Image(150, 150), pw.Image(150, 150)
    RustBackend().render(dl, a, antialias=antialias)
    RustNeonBackend().render(dl, b, antialias=antialias)
    assert a == b
    assert RustNeonBackend().render_image(dl, 150, 150, antialias=antialias) == a


@needs_neon
@pytest.mark.parametrize("antialias", [True, False])
def test_the_fallback_is_byte_identical_to_the_reference(antialias: bool) -> None:
    dl = lower(scene(size=120, n=60, seed=7), supported_ops=frozenset({"FillPolygons"}))
    ref, got = pw.Image(120, 120), pw.Image(120, 120)
    pw.backends.get("reference").render(dl, ref, antialias=antialias)
    RustNeonBackend().render(dl, got, antialias=antialias)
    assert got == ref


@needs_neon
@settings(
    max_examples=int(os.environ.get("PRAWN_RS_NEON_EXAMPLES", "80")),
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
    RustNeonBackend(threads=3).render(dl, b, antialias=antialias)
    assert a == b


_DISABLED = textwrap.dedent(
    """
    import prawn as pw
    from prawn.lower import lower
    from prawn_rs import RustBackend, RustNeonBackend, _native

    assert "neon" not in _native.kernels(), _native.kernels()
    assert "rust-neon" not in pw.backends.available()
    assert RustBackend().available()
    be = RustNeonBackend()
    assert not be.available()
    assert "PRAWN_RS_DISABLE" in be.unavailable_reason(), be.unavailable_reason()
    try:
        pw.render(pw.Canvas(4, 4).document, backend="rust-neon")
    except pw.BackendUnavailableError:
        pass
    else:
        raise AssertionError("rendered with a disabled backend")
    try:  # the extension refuses the kernel itself too
        be.render(lower(pw.Canvas(4, 4).document), pw.Image(4, 4))
    except RuntimeError as e:
        assert "not supported" in str(e)
    else:
        raise AssertionError("the extension ran a disabled kernel")
    print("ok")
    """
)


def test_forced_disabled_path() -> None:
    """``PRAWN_RS_DISABLE=neon``: as off aarch64."""
    env = {**os.environ, "PRAWN_RS_DISABLE": "neon"}
    env.pop("PRAWN_BACKEND", None)
    out = subprocess.run(  # noqa: S603 - fixed command, no user input
        [sys.executable, "-c", _DISABLED], env=env, capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


@needs_neon
def test_every_conformance_scene_gives_the_same_bytes_as_rust() -> None:
    """Stronger than the conformance suite's tolerance: identical to ``rust``."""
    import prawn.svg

    corpus = Path(__file__).resolve().parents[3] / "tests" / "conformance" / "corpus"
    docs = [prawn.svg.parse(p.read_text()) for p in sorted(corpus.glob("*.svg"))]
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
                    RustNeonBackend().render(dl, b, antialias=antialias)
                    assert a == b
