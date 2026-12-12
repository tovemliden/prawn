"""Python-level tests of the experimental ``rust-amx`` backend (prawn-rs, M9).

``rust-amx`` is ``rust-avx512`` with the polygon row prefix sum on Intel
AMX tiles, in exact 64-bit fixed point instead of a sequential float64
sum, so its bytes can differ from ``rust``'s by 1/255 where a blend lands
on a rounding tie. The conformance suite and the raster properties run
against it when it is available (they parametrize over
``prawn.backends.available()``, which lists it); these tests cover its
registration (opt-in by name: ``auto`` never picks it), its closeness to
``rust`` on the conformance corpus and random documents, the independence
of the output from how many rows go through the tiles, and the paths
where it is unavailable: ``PRAWN_RS_DISABLE=amx``, and the kernel
refusing the tile-data permission. The Rust tests (``cargo test``:
``tests/amx*.rs``) compare the tile kernels with scalar versions exactly.
"""

import os
import platform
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
from prawn_rs import RustAmxBackend, RustAvx512Backend, RustBackend, _native  # noqa: E402

HAS_AMX = RustAmxBackend().available()
needs_amx = pytest.mark.skipif(
    not HAS_AMX, reason=f"rust-amx unavailable: {RustAmxBackend().unavailable_reason()}"
)


def _run(code: str, **env: str) -> str:
    full = {**os.environ, **env}
    full.pop("PRAWN_BACKEND", None)
    out = subprocess.run(  # noqa: S603 - fixed command, no user input
        [sys.executable, "-c", textwrap.dedent(code)],
        env=full,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_the_backend_class() -> None:
    be = RustAmxBackend(threads=2)
    assert be.name == "rust-amx"
    assert be.supported_ops == ALL_OPS
    assert repr(be) == "RustAmxBackend(threads=2, native_ops=True)"
    assert isinstance(be, RustBackend)
    assert be.available() == ("amx" in _native.kernels())
    assert (be.unavailable_reason() is None) == be.available()
    assert RustBackend().unavailable_reason() is None
    assert _native.unavailable_reason("nope") == 'unknown kernel "nope"'
    assert not _native.supported("nope")


def test_auto_never_picks_it() -> None:
    assert "rust-amx" not in pw.backends.PRIORITY
    assert pw.backends.get("auto").name != "rust-amx"
    if HAS_AMX:
        names = pw.backends.available()
        assert "rust-amx" in names
        assert names.index("reference") < names.index("rust-amx")  # after the auto order
        assert isinstance(pw.backends.get("rust-amx"), RustAmxBackend)
        assert _native.kernels()[-1] == "amx"  # experimental: listed last


def _corpus() -> list[tuple[str, pw.Document]]:
    import prawn.svg

    corpus = Path(__file__).resolve().parents[3] / "tests" / "conformance" / "corpus"
    return [(p.stem, prawn.svg.parse(p.read_text())) for p in sorted(corpus.glob("*.svg"))]


@needs_amx
def test_conformance_scenes_within_one_level_of_rust_and_tile_independent() -> None:
    """Every conformance scene, native and fallback ops, antialiased: within
    1/255 of ``rust`` (in fact identical on today's corpus), and the same
    bytes whether every polygon row, the default ones or none go through
    the tiles."""
    differing = []
    corpus = _corpus()
    assert len(corpus) >= 61
    default = _native.set_amx_min_cols(0)
    with warnings.catch_warnings():
        try:
            warnings.simplefilter("ignore")  # the scenes' expected warnings
            for name, doc in corpus:
                w, h = -int(-doc.width // 1), -int(-doc.height // 1)
                for ops in (ALL_OPS, frozenset({"FillPolygons"})):
                    dl = lower(doc, supported_ops=ops)
                    ref = pw.Image(w, h)
                    RustAvx512Backend().render(dl, ref)
                    outs = []
                    for min_cols in (0, default, 2**62):
                        _native.set_amx_min_cols(min_cols)
                        img = pw.Image(w, h)
                        RustAmxBackend().render(dl, img)
                        outs.append(bytes(img.data))
                    assert outs[0] == outs[1] == outs[2], name
                    pairs = zip(bytes(ref.data), outs[0], strict=True)
                    diff = [abs(x - y) for x, y in pairs if x != y]
                    assert max(diff, default=0) <= 1, name
                    if diff:
                        differing.append((name, len(diff)))
        finally:
            _native.set_amx_min_cols(default)
    assert differing == [], differing  # update with evidence if a scene ever hits a tie


@needs_amx
@settings(
    max_examples=int(os.environ.get("PRAWN_RS_AMX_EXAMPLES", "60")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(
    st.builds(
        pw.Document,
        st.floats(0.5, 300.0),
        st.floats(0.5, 120.0),
        children=st.lists(strategies.nodes(max_leaves=6), max_size=4),
        background=st.one_of(st.none(), strategies.colors()),
        view_box=st.one_of(st.none(), strategies.bboxes(positive=True)),
    ),
    st.booleans(),
)
def test_random_documents_within_one_level_of_rust(doc: pw.Document, antialias: bool) -> None:
    with pw.Limits(max_lowered_vertices=20_000).use(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            dl = lower(doc, supported_ops=ALL_OPS)
        except DisplayListError, FontError:
            return
    w, h = -int(-doc.width // 1), -int(-doc.height // 1)
    a, b = pw.Image(w, h), pw.Image(w, h)
    RustBackend(threads=1).render(dl, a, antialias=antialias)
    RustAmxBackend(threads=3).render(dl, b, antialias=antialias)
    if not antialias:
        assert a == b  # aliased rendering has no prefix sums
    assert all(abs(x - y) <= 1 for x, y in zip(bytes(a.data), bytes(b.data), strict=True))


def test_forced_disabled_path() -> None:
    """``PRAWN_RS_DISABLE=amx``: unavailable, without asking the kernel."""
    out = _run(
        """
        import ctypes
        import prawn as pw
        from prawn_rs import RustAmxBackend, RustAvx512Backend, _native

        be = RustAmxBackend()
        assert not be.available()
        assert be.unavailable_reason() == "disabled by PRAWN_RS_DISABLE", be.unavailable_reason()
        assert "amx" not in _native.kernels()
        assert "rust-amx" not in pw.backends.available()
        try:
            pw.render(pw.Canvas(4, 4).document, backend="rust-amx")
        except pw.BackendUnavailableError:
            pass
        else:
            raise AssertionError("rendered with a disabled backend")
        assert RustAvx512Backend().available() == ("avx512" in _native.kernels())
        perm = ctypes.c_uint64()
        libc = ctypes.CDLL(None)
        if libc.syscall(158, 0x1022, ctypes.byref(perm)) == 0:  # ARCH_GET_XCOMP_PERM
            assert not perm.value & (1 << 18), hex(perm.value)
        print("ok")
        """,
        PRAWN_RS_DISABLE="amx",
    )
    assert out == "ok"


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or platform.machine() != "x86_64",
    reason="arch_prctl (syscall 158) is x86-64 Linux only",
)
def test_import_does_not_request_the_permission() -> None:
    """Only ``rust-amx`` asks for AMX tile data, on its first ``available()``:
    importing prawn_rs, using the other backends or ``auto`` leaves the
    process alone (``prawn.backends.available()`` probes every backend, so
    it does ask)."""
    out = _run(
        """
        import ctypes
        import prawn as pw
        from prawn_rs import RustAmxBackend, RustAvx512Backend, RustBackend

        def tile_data():
            perm = ctypes.c_uint64()
            assert ctypes.CDLL(None).syscall(158, 0x1022, ctypes.byref(perm)) == 0
            return bool(perm.value & (1 << 18))

        RustBackend().available(), RustAvx512Backend().available()
        pw.render(pw.Canvas(8, 8).document, backend="rust")
        pw.render(pw.Canvas(8, 8).document)  # auto: rust-amx is not in its order
        assert pw.backends.get("auto").name != "rust-amx"
        assert not tile_data()
        print(RustAmxBackend().available() == tile_data())
        """
    )
    assert out == "True"


@needs_amx
def test_a_refused_permission_makes_it_unavailable() -> None:
    """Linux refuses AMX tile data (ENOSPC) while a thread has a signal
    stack too small for the AMX state: then ``rust-amx`` is unavailable
    (``auto`` and the other backends are unaffected)."""
    out = _run(
        """
        import ctypes
        import prawn as pw

        class StackT(ctypes.Structure):
            _fields_ = [("sp", ctypes.c_void_p), ("flags", ctypes.c_int), ("size", ctypes.c_size_t)]

        buf = ctypes.create_string_buffer(8192)
        ss = StackT(ctypes.cast(buf, ctypes.c_void_p), 0, 8192)
        libc = ctypes.CDLL(None, use_errno=True)
        assert libc.sigaltstack(ctypes.byref(ss), None) == 0, ctypes.get_errno()

        from prawn_rs import RustAmxBackend, RustAvx512Backend

        be = RustAmxBackend()
        assert not be.available()
        print(be.unavailable_reason())
        assert "rust-amx" not in pw.backends.available()
        try:
            pw.render(pw.Canvas(4, 4).document, backend="rust-amx")
        except pw.BackendUnavailableError:
            pass
        else:
            raise AssertionError("rendered without the permission")
        img = pw.render(pw.Canvas(4, 4, background="red").document, backend="rust-avx512")
        assert bytes(img.data)[:4] == bytes([255, 0, 0, 255])
        """,
        PYTHONFAULTHANDLER="",
    )
    assert out == "the kernel refused AMX tile data (arch_prctl errno 28)"
