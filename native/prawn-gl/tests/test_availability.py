"""``available()`` is False, cleanly, wherever EGL/GL cannot be used.

Each case runs in a fresh interpreter (the probe result is cached per
process): no libEGL, a library that is not libEGL, macOS and Windows, an
OpenGL that is too old, a missing extension, a shader that does not
compile, and the ``PRAWN_GL_DISABLE`` switch. In every case importing
prawn and listing backends must work, ``gl`` must not be listed, and
``backend="auto"`` must fall back to another backend. None of these needs
a GPU, so they run on any machine with prawn-gl installed.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("prawn_gl")

CHECK = """
import prawn as pw
from prawn_gl import GLBackend, probe
be = GLBackend()
assert be.available() is False, probe()
assert be.available() is False  # cached, still clean
assert be.hardware_accelerated() is False
assert "gl" not in pw.backends.available(), pw.backends.available()
assert probe().startswith("unavailable: "), probe()
assert pw.backends.get("auto").name != "gl"
img = pw.render(pw.Document(4, 4, background=pw.Color(1, 2, 3)))
assert img.pixel(0, 0) == (1, 2, 3, 255)
try:
    be.render(pw.lower.lower(pw.Document(2, 2)), pw.Image(2, 2))
except pw.BackendUnavailableError:
    pass
else:
    raise AssertionError("render should raise BackendUnavailableError")
print("UNAVAILABLE-OK", probe())
"""


def run(setup: str, env: dict[str, str] | None = None) -> str:
    code = textwrap.dedent(setup) + "\n" + CHECK
    full_env = {**os.environ, **(env or {})}
    full_env.pop("PRAWN_BACKEND", None)
    proc = subprocess.run(  # noqa: S603 - our own interpreter and code
        [sys.executable, "-c", code],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "UNAVAILABLE-OK" in proc.stdout
    return proc.stdout


def test_disabled_by_environment() -> None:
    out = run("", {"PRAWN_GL_DISABLE": "1"})
    assert "PRAWN_GL_DISABLE" in out


def test_no_egl_library() -> None:
    out = run(
        """
        import ctypes
        _real = ctypes.CDLL
        class NoEGL(_real):
            def __init__(self, name, *a, **k):
                if name and "EGL" in str(name):
                    raise OSError(f"{name}: cannot open shared object file")
                super().__init__(name, *a, **k)
        ctypes.CDLL = NoEGL
        """
    )
    assert "libEGL not found" in out


def test_a_library_that_is_not_egl() -> None:
    import ctypes.util

    libc = ctypes.util.find_library("c")
    if libc is None:
        pytest.skip("no libc to stand in for libEGL")
    out = run(
        """
        import ctypes.util
        ctypes.util.find_library = lambda name: None
        """,
        {"PRAWN_GL_LIBEGL": libc},
    )
    assert "unavailable" in out


@pytest.mark.parametrize("platform", ["darwin", "win32", "emscripten"])
def test_other_platforms(platform: str) -> None:
    # Imported first: the stdlib itself branches on sys.platform at import time.
    out = run(f"import sys, prawn, prawn_gl._gl, prawn_gl._renderer\nsys.platform = {platform!r}")
    assert "not supported" in out


def test_opengl_too_old() -> None:
    # Mesa honors the override: a 3.3 driver cannot give a 4.3 core context.
    out = run("", {"MESA_GL_VERSION_OVERRIDE": "3.3", "MESA_GLSL_VERSION_OVERRIDE": "330"})
    assert "4.3" in out


def test_missing_extension() -> None:
    out = run(
        """
        from prawn_gl import _renderer
        _renderer._REQUIRED_EXTENSIONS = ("GL_EXT_shader_framebuffer_fetch", "GL_PRAWN_nonexistent")
        """
    )
    assert "GL_PRAWN_nonexistent" in out


def test_a_shader_that_does_not_compile() -> None:
    out = run(
        """
        from prawn_gl import _shaders
        broken = "void main() { syntax error }"
        _shaders.RECT_FS = _shaders.RECT_FS.replace("void main()", broken, 1)
        """
    )
    assert "does not compile" in out


def test_failures_inside_the_probe_are_contained() -> None:
    out = run(
        """
        from prawn_gl import _gl
        def boom(self):
            raise ZeroDivisionError("driver exploded")
        _gl.EGLContext.__init__ = boom
        """
    )
    assert "driver exploded" in out
