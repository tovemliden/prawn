"""prawn-gl: the ``gl`` backend for prawn (DESIGN.md 7.2), headless OpenGL through EGL.

Installing this distribution registers the ``gl`` backend through the
``prawn.backends`` entry-point group. It needs a headless EGL display
(Mesa's surfaceless platform or an EGL device) with OpenGL 4.3 core and
``GL_EXT_shader_framebuffer_fetch``; everything is called through
``ctypes``, so there is no Python dependency besides prawn. Where that is
missing (no libEGL, macOS, Windows, an old driver), ``GLBackend().available()``
returns False and ``prawn.backends.available()`` does not list ``gl``.

Rendering (``native/prawn-gl/README.md`` has the details):

* the target is an RGBA8UI framebuffer object (tiles of at most 2^24
  pixels); every fragment shader blends itself through framebuffer fetch,
  in double precision, with the reference's rounding rule;
* ``Circles`` and ``Rects`` are instanced quads whose fragment shaders
  compute the reference's analytic coverage;
* ``FillPolygons`` runs the reference's exact-area scanline in compute
  shaders (edges binned per item and pixel row, one invocation per item
  row), then one instanced cover pass blends the rows in item order;
* group opacity uses offscreen layer textures, composited by a shader.

Thread safety: the backend uses one EGL context per process. Renders from
several threads are serialized by a lock (the context is made current on
the calling thread for the duration of one render, and whatever EGL context
and API the thread had before are restored after it); ctypes releases the
GIL during GL calls.

``fork()``: a child of a process that has started EGL cannot use it (the
driver's threads did not survive the fork, and a new context on the
inherited display hangs), so there the backend is unavailable and
``backend="auto"`` picks the next one. Use the ``spawn`` or ``forkserver``
start methods to render with ``gl`` in subprocesses.
"""

import array
import ctypes
import os
import threading
from collections.abc import Buffer
from typing import NamedTuple, cast

from prawn.errors import BackendUnavailableError
from prawn.lower import DisplayList
from prawn.raster.image import Image
from prawn_gl._gl import EGLContext, load
from prawn_gl._renderer import Renderer, is_software_renderer

__all__ = ["GLBackend", "probe"]

_NATIVE_OPS = frozenset({"FillPolygons", "Circles", "Rects", "Glyphs"})
_FALLBACK_OPS = frozenset({"FillPolygons"})
_DISABLE_ENV = "PRAWN_GL_DISABLE"


class _Ready(NamedTuple):
    context: EGLContext
    renderer: Renderer


_lock = threading.Lock()
# guarded by _lock: the probe result of process `pid` (a _Ready, or why not)
_state: tuple[int, _Ready | str] | None = None
# guarded by _lock: this process (or an ancestor before fork) has started EGL
_started = False

_FORKED = (
    "EGL was started in the parent process before fork(); a forked child cannot use it "
    "(use the spawn or forkserver start method)"
)


def _after_fork_in_child() -> None:
    # The lock may have been held by another thread of the parent (it is then
    # never released here), and the inherited EGL/GL state is unusable.
    global _lock, _state
    _lock = threading.Lock()
    if _state is not None and isinstance(_state[1], str):
        _state = (os.getpid(), _state[1])  # unavailable in the parent: the same reason
    elif _started:
        _state = (os.getpid(), _FORKED)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _ensure() -> _Ready | str:
    """The process's context and renderer, or why there are none. Call with _lock held."""
    global _state
    pid = os.getpid()
    if _state is not None and _state[0] == pid:
        return _state[1]
    result: _Ready | str
    if os.environ.get(_DISABLE_ENV, "").strip() not in ("", "0"):
        result = f"disabled by {_DISABLE_ENV}"
    else:
        try:
            result = _create()
        except Exception as e:  # anything at all: the backend is unavailable, prawn carries on
            result = f"{type(e).__name__}: {e}"
    _state = (pid, result)
    return result


def _create() -> _Ready:
    global _started
    _started = True
    ctx, gl = load()
    try:
        saved = ctx.save_current()
        if not ctx.make_current():
            raise RuntimeError("eglMakeCurrent failed")
        try:
            renderer = Renderer(gl)
        finally:
            ctx.restore_current(saved)
    except BaseException:
        ctx.close()
        raise
    return _Ready(ctx, renderer)


def probe() -> str:
    """A one-line description of the GL setup, or of why the backend is unavailable."""
    with _lock:
        found = _ensure()
    if isinstance(found, str):
        return f"unavailable: {found}"
    r = found.renderer
    return f"{r.renderer_name} | OpenGL {r.version} | EGL {found.context.description}"


_FORMATS = {"ops": (("I", "L"), 4), "f32": (("f",), 4), "u32": (("I", "L"), 4), "u8": (("B",), 1)}


def _copy_section[T](name: str, section: T, typecode: str) -> T:
    """A private copy of a section in its documented element type (or the original, if odd).

    Rendering uses only the copies, which nothing else can change while
    they are validated and drawn (DISPLAYLIST.md 5, concurrency). A section
    that is not a contiguous buffer of the documented type is returned as
    is, so that validation rejects it exactly as ``DisplayList.validate``
    does.
    """
    if not isinstance(section, Buffer):
        return section
    formats, itemsize = _FORMATS[name]
    with memoryview(section) as mv:
        fmt = mv.format.lstrip("@=<")
        if fmt not in formats or mv.itemsize != itemsize or mv.ndim != 1 or not mv.c_contiguous:
            return section
        if typecode == "B":
            return cast(T, bytearray(mv))
        out = array.array(typecode)
        out.frombytes(mv.cast("B"))
        return cast(T, out)


def _snapshot(dl: DisplayList) -> DisplayList:
    return DisplayList(
        dl.width,
        dl.height,
        dl.background,
        dl.n_ops,
        _copy_section("ops", dl.ops, "I"),
        _copy_section("f32", dl.f32, "f"),
        _copy_section("u32", dl.u32, "I"),
        _copy_section("u8", dl.u8, "B"),
    )


class GLBackend:
    """The ``gl`` backend: headless OpenGL 4.3 (EGL) with exact coverage and rounding.

    ``native_ops=False`` renders everything through ``FillPolygons`` (for
    testing the fallback). The display list is copied and validated
    (``DisplayList.decode``) on every call, so a malformed one raises
    ``prawn.lower.DisplayListError``.
    """

    name = "gl"

    __slots__ = ("_native_ops",)

    def __init__(self, *, native_ops: bool = True) -> None:
        if not isinstance(native_ops, bool):
            raise ValueError(f"GLBackend.native_ops: expected a bool, got {native_ops!r}")
        self._native_ops = native_ops

    @property
    def supported_ops(self) -> frozenset[str]:
        """``FillPolygons``, ``Circles`` and ``Rects`` (only ``FillPolygons`` if not native_ops)."""
        return _NATIVE_OPS if self._native_ops else _FALLBACK_OPS

    def available(self) -> bool:
        """True when a headless OpenGL 4.3 context with the needed features can be created."""
        try:
            with _lock:
                return not isinstance(_ensure(), str)
        except Exception:
            return False

    def hardware_accelerated(self) -> bool:
        """True when the context runs on a GPU, not a CPU rasterizer such as llvmpipe.

        The registry (DESIGN.md 7.1) asks this to rank ``gl`` for
        ``backend="auto"``: on a software renderer ``gl`` is slower than
        ``rust`` and is tried after it. False when unavailable.
        """
        try:
            with _lock:
                found = _ensure()
        except Exception:
            return False
        return not isinstance(found, str) and not is_software_renderer(found.renderer.renderer_name)

    def __repr__(self) -> str:
        return f"GLBackend(native_ops={self._native_ops})"

    def render(self, display_list: DisplayList, target: Image, *, antialias: bool = True) -> None:
        """Composite ``display_list`` onto ``target`` (copied and validated first)."""
        if not isinstance(display_list, DisplayList):
            raise TypeError(f"expected a DisplayList, got {type(display_list).__name__}")
        if not isinstance(target, Image):
            raise TypeError(f"expected an Image, got {type(target).__name__}")
        if not isinstance(antialias, bool):
            raise TypeError(f"antialias: expected a bool, got {type(antialias).__name__}")
        dl = _snapshot(display_list)
        ops = dl.decode()  # validates the private copy
        width, height = target.width, target.height
        data = target.data
        with _lock:
            found = _ensure()
            if isinstance(found, str):
                raise BackendUnavailableError(f"backend 'gl' is not available here ({found})")
            pixels = (ctypes.c_char * len(data)).from_buffer(data)  # pins the buffer
            try:
                ctx = found.context
                saved = ctx.save_current()
                if not ctx.make_current():
                    ctx.restore_current(saved)
                    raise RuntimeError("prawn-gl: eglMakeCurrent failed")
                try:
                    found.renderer.render(
                        dl, ops, ctypes.addressof(pixels), width, height, antialias
                    )
                finally:
                    ctx.restore_current(saved)
            finally:
                del pixels
